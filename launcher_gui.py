#!/usr/bin/env python3
"""Graphical launcher for catalog model configurations and llama.cpp backends."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import stacklib  # noqa: E402

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except Exception as exc:  # pragma: no cover - imported for the helpful error
    raise SystemExit(
        "tkinter is required for the graphical launcher. "
        "On Debian/Ubuntu install python3-tk. "
        f"Import error: {exc}"
    ) from exc


POLL_MS = 2500


class LauncherApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Local AI launcher - 3060 + V100")
        self.root.minsize(980, 820)
        self.catalog = stacklib.load_catalog()
        try:
            self.paths = stacklib.load_local_paths()
        except FileNotFoundError as exc:
            messagebox.showerror("Missing local paths", str(exc))
            raise SystemExit(1) from exc
        self.configs = list(self.catalog["configs"])
        self.filter_var = tk.StringVar(value="All")
        self.config_var = tk.StringVar()
        self.backend_var = tk.StringVar()
        self._building = False
        self._build_proc: subprocess.Popen | None = None
        self._setup_style()
        self._build_ui()
        self._apply_filter()
        self._select_first()
        self._poll_status()

    def _setup_style(self) -> None:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TButton", padding=6)
        style.configure("Header.TLabel", font=("Cantarell", 14, "bold"))
        style.configure("Status.TLabel", font=("Monospace", 9))

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 6}
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Local model launcher", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Select a model configuration and a llama.cpp backend. "
            "Interactive profiles keep thinking on.",
        ).pack(anchor="w", pady=(0, 8))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=False, padx=(0, 8))
        filter_row = ttk.Frame(left)
        filter_row.pack(fill="x")
        ttk.Label(filter_row, text="Show:").pack(side="left")
        for label in ("All", "Interactive", "Batch"):
            ttk.Radiobutton(
                filter_row,
                text=label,
                value=label,
                variable=self.filter_var,
                command=self._apply_filter,
            ).pack(side="left", padx=4)

        self.listbox = tk.Listbox(left, width=42, height=22, exportselection=False)
        self.listbox.pack(fill="both", expand=True, pady=(6, 0))
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._on_config_change())

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        details = ttk.LabelFrame(right, text="Configuration", padding=8)
        details.pack(fill="x")
        self.detail = ttk.Label(details, text="", justify="left", wraplength=620)
        self.detail.pack(anchor="w")

        backend_row = ttk.Frame(details)
        backend_row.pack(fill="x", pady=(8, 0))
        ttk.Label(backend_row, text="Backend:").pack(side="left")
        self.backend_combo = ttk.Combobox(backend_row, textvariable=self.backend_var, state="readonly", width=36)
        self.backend_combo.pack(side="left", padx=8)
        self.backend_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_preview())
        self.backend_status = ttk.Label(backend_row, text="")
        self.backend_status.pack(side="left")

        notes = ttk.LabelFrame(right, text="Launch Notes", padding=8)
        notes.pack(fill="both", expand=True, pady=(8, 0))
        notes_inner = ttk.Frame(notes)
        notes_inner.pack(fill="both", expand=True)
        self.notes = tk.Text(notes_inner, height=12, wrap="word", font=("Cantarell", 10), cursor="arrow")
        notes_scroll = ttk.Scrollbar(notes_inner, orient="vertical", command=self.notes.yview)
        self.notes.configure(yscrollcommand=notes_scroll.set, state="disabled")
        self.notes.pack(side="left", fill="both", expand=True)
        notes_scroll.pack(side="right", fill="y")

        preview = ttk.LabelFrame(right, text="Command preview", padding=8)
        preview.pack(fill="both", expand=False, pady=(8, 0))
        self.preview = tk.Text(preview, height=5, wrap="word", font=("Monospace", 9))
        self.preview.pack(fill="both", expand=True)
        self.preview.configure(state="disabled")

        status = ttk.LabelFrame(right, text="Live GPU / server status", padding=8)
        status.pack(fill="x", expand=False, pady=(8, 0))
        self.status = tk.Text(status, height=6, wrap="word", font=("Monospace", 9))
        self.status.pack(fill="both", expand=True)
        self.status.configure(state="disabled")

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Launch selected", command=self._launch).pack(side="left", padx=4)
        ttk.Button(buttons, text="Stop active server", command=self._stop).pack(side="left", padx=4)
        ttk.Button(buttons, text="Sync OpenCode profiles", command=self._sync_opencode).pack(side="left", padx=4)
        ttk.Button(buttons, text="Build backend", command=self._build_backend).pack(side="left", padx=4)
        ttk.Button(buttons, text="Refresh status", command=self._poll_status).pack(side="right", padx=4)

        self.footer = ttk.Label(outer, text="", style="Status.TLabel")
        self.footer.pack(fill="x", pady=(6, 0))

    def _visible_configs(self) -> list[dict[str, Any]]:
        choice = self.filter_var.get()
        if choice == "All":
            return list(self.configs)
        return [c for c in self.configs if c["category"] == choice.lower()]

    def _apply_filter(self) -> None:
        previous = self._selected_config_id()
        self.listbox.delete(0, "end")
        self._id_by_index: list[str] = []
        for item in self._visible_configs():
            mark = "I" if item["category"] == "interactive" else "B"
            self.listbox.insert("end", f"[{mark}] {item['name']}")
            self._id_by_index.append(item["id"])
        if previous in self._id_by_index:
            idx = self._id_by_index.index(previous)
            self.listbox.selection_set(idx)
            self.listbox.see(idx)
        self._on_config_change()

    def _select_first(self) -> None:
        if self.listbox.size():
            self.listbox.selection_set(0)
            self._on_config_change()

    def _selected_config_id(self) -> str | None:
        sel = self.listbox.curselection()
        if not sel:
            return None
        idx = int(sel[0])
        if 0 <= idx < len(getattr(self, "_id_by_index", [])):
            return self._id_by_index[idx]
        return None

    def _selected_config(self) -> dict[str, Any] | None:
        config_id = self._selected_config_id()
        if not config_id:
            return None
        return stacklib.get_config(self.catalog, config_id)

    def _on_config_change(self) -> None:
        config = self._selected_config()
        if not config:
            if hasattr(self, "notes"):
                self._set_text(self.notes, "Select a configuration to see launch notes.")
            return
        backends = list(config["compatible_backends"])
        self.backend_combo["values"] = backends
        default = config["default_backend"]
        if default in backends:
            self.backend_var.set(default)
        elif backends:
            self.backend_var.set(backends[0])
        self._refresh_preview()

    def _current_plan(self) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        config = self._selected_config()
        if not config:
            return None
        backend_id = self.backend_var.get() or config["default_backend"]
        plan = stacklib.build_command(config, backend_id, self.paths)
        return config, backend_id, plan

    def _refresh_preview(self) -> None:
        current = self._current_plan()
        if not current:
            return
        config, backend_id, plan = current
        bin_ok = plan["binary_status"]["executable"]
        model_ok = plan["model_status"]["exists"]
        mm_ok = plan["mmproj_status"]["exists"] if plan["mmproj_status"] else True
        self.detail.configure(
            text=(
                f"{config['name']}\n"
                f"id: {config['id']}    category: {config['category']}    thinking: {config.get('thinking', 'on')}\n"
                f"port {plan['port']}    context {plan['ctx']}    slots {plan['np']}    {plan['url']}/v1\n"
                f"{config.get('notes') or ''}"
            )
        )
        launch_notes = (config.get("launch_notes") or config.get("notes") or "").strip()
        if not launch_notes:
            launch_notes = "No launch notes are available for this configuration."
        self._set_text(self.notes, launch_notes)
        self.backend_status.configure(text="binary OK" if bin_ok else "binary missing")
        lines = [
            f"CUDA_DEVICE_ORDER={plan['env'].get('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')} \\",
            f"  {plan['quoted']}",
            "",
            f"binary: {'OK' if bin_ok else 'MISSING'}",
            f"model:  {'OK' if model_ok else 'MISSING'}",
        ]
        if plan["mmproj"]:
            lines.append(f"mmproj: {'OK' if mm_ok else 'MISSING'}")
        self._set_text(self.preview, "\n".join(lines))

    def _set_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _poll_status(self) -> None:
        gpu = stacklib.format_gpu_status()
        servers = stacklib.format_running_servers()
        self._set_text(self.status, f"{gpu}\n\n{servers}")
        current = self._current_plan()
        footer = "Ready."
        if current:
            _config, _backend, plan = current
            if stacklib.health_ok(plan["url"]):
                footer = f"Selected config's port {plan['port']} is already serving {plan['url']}/v1"
            elif stacklib.port_in_use(plan["port"], plan["host"]):
                footer = f"Port {plan['port']} is in use."
        self.footer.configure(text=footer)
        self.root.after(POLL_MS, self._poll_status)

    def _launch(self) -> None:
        current = self._current_plan()
        if not current:
            return
        config, backend_id, plan = current
        if not plan["binary_status"]["executable"]:
            if messagebox.askyesno(
                "Backend binary missing",
                f"The {backend_id} binary is not available. Build it now?",
            ):
                self._build_backend()
            return
        if not plan["model_status"]["exists"]:
            messagebox.showerror("Model missing", "The model file for this configuration was not found. Check .local-paths.json.")
            return
        if stacklib.health_ok(plan["url"]):
            messagebox.showinfo("Already running", f"A server is already healthy at {plan['url']}")
            return
        running = stacklib.running_servers()
        if running:
            if not messagebox.askyesno(
                "Another server is running",
                "Another llama-server is already running:\n"
                + stacklib.format_running_servers(running)
                + "\n\nStop it and launch the selected config?",
            ):
                return
            for item in running:
                if item.get("port"):
                    stacklib.stop_port(item["port"], dry_run=False)
        state_dir = self.paths.get("state_dir") or str(Path.home() / ".local/state/llamacpp")
        result = stacklib.launch_server(plan, state_dir, f"{config['id']}.log", dry_run=False)
        messagebox.showinfo("Launch", result["message"])
        self._poll_status()

    def _stop(self) -> None:
        servers = stacklib.running_servers()
        current = self._current_plan()
        port = None
        if current:
            port = current[2]["port"]
            if stacklib.find_server_on_port(port) is None and servers:
                port = servers[0].get("port")
        elif servers:
            port = servers[0].get("port")
        if port is None:
            messagebox.showinfo("Stop", "No llama-server is running.")
            return
        if not messagebox.askyesno("Stop server", f"Stop the llama-server on port {port}?"):
            return
        result = stacklib.stop_port(port, dry_run=False)
        messagebox.showinfo("Stop", result["message"])
        self._poll_status()

    def _sync_opencode(self) -> None:
        cmd = [sys.executable, str(ROOT / "scripts" / "sync-opencode.py"), "--dry-run", "--prune-stale"]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            messagebox.showerror("OpenCode sync", exc.output or str(exc))
            return
        if not messagebox.askyesno(
            "Sync OpenCode profiles",
            "Dry-run plan (secrets redacted):\n\n"
            + out
            + "\n\nApply this to the live OpenCode config? A timestamped backup will be written first.",
        ):
            return
        apply_cmd = [sys.executable, str(ROOT / "scripts" / "sync-opencode.py"), "--apply", "--prune-stale"]
        try:
            applied = subprocess.check_output(apply_cmd, text=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            messagebox.showerror("OpenCode sync", exc.output or str(exc))
            return
        messagebox.showinfo("OpenCode sync", applied or "Applied.")

    def _build_backend(self) -> None:
        current = self._current_plan()
        if not current:
            return
        _config, backend_id, _plan = current
        script = ROOT / "scripts" / "build-backend.sh"
        if self._building:
            messagebox.showinfo("Build", "A build is already running.")
            return
        preview = subprocess.check_output(["bash", str(script), "--dry-run", backend_id], text=True, timeout=30)
        if not messagebox.askyesno(
            "Build backend",
            f"Build '{backend_id}' into this repo's builds/ directory?\n"
            "This clones the pinned upstream commit if needed and can take several minutes.\n"
            "Existing llama.cpp trees outside this repo are not touched.\n\n"
            + preview,
        ):
            return
        log_path = ROOT / "logs" / f"build-{backend_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._building = True
        self.footer.configure(text=f"Building {backend_id}... log: {log_path}")

        def worker() -> None:
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    ["bash", str(script), backend_id],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    cwd=str(ROOT),
                )
                self._build_proc = proc
                code = proc.wait()
            def done() -> None:
                self._building = False
                self._build_proc = None
                if code == 0:
                    messagebox.showinfo("Build", f"Build finished for {backend_id}. See {log_path}")
                else:
                    messagebox.showerror("Build", f"Build failed for {backend_id} (exit {code}). See {log_path}")
                self._refresh_preview()
            self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    os.chdir(ROOT)
    root = tk.Tk()
    LauncherApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
