#!/usr/bin/env python3
"""Graphical launcher for catalog model configurations and llama.cpp backends.

This is a native GTK 3 app. On Ubuntu/Debian Desktop, run it with the system
interpreter (/usr/bin/python3), which already has python3-gi and gir1.2-gtk-3.0.
A conda or miniforge Python usually lacks those bindings and a crisp Xft font.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import stacklib  # noqa: E402

try:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango
except Exception as exc:  # pragma: no cover - imported for the helpful error
    raise SystemExit(
        "GTK 3 is required for the graphical launcher. "
        "On Debian/Ubuntu install python3-gi and gir1.2-gtk-3.0 "
        "(preinstalled on Ubuntu Desktop) and run this with /usr/bin/python3. "
        f"Import error: {exc}"
    ) from exc


POLL_MS = 2500

# Family only - do not set font-size. Labels, buttons, and Launch Notes use
# the desktop's default UI font; preview and status use system monospace.
MONO_CSS = b"""
textview.mono,
textview.mono text {
  font-family: monospace;
}
"""



# Field labels shown in the Parameters pane (plain ASCII, default GTK font).
PARAM_FIELDS = (
    ("modalities", "Modalities"),
    ("ctx", "Context size"),
    ("thinking", "Thinking"),
    ("budget", "Thinking budget"),
    ("port", "Port"),
    ("np", "Parallel slots (-np)"),
    ("split", "GPU split (-ts)"),
    ("kv", "KV cache"),
    ("output", "Output cap"),
    ("moe", "MoE CPU offload"),
    ("est_vram", "Est. VRAM"),
    ("bench", "Benchmarks"),
)
UNLOCKABLE_PARAMS = {"ctx", "thinking", "budget", "port", "np", "split", "kv"}
READONLY_PARAMS = {"modalities", "output", "moe", "est_vram", "bench"}

_VALUED_FLAGS = {
    "-ts",
    "--tensor-split",
    "-ncmoe",
    "--n-cpu-moe",
    "-ot",
    "--override-tensor",
    "-ctk",
    "--cache-type-k",
    "-ctv",
    "--cache-type-v",
    "--reasoning",
    "--reasoning-budget",
    "--reasoning-format",
    "--reasoning-effort",
    "--reasoning-max-tokens-floor",
    "--chat-template-kwargs",
    "-fit",
    "--fit",
    "-c",
    "--ctx-size",
    "--port",
    "-p",
    "-np",
    "--parallel",
    "-ngl",
    "--n-gpu-layers",
}


def _parse_extra_args(extra_args: list[str] | None) -> tuple[dict[str, str], set[str], list[str]]:
    """Return (valued_flags, bare_flags, override-tensor values) from catalog extra_args."""
    values: dict[str, str] = {}
    flags: set[str] = set()
    overrides: list[str] = []
    args = [str(a) for a in (extra_args or [])]
    i = 0
    while i < len(args):
        token = args[i]
        if token.startswith("--") and "=" in token:
            key, _, val = token.partition("=")
            if key in ("-ot", "--override-tensor"):
                overrides.append(val)
            else:
                values[key] = val
            i += 1
            continue
        takes_value = token in _VALUED_FLAGS
        if takes_value and i + 1 < len(args) and not args[i + 1].startswith("-"):
            val = args[i + 1]
            if token in ("-ot", "--override-tensor"):
                overrides.append(val)
            else:
                values[token] = val
            i += 2
            continue
        flags.add(token)
        i += 1
    return values, flags, overrides


def _chat_template_kwargs(values: dict[str, str]) -> dict[str, Any]:
    raw = values.get("--chat-template-kwargs")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _format_thinking(config: dict[str, Any], values: dict[str, str], flags: set[str]) -> str:
    kwargs = _chat_template_kwargs(values)
    reasoning = str(values.get("--reasoning") or "").strip().lower()
    budget = str(values.get("--reasoning-budget") or "").strip()
    effort = values.get("--reasoning-effort") or kwargs.get("reasoning_effort")
    if isinstance(effort, str):
        effort = effort.strip()
    enable = kwargs.get("enable_thinking")

    if reasoning in {"off", "0", "false"} or enable is False:
        return "off"
    if budget and budget not in {"0", "off"}:
        return f"on (budget {budget})"
    if effort:
        return f"on ({effort})"
    if kwargs.get("medium_effort") is True:
        return "on (medium)"
    if reasoning in {"on", "1", "true"} or enable is True:
        return "on"
    field = str(config.get("thinking") or "on").strip().lower()
    if field in {"off", "false", "0"}:
        return "off"
    if field in {"on", "true", "1"}:
        return "on"
    return field


def _format_split(values: dict[str, str], flags: set[str]) -> str:
    ts = values.get("-ts") or values.get("--tensor-split")
    fit = str(values.get("-fit") or values.get("--fit") or "").strip().lower()
    fit_on = fit in {"on", "1", "true"} or "-fit" in flags or "--fit" in flags
    if ts and fit_on:
        return f"{ts} (--fit)"
    if ts:
        return ts
    if fit_on:
        return "auto (--fit)"
    return "single GPU"


def _format_kv(values: dict[str, str], flags: set[str]) -> str:
    ctk = values.get("-ctk") or values.get("--cache-type-k")
    ctv = values.get("-ctv") or values.get("--cache-type-v")
    if ctk and ctv and ctk != ctv:
        text = f"k={ctk}, v={ctv}"
    elif ctk or ctv:
        text = ctk or ctv
    else:
        text = "f16 (default)"
    if "--kv-unified-per-slot" in flags or "--kv-unified-per-slot" in values:
        text += " (unified per slot)"
    elif "--kv-unified" in flags or "--kv-unified" in values:
        text += " (unified)"
    return text


def _format_override(ot: str) -> str:
    ot = ot.strip()
    dest_m = re.search(r"=(CUDA\d+|CPU|GPU\d+)\s*$", ot, re.IGNORECASE)
    dest = dest_m.group(1) if dest_m else ""
    alt = re.search(r"blk\\\.\(([0-9](?:\|[0-9])+)\)", ot)
    if alt:
        nums = sorted(int(x) for x in alt.group(1).split("|"))
        if nums and nums == list(range(nums[0], nums[-1] + 1)):
            span = f"blk.{nums[0]}-{nums[-1]}"
        else:
            span = "blk." + ",".join(str(n) for n in nums)
        kind = "exps" if "exps" in ot else "tensors"
        if dest:
            return f"pin {span} {kind}={dest}"
        return f"pin {span}"
    if re.search(r"(^|[;,])exps=CPU$", ot) or ot == "exps=CPU":
        return "exps=CPU"
    return ot


def _format_moe(values: dict[str, str], overrides: list[str]) -> str:
    parts: list[str] = []
    ncmoe = values.get("-ncmoe") or values.get("--n-cpu-moe")
    ot_parts = [_format_override(ot) for ot in overrides]
    if ncmoe is not None and str(ncmoe) != "0":
        parts.append(f"-ncmoe {ncmoe}")
    parts.extend(ot_parts)
    if not parts:
        return "all GPU"
    return ", ".join(parts)


def summarize_launch_params(config: dict[str, Any]) -> dict[str, str]:
    """Derive compact Parameter-pane values from a catalog config. Never returns '?'."""
    values, flags, overrides = _parse_extra_args(config.get("extra_args"))
    ctx = config.get("ctx")
    if ctx is None:
        ctx = values.get("-c") or values.get("--ctx-size") or "N/A"
    ctx_text = str(ctx)
    if "--kv-unified-per-slot" in flags:
        ctx_text = f"{ctx_text}/slot"
    port = config.get("port")
    if port is None:
        port = values.get("--port") or values.get("-p") or "N/A"
    np_val = config.get("np")
    if np_val is None:
        np_val = values.get("-np") or values.get("--parallel") or "1"
    output = config.get("output_limit")
    if output is None or output == "":
        output_text = "N/A"
    else:
        output_text = str(output)
    thinking = _format_thinking(config, values, flags)
    return {
        "modalities": stacklib.format_modalities(config),
        "ctx": ctx_text,
        "thinking": thinking,
        "budget": _format_thinking_budget(values, thinking),
        "port": str(port),
        "np": str(np_val),
        "split": _format_split(values, flags),
        "kv": _format_kv(values, flags),
        "output": output_text,
        "moe": _format_moe(values, overrides),
        "est_vram": stacklib.estimate_vram_gb(config)["text"],
        "bench": stacklib.format_benchmark_summary(config),
    }


def _format_thinking_budget(values: dict[str, str], thinking: str) -> str:
    if thinking == "off":
        return "0 (off)"
    budget = values.get("--reasoning-budget")
    if budget is None or str(budget).strip() == "":
        return "unlimited (-1)"
    if str(budget).strip() == "-1":
        return "unlimited (-1)"
    if str(budget).strip() == "0":
        return "0 (off)"
    return str(budget)


def config_has_opencode_profile(config: dict[str, Any] | None) -> bool:
    if not config:
        return False
    return bool((config.get("opencode") or {}).get("include_in_opencode"))


class LauncherApp:
    def __init__(self) -> None:
        self.window = Gtk.Window(title="Local AI launcher - 3060 + V100")
        self.window.set_default_size(980, 820)
        self.window.connect("destroy", self._on_destroy)

        self.catalog = stacklib.load_catalog()
        try:
            self.paths = stacklib.load_local_paths()
        except FileNotFoundError as exc:
            self._message("Missing local paths", str(exc), typ=Gtk.MessageType.ERROR)
            raise SystemExit(1) from exc

        self.configs = list(self.catalog["configs"])
        self._filter = "All"
        self._id_by_index: list[str] = []
        self._building = False
        self._build_proc: subprocess.Popen | None = None
        self._poll_source = 0
        self._filling_combo = False
        self._filling_params = False
        self._override_error: str | None = None

        self._apply_css()
        self._build_ui()
        self._apply_filter()
        self._select_first()
        self._update_status()
        self._poll_source = GLib.timeout_add(POLL_MS, self._on_poll_tick)

    def _on_destroy(self, *_args: Any) -> None:
        if self._poll_source:
            GLib.source_remove(self._poll_source)
            self._poll_source = 0
        Gtk.main_quit()

    def _apply_css(self) -> None:
        provider = Gtk.CssProvider()
        provider.load_from_data(MONO_CSS)
        screen = Gdk.Screen.get_default()
        if screen is not None:
            Gtk.StyleContext.add_provider_for_screen(
                screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

    def _text_view(self, monospace: bool = False) -> Gtk.TextView:
        view = Gtk.TextView()
        view.set_editable(False)
        view.set_cursor_visible(False)
        view.set_wrap_mode(Gtk.WrapMode.WORD)
        view.set_accepts_tab(False)
        view.set_left_margin(6)
        view.set_right_margin(6)
        view.set_top_margin(6)
        view.set_bottom_margin(6)
        if monospace:
            view.get_style_context().add_class("mono")
        # Default system font otherwise. Pango is imported for GTK text views.
        _ = Pango
        return view

    def _scrolled(self, child: Gtk.Widget, min_height: int | None = None) -> Gtk.ScrolledWindow:
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_shadow_type(Gtk.ShadowType.IN)
        scroller.set_hexpand(True)
        scroller.set_vexpand(True)
        if min_height is not None:
            scroller.set_min_content_height(min_height)
        scroller.add(child)
        return scroller

    def _build_ui(self) -> None:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        outer.set_border_width(12)
        self.window.add(outer)

        title = Gtk.Label(xalign=0)
        title.set_markup("<b>Local model launcher</b>")
        outer.pack_start(title, False, False, 0)

        subtitle = Gtk.Label(
            label=(
                "Select a model configuration and a llama.cpp backend, or load ComfyUI. "
                "Interactive profiles keep thinking on. Launching either side stops the "
                "other and waits for VRAM to free."
            ),
            xalign=0,
        )
        subtitle.set_line_wrap(True)
        outer.pack_start(subtitle, False, False, 0)

        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        outer.pack_start(body, True, True, 0)

        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        left.set_size_request(320, -1)
        body.pack_start(left, False, True, 0)

        filter_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        filter_row.pack_start(Gtk.Label(label="Show:", xalign=0), False, False, 0)
        group: Gtk.RadioButton | None = None
        for label in ("All", "Interactive", "Batch"):
            btn = Gtk.RadioButton.new_with_label_from_widget(group, label)
            if group is None:
                group = btn
            btn.connect("toggled", self._on_filter_toggled, label)
            filter_row.pack_start(btn, False, False, 0)
        left.pack_start(filter_row, False, False, 0)

        self.listbox = Gtk.ListBox()
        self.listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.listbox.connect("row-selected", self._on_row_selected)
        left.pack_start(self._scrolled(self.listbox), True, True, 0)

        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        body.pack_start(right, True, True, 0)

        details = Gtk.Frame(label="Configuration")
        details_inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        details_inner.set_border_width(8)
        details.add(details_inner)
        self.detail = Gtk.Label(label="", xalign=0, yalign=0)
        self.detail.set_line_wrap(True)
        self.detail.set_selectable(True)
        details_inner.pack_start(self.detail, False, False, 0)

        backend_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        backend_row.pack_start(Gtk.Label(label="Backend:", xalign=0), False, False, 0)
        self.backend_combo = Gtk.ComboBoxText()
        self.backend_combo.set_hexpand(True)
        self.backend_combo.connect("changed", self._on_backend_changed)
        backend_row.pack_start(self.backend_combo, True, True, 0)
        self.backend_status = Gtk.Label(label="", xalign=0)
        backend_row.pack_start(self.backend_status, False, False, 0)
        details_inner.pack_start(backend_row, False, False, 0)
        right.pack_start(details, False, False, 0)

        params = Gtk.Frame()
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        header.pack_start(Gtk.Label(label="Parameters", xalign=0), False, False, 0)
        self.unlock_btn = Gtk.CheckButton(label="Unlock overrides")
        self.unlock_btn.set_active(False)
        self.unlock_btn.connect("toggled", self._on_unlock_toggled)
        self.reset_btn = Gtk.Button(label="Reset")
        self.reset_btn.set_sensitive(False)
        self.reset_btn.connect("clicked", lambda _b: self._reset_params())
        header.pack_end(self.reset_btn, False, False, 0)
        header.pack_end(self.unlock_btn, False, False, 0)
        params.set_label_widget(header)
        params_inner = Gtk.Grid()
        params_inner.set_column_spacing(10)
        params_inner.set_row_spacing(4)
        params_inner.set_border_width(8)
        params_inner.set_column_homogeneous(False)
        params.add(params_inner)
        self._param_entries: dict[str, Gtk.Entry] = {}
        for index, (key, title) in enumerate(PARAM_FIELDS):
            row, col = divmod(index, 2)
            label = Gtk.Label(label=f"{title}:", xalign=1)
            label.set_halign(Gtk.Align.END)
            entry = Gtk.Entry()
            entry.set_editable(False)
            entry.set_sensitive(False)
            entry.set_hexpand(True)
            entry.set_width_chars(16)
            # Default GTK font and size; no font-size override.
            entry.connect("changed", self._on_param_changed)
            self._param_entries[key] = entry
            params_inner.attach(label, col * 2, row, 1, 1)
            params_inner.attach(entry, col * 2 + 1, row, 1, 1)
        right.pack_start(params, False, False, 0)

        notes_frame = Gtk.Frame(label="Launch Notes")
        notes_inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        notes_inner.set_border_width(6)
        notes_frame.add(notes_inner)
        self.notes = self._text_view(monospace=False)
        notes_inner.pack_start(self._scrolled(self.notes, min_height=180), True, True, 0)
        right.pack_start(notes_frame, True, True, 0)

        preview_frame = Gtk.Frame(label="Command Preview")
        preview_inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        preview_inner.set_border_width(6)
        preview_frame.add(preview_inner)
        self.preview = self._text_view(monospace=True)
        preview_inner.pack_start(self._scrolled(self.preview, min_height=90), False, False, 0)
        right.pack_start(preview_frame, False, False, 0)

        status_frame = Gtk.Frame(label="Live GPU / Server Status")
        status_inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        status_inner.set_border_width(6)
        status_frame.add(status_inner)
        self.status = self._text_view(monospace=True)
        status_inner.pack_start(self._scrolled(self.status, min_height=110), False, False, 0)
        right.pack_start(status_frame, False, False, 0)

        self.set_default_btn = Gtk.CheckButton(label="Set OpenCode default to selected config")
        self.set_default_btn.set_active(False)
        self.set_default_btn.set_sensitive(False)
        outer.pack_start(self.set_default_btn, False, False, 0)

        self.ask_swap_btn = Gtk.CheckButton(label="Ask before swapping")
        self.ask_swap_btn.set_active(False)
        self.ask_swap_btn.set_tooltip_text(
            "When unchecked, Launch Selected and Load ComfyUI stop the other "
            "occupant and wait for VRAM without a confirmation dialog."
        )
        outer.pack_start(self.ask_swap_btn, False, False, 0)

        self.active_label = Gtk.Label(label="Active: none (GPUs are free)", xalign=0)
        self.active_label.set_line_wrap(True)
        self.active_label.set_selectable(True)
        outer.pack_start(self.active_label, False, False, 0)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._action_buttons: list[Gtk.Button] = []
        for label, handler in (
            ("Launch Selected", self._launch),
            ("Load ComfyUI", self._load_comfyui),
            ("Stop Active Server", self._stop),
            ("Sync OpenCode Profiles...", self._sync_opencode),
            ("Build Backend...", self._build_backend),
        ):
            btn = Gtk.Button(label=label)
            btn.connect("clicked", lambda _b, h=handler: h())
            buttons.pack_start(btn, False, False, 0)
            self._action_buttons.append(btn)
        refresh = Gtk.Button(label="Refresh Status")
        refresh.connect("clicked", lambda _b: self._update_status())
        buttons.pack_end(refresh, False, False, 0)
        outer.pack_start(buttons, False, False, 0)

        self.footer = Gtk.Label(label="", xalign=0)
        self.footer.set_line_wrap(True)
        self.footer.set_selectable(True)
        outer.pack_start(self.footer, False, False, 0)

    def _on_filter_toggled(self, button: Gtk.RadioButton, label: str) -> None:
        if button.get_active() and label != self._filter:
            self._filter = label
            self._apply_filter()

    def _on_row_selected(self, _box: Gtk.ListBox, _row: Gtk.ListBoxRow | None) -> None:
        self._on_config_change()

    def _on_backend_changed(self, _combo: Gtk.ComboBoxText) -> None:
        if not self._filling_combo:
            self._refresh_preview()

    def _visible_configs(self) -> list[dict[str, Any]]:
        if self._filter == "All":
            items = list(self.configs)
        else:
            items = [c for c in self.configs if c["category"] == self._filter.lower()]
        return self._sort_configs(items)

    def _sort_configs(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep catalog order, but float recommended configs to the top of each family and superseded ones to the bottom."""
        def family(config: dict[str, Any]) -> str:
            cid = config["id"]
            if cid.startswith("inkling"):
                return "inkling"
            return cid.split("-")[0]

        groups: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for config in items:
            key = family(config)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(config)
        out: list[dict[str, Any]] = []
        for key in order:
            group = groups[key]
            recommended = [c for c in group if c.get("recommended")]
            superseded = [c for c in group if c.get("superseded_by") and not c.get("recommended")]
            rest = [c for c in group if c not in recommended and c not in superseded]
            out.extend(recommended + rest + superseded)
        return out

    def _config_list_label(self, item: dict[str, Any]) -> str:
        mark = "I" if item["category"] == "interactive" else "B"
        badges = []
        if item.get("recommended"):
            badges.append("recommended")
        elif item.get("superseded_by"):
            badges.append("superseded")
        name = item["name"]
        # Avoid a duplicate "recommended" if the catalog name already includes it.
        if badges == ["recommended"] and "recommended" in name.lower():
            return f"[{mark}] {name}"
        if badges:
            return f"[{mark}] {name}  ({', '.join(badges)})"
        return f"[{mark}] {name}"

    def _apply_filter(self) -> None:
        previous = self._selected_config_id()
        for child in list(self.listbox.get_children()):
            self.listbox.remove(child)
        self._id_by_index = []
        for item in self._visible_configs():
            row = Gtk.ListBoxRow()
            label = Gtk.Label(label=self._config_list_label(item), xalign=0)
            label.set_margin_start(6)
            label.set_margin_end(6)
            label.set_margin_top(6)
            label.set_margin_bottom(6)
            row.add(label)
            self.listbox.add(row)
            self._id_by_index.append(item["id"])
        self.listbox.show_all()
        if previous in self._id_by_index:
            self.listbox.select_row(
                self.listbox.get_row_at_index(self._id_by_index.index(previous))
            )
        self._on_config_change()

    def _select_first(self) -> None:
        row = self.listbox.get_row_at_index(0)
        if row is not None:
            self.listbox.select_row(row)
            self._on_config_change()

    def _selected_config_id(self) -> str | None:
        row = self.listbox.get_selected_row()
        if row is None:
            return None
        idx = row.get_index()
        if 0 <= idx < len(self._id_by_index):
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
            self._set_text(self.notes, "Select a configuration to see launch notes.")
            self._fill_params(None)
            self._update_opencode_default_checkbox(None)
            return
        backends = list(config["compatible_backends"])
        default = config["default_backend"]
        active = 0
        self._filling_combo = True
        try:
            self.backend_combo.remove_all()
            for i, backend_id in enumerate(backends):
                self.backend_combo.append_text(backend_id)
                if backend_id == default:
                    active = i
            if backends:
                self.backend_combo.set_active(active)
        finally:
            self._filling_combo = False
        self._fill_params(config)
        self._update_opencode_default_checkbox(config)
        self._refresh_preview()

    def _changed_override_fields(self, config: dict[str, Any]) -> dict[str, str]:
        """Return only unlockable fields whose text differs from catalog defaults."""
        defaults = summarize_launch_params(config)
        current = self._read_param_fields()
        changed: dict[str, str] = {}
        for key in UNLOCKABLE_PARAMS:
            cur_val = current.get(key, "").strip()
            def_val = defaults.get(key, "").strip()
            if cur_val != def_val:
                changed[key] = current.get(key, "")
        # Keep thinking and budget paired when either is edited.
        if "thinking" in changed or "budget" in changed:
            changed["thinking"] = current.get("thinking", "")
            changed["budget"] = current.get("budget", "")
        return changed

    def _current_plan(self) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        config = self._selected_config()
        if not config:
            return None
        backend_id = self.backend_combo.get_active_text() or config["default_backend"]
        overrides = None
        self._override_error = None
        if getattr(self, "unlock_btn", None) is not None and self.unlock_btn.get_active():
            changed = self._changed_override_fields(config)
            if changed:
                try:
                    overrides = stacklib.parse_param_overrides(changed)
                except ValueError as exc:
                    self._override_error = str(exc)
                    overrides = None
        plan = stacklib.build_command(config, backend_id, self.paths, overrides=overrides)
        return config, backend_id, plan

    def _refresh_preview(self) -> None:
        current = self._current_plan()
        if not current:
            return
        config, backend_id, plan = current
        bin_ok = plan["binary_status"]["executable"]
        model_ok = plan["model_status"]["exists"]
        mm_ok = plan["mmproj_status"]["exists"] if plan["mmproj_status"] else True
        status_bits = []
        if config.get("recommended"):
            status_bits.append("recommended")
        if config.get("superseded_by"):
            status_bits.append(f"superseded by {config['superseded_by']}")
        status_line = f"    {'  '.join(status_bits)}" if status_bits else ""
        self.detail.set_text(
            f"{config['name']}\n"
            f"id: {config['id']}    category: {config['category']}    thinking: {config.get('thinking', 'on')}{status_line}\n"
            f"port {plan['port']}    context {plan['ctx']}    slots {plan['np']}    {plan['url']}/v1\n"
            f"{config.get('notes') or ''}"
        )
        launch_notes = (config.get("launch_notes") or config.get("notes") or "").strip()
        if not launch_notes:
            launch_notes = "No launch notes are available for this configuration."
        self._set_text(self.notes, launch_notes)
        self.backend_status.set_text("binary OK" if bin_ok else "binary missing")
        lines = [
            f"{stacklib.format_launch_env_prefix(plan['env'])} \\",
            f"  {plan['quoted']}",
            "",
            f"binary: {'OK' if bin_ok else 'MISSING'}",
            f"model:  {'OK' if model_ok else 'MISSING'}",
        ]
        if plan["mmproj"]:
            lines.append(f"mmproj: {'OK' if mm_ok else 'MISSING'}")
        for extra_m in plan.get("extra_model_statuses") or []:
            lines.append(
                f"extra ({extra_m['key']}): {'OK' if extra_m['exists'] else 'MISSING'}"
            )
        self._set_text(self.preview, "\n".join(lines))
        self._update_est_vram(config)

    def _update_est_vram(self, config: dict[str, Any] | None) -> None:
        entry = self._param_entries.get("est_vram")
        if entry is None:
            return
        if not config:
            entry.set_text("")
            return
        overrides = None
        if getattr(self, "unlock_btn", None) is not None and self.unlock_btn.get_active():
            changed = self._changed_override_fields(config)
            if changed:
                try:
                    overrides = stacklib.parse_param_overrides(changed)
                except ValueError:
                    overrides = None
        est = stacklib.estimate_vram_gb(config, overrides=overrides)
        self._filling_params = True
        try:
            entry.set_text(est["text"])
        finally:
            self._filling_params = False
        entry.set_sensitive(False)
        entry.set_editable(False)

    def _read_param_fields(self) -> dict[str, str]:
        return {key: entry.get_text() for key, entry in self._param_entries.items()}

    def _fill_params(self, config: dict[str, Any] | None) -> None:
        summary = summarize_launch_params(config) if config else {key: "" for key, _title in PARAM_FIELDS}
        self._filling_params = True
        try:
            for key, _title in PARAM_FIELDS:
                entry = self._param_entries.get(key)
                if entry is None:
                    continue
                entry.set_text(summary.get(key) or "")
        finally:
            self._filling_params = False
        self._apply_unlock_state()

    def _apply_unlock_state(self) -> None:
        unlocked = bool(getattr(self, "unlock_btn", None) and self.unlock_btn.get_active())
        if getattr(self, "reset_btn", None) is not None:
            self.reset_btn.set_sensitive(unlocked)
        for key, entry in self._param_entries.items():
            can_edit = unlocked and key in UNLOCKABLE_PARAMS and key not in READONLY_PARAMS
            entry.set_sensitive(can_edit)
            entry.set_editable(can_edit)

    def _on_unlock_toggled(self, _button: Gtk.CheckButton) -> None:
        self._apply_unlock_state()
        self._refresh_preview()

    def _reset_params(self) -> None:
        self._fill_params(self._selected_config())
        self._refresh_preview()

    def _on_param_changed(self, _entry: Gtk.Entry) -> None:
        if self._filling_params:
            return
        if not (getattr(self, "unlock_btn", None) and self.unlock_btn.get_active()):
            return
        self._sync_thinking_budget_fields()
        self._refresh_preview()

    def _sync_thinking_budget_fields(self) -> None:
        thinking_entry = self._param_entries.get("thinking")
        budget_entry = self._param_entries.get("budget")
        if thinking_entry is None or budget_entry is None:
            return
        thinking = thinking_entry.get_text().strip().lower()
        budget = budget_entry.get_text().strip().lower()
        self._filling_params = True
        try:
            if thinking in {"off", "0", "false"}:
                if budget not in {"0 (off)", "0", "off"}:
                    budget_entry.set_text("0 (off)")
            elif thinking.startswith("on") or thinking in {"medium", "high", "xhigh", "low"}:
                if budget in {"0 (off)", "0", "off", ""}:
                    budget_entry.set_text("unlimited (-1)")
        finally:
            self._filling_params = False

    def _update_opencode_default_checkbox(self, config: dict[str, Any] | None) -> None:
        if getattr(self, "set_default_btn", None) is None:
            return
        has_profile = config_has_opencode_profile(config)
        interactive = bool(config and config.get("category") == "interactive")
        self.set_default_btn.set_sensitive(has_profile)
        self.set_default_btn.set_active(has_profile and interactive)

    def _maybe_set_opencode_default(self, config: dict[str, Any]) -> str | None:
        if not getattr(self, "set_default_btn", None) or not self.set_default_btn.get_active():
            return None
        if not config_has_opencode_profile(config):
            return None
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "sync-opencode.py"),
            "--set-default",
            config["id"],
            "--apply",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            return "OpenCode default was not updated:\n" + (exc.output or str(exc))
        return out.strip() or f"Set OpenCode default to {config['id']}."

    def _set_text(self, view: Gtk.TextView, text: str) -> None:
        view.get_buffer().set_text(text or "")

    def _on_poll_tick(self) -> bool:
        self._update_status()
        return True

    def _comfy_status(self) -> dict:
        return stacklib.comfyui_status(self.catalog, self.paths)

    def _occupancy_text(self, servers=None, comfy=None) -> str:
        if servers is None:
            servers = stacklib.running_servers()
        if comfy is None:
            comfy = self._comfy_status()
        return stacklib.format_occupancy(servers, comfy)

    def _update_status(self) -> None:
        gpu = stacklib.format_gpu_status()
        servers = stacklib.running_servers()
        comfy = self._comfy_status()
        occupancy = self._occupancy_text(servers, comfy)
        servers_text = stacklib.format_running_servers(servers)
        comfy_line = "ComfyUI is not running."
        if comfy.get("running"):
            comfy_line = f"{comfy.get('name') or 'ComfyUI'} port {comfy.get('port')}"
            if comfy.get("pid"):
                comfy_line += f" pid {comfy['pid']}"
            if comfy.get("healthy"):
                comfy_line += f" {comfy.get('url')}"
        self._set_text(self.status, f"{gpu}\n\n{occupancy}\n{servers_text}\n{comfy_line}")
        if getattr(self, "active_label", None) is not None:
            self.active_label.set_text(occupancy)
        current = self._current_plan()
        footer = occupancy if occupancy != "Active: none (GPUs are free)" else "Ready."
        if self._override_error:
            footer = f"Override error: {self._override_error}"
        elif current:
            _config, _backend, plan = current
            on_port = stacklib.find_server_on_port(plan["port"])
            if stacklib.health_ok(plan["url"]):
                if stacklib.server_matches_plan(on_port, plan):
                    footer = f"Selected config is already serving {plan['url']}/v1"
                else:
                    footer = (
                        f"A different server is serving port {plan['port']}. "
                        "Launch Selected will stop it, wait for VRAM, then start this config."
                    )
            elif stacklib.port_in_use(plan["port"], plan["host"]):
                footer = f"Port {plan['port']} is in use."
            elif comfy.get("running"):
                footer = (
                    f"{comfy.get('name') or 'ComfyUI'} is running on port {comfy.get('port')}. "
                    "Launch Selected will stop it, wait for VRAM, then start this model."
                )
        self.footer.set_text(footer)

    def _message(self, title: str, message: str, typ: Gtk.MessageType = Gtk.MessageType.INFO) -> None:
        parent = getattr(self, "window", None)
        dialog = Gtk.MessageDialog(
            transient_for=parent if isinstance(parent, Gtk.Window) else None,
            flags=Gtk.DialogFlags.MODAL,
            message_type=typ,
            buttons=Gtk.ButtonsType.OK,
            text=title,
        )
        dialog.format_secondary_text(message)
        dialog.run()
        dialog.destroy()

    def _confirm(self, title: str, message: str) -> bool:
        dialog = Gtk.MessageDialog(
            transient_for=self.window,
            flags=Gtk.DialogFlags.MODAL,
            message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.YES_NO,
            text=title,
        )
        dialog.format_secondary_text(message)
        dialog.set_default_response(Gtk.ResponseType.NO)
        response = dialog.run()
        dialog.destroy()
        return response == Gtk.ResponseType.YES

    def _confirm_scroll(self, title: str, intro: str, body: str, action_label: str) -> bool:
        dialog = Gtk.Dialog(
            title=title,
            transient_for=self.window,
            flags=Gtk.DialogFlags.MODAL,
        )
        dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        dialog.add_button(action_label, Gtk.ResponseType.OK)
        dialog.set_default_size(740, 500)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        content = dialog.get_content_area()
        content.set_border_width(10)
        content.set_spacing(8)
        if intro:
            lab = Gtk.Label(label=intro, xalign=0)
            lab.set_line_wrap(True)
            lab.set_max_width_chars(90)
            content.pack_start(lab, False, False, 0)
        view = self._text_view(monospace=True)
        self._set_text(view, body)
        content.pack_start(self._scrolled(view, min_height=320), True, True, 0)
        dialog.show_all()
        response = dialog.run()
        dialog.destroy()
        return response == Gtk.ResponseType.OK

    def _ask_before_swap(self) -> bool:
        return bool(getattr(self, "ask_swap_btn", None) and self.ask_swap_btn.get_active())

    def _confirm_swap(self, title: str, message: str) -> bool:
        if not self._ask_before_swap():
            return True
        return self._confirm(title, message)

    def _set_actions_sensitive(self, sensitive: bool) -> None:
        for btn in getattr(self, "_action_buttons", []):
            btn.set_sensitive(sensitive)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)

    def _pump(self, seconds: float) -> None:
        deadline = time.time() + max(0.0, float(seconds))
        while time.time() < deadline:
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))

    def _wait_for_vram(self, label: str) -> dict:
        settings = stacklib.comfyui_settings(self.catalog, self.paths)
        threshold = float(settings.get("vram_free_mib") or stacklib.VRAM_FREE_MIB)
        self.footer.set_text(label)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        return stacklib.wait_for_vram_free(
            timeout=45.0,
            interval=0.4,
            threshold_mib=threshold,
            pump=self._pump,
        )

    def _free_gpus_for(self, incoming: str, swap_title: str, swap_message: str) -> str | None:
        """Stop the other occupant if needed and wait for VRAM. Return an error string or None."""
        servers = stacklib.running_servers()
        comfy = self._comfy_status()
        need_comfy = bool(incoming == "llama" and comfy.get("running"))
        need_llama = bool(incoming == "comfy" and servers) or bool(incoming == "llama" and servers)
        if not need_comfy and not need_llama:
            return None
        if not self._confirm_swap(swap_title, swap_message):
            return "cancelled"
        notes: list[str] = []
        if need_llama:
            self.footer.set_text("Stopping llama-server...")
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            result = stacklib.stop_all_llama_servers(dry_run=False)
            notes.append(result["message"])
            if not result["stopped"]:
                return "Could not stop llama-server.\n" + result["message"]
        if need_comfy:
            self.footer.set_text("Stopping ComfyUI...")
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            result = stacklib.stop_comfyui(self.catalog, self.paths, dry_run=False)
            notes.append(result["message"])
            if not result["stopped"]:
                return "Could not stop ComfyUI.\n" + result["message"]
        waited = self._wait_for_vram("Waiting for VRAM to free...")
        self._update_status()
        if not waited["freed"]:
            return "Stopped the other occupant, but VRAM did not free in time.\n" + waited["message"]
        return None

    def _launch(self) -> None:
        current = self._current_plan()
        if not current:
            return
        config, backend_id, plan = current
        if self._override_error:
            self._message("Invalid overrides", self._override_error, typ=Gtk.MessageType.ERROR)
            return
        if not plan["binary_status"]["executable"]:
            if self._confirm(
                "Backend binary missing",
                f"The {backend_id} binary is not available. Build it now?",
            ):
                self._build_backend()
            return
        if not plan["model_status"]["exists"]:
            self._message(
                "Model missing",
                "The model file for this configuration was not found. Check .local-paths.json.",
                typ=Gtk.MessageType.ERROR,
            )
            return
        if plan["mmproj_status"] and not plan["mmproj_status"]["exists"]:
            self._message(
                "Vision projector missing",
                "The mmproj file for this configuration was not found. Check .local-paths.json.",
                typ=Gtk.MessageType.ERROR,
            )
            return
        missing_extra = [
            item["key"] for item in (plan.get("extra_model_statuses") or []) if not item["exists"]
        ]
        if missing_extra:
            self._message(
                "Extra model missing",
                f"Missing referenced model file(s): {', '.join(missing_extra)}. Check .local-paths.json.",
                typ=Gtk.MessageType.ERROR,
            )
            return
        on_port = stacklib.find_server_on_port(plan["port"])
        if stacklib.health_ok(plan["url"]) and stacklib.server_matches_plan(on_port, plan):
            extra = self._maybe_set_opencode_default(config)
            msg = f"This exact configuration is already healthy at {plan['url']}"
            if extra:
                msg += "\n\n" + extra
            self._message("Already running", msg)
            return
        servers = stacklib.running_servers()
        comfy = self._comfy_status()
        reasons = []
        if comfy.get("running"):
            reasons.append(f"{comfy.get('name') or 'ComfyUI'} on port {comfy.get('port')}")
        if servers:
            reasons.append(stacklib.format_running_servers(servers).replace("\n", "; "))
        swap_msg = ""
        if reasons:
            swap_msg = (
                "Currently active:\n- "
                + "\n- ".join(reasons)
                + "\n\nStop it, wait for VRAM to free, then launch the selected config?"
            )
        self._set_actions_sensitive(False)
        try:
            if reasons:
                err = self._free_gpus_for("llama", "Swap to llama-server", swap_msg)
                if err == "cancelled":
                    return
                if err:
                    self._message("Launch", err, typ=Gtk.MessageType.ERROR)
                    return
            state_dir = self.paths.get("state_dir") or str(Path.home() / ".local/state/llamacpp")
            result = stacklib.launch_server(plan, state_dir, f"{config['id']}.log", dry_run=False)
            if not result.get("started", True):
                self._message("Launch failed", result["message"], typ=Gtk.MessageType.ERROR)
                return
            extra = self._maybe_set_opencode_default(config)
            msg = result["message"]
            if extra:
                msg += "\n\n" + extra
            self._message("Launch", msg)
        finally:
            self._set_actions_sensitive(True)
            self._update_status()

    def _load_comfyui(self) -> None:
        settings = stacklib.comfyui_settings(self.catalog, self.paths)
        if not stacklib.comfyui_configured(settings):
            self._message(
                "ComfyUI",
                "ComfyUI is not configured. Add a comfyui.start script path to .local-paths.json.",
                typ=Gtk.MessageType.ERROR,
            )
            return
        if settings.get("url") and stacklib.http_ok(settings["url"], settings["health_path"]):
            self._message("ComfyUI", f"{settings['name']} is already running at {settings['url']}")
            return
        servers = stacklib.running_servers()
        swap_msg = ""
        if servers:
            swap_msg = (
                "A llama-server is running:\n"
                + stacklib.format_running_servers(servers)
                + "\n\nStop it, wait for VRAM to free, then start ComfyUI?"
            )
        self._set_actions_sensitive(False)
        try:
            if servers:
                err = self._free_gpus_for("comfy", "Swap to ComfyUI", swap_msg)
                if err == "cancelled":
                    return
                if err:
                    self._message("ComfyUI", err, typ=Gtk.MessageType.ERROR)
                    return
            self.footer.set_text("Starting ComfyUI...")
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            result = stacklib.start_comfyui(self.catalog, self.paths, dry_run=False)
            typ = Gtk.MessageType.INFO if result.get("started") else Gtk.MessageType.ERROR
            self._message("ComfyUI", result["message"], typ=typ)
        finally:
            self._set_actions_sensitive(True)
            self._update_status()

    def _stop(self) -> None:
        servers = stacklib.running_servers()
        comfy = self._comfy_status()
        if not servers and not comfy.get("running"):
            self._message("Stop", "No llama-server or ComfyUI is running.")
            return
        bits = []
        if comfy.get("running"):
            bits.append(f"{comfy.get('name') or 'ComfyUI'} on port {comfy.get('port')}")
        if servers:
            bits.append(stacklib.format_running_servers(servers).replace("\n", "; "))
        if not self._confirm("Stop server", "Stop " + " and ".join(bits) + "?"):
            return
        self._set_actions_sensitive(False)
        try:
            messages = []
            if servers:
                messages.append(stacklib.stop_all_llama_servers(dry_run=False)["message"])
            if comfy.get("running"):
                messages.append(stacklib.stop_comfyui(self.catalog, self.paths, dry_run=False)["message"])
            waited = self._wait_for_vram("Waiting for VRAM to free...")
            msg = "\n".join(messages)
            if waited["freed"]:
                msg += "\n" + "VRAM is free."
            else:
                msg += "\n" + waited["message"]
            self._message("Stop", msg)
        finally:
            self._set_actions_sensitive(True)
            self._update_status()

    def _sync_opencode(self) -> None:
        cmd = [sys.executable, str(ROOT / "scripts" / "sync-opencode.py"), "--dry-run", "--prune-stale"]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            self._message("OpenCode sync", exc.output or str(exc), typ=Gtk.MessageType.ERROR)
            return
        if not self._confirm_scroll(
            "Sync OpenCode Profiles",
            "Dry-run plan (secrets redacted). Apply this to the live OpenCode "
            "config? A timestamped backup will be written first.",
            out,
            "Apply",
        ):
            return
        apply_cmd = [sys.executable, str(ROOT / "scripts" / "sync-opencode.py"), "--apply", "--prune-stale"]
        try:
            applied = subprocess.check_output(apply_cmd, text=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            self._message("OpenCode sync", exc.output or str(exc), typ=Gtk.MessageType.ERROR)
            return
        self._message("OpenCode sync", applied or "Applied.")

    def _build_backend(self) -> None:
        current = self._current_plan()
        if not current:
            return
        _config, backend_id, _plan = current
        script = ROOT / "scripts" / "build-backend.sh"
        if self._building:
            self._message("Build", "A build is already running.")
            return
        preview = subprocess.check_output(["bash", str(script), "--dry-run", backend_id], text=True, timeout=30)
        if not self._confirm_scroll(
            "Build Backend",
            f"Build '{backend_id}' into this repo's builds/ directory? "
            "This clones the pinned upstream commit if needed and can take several minutes. "
            "Existing llama.cpp trees outside this repo are not touched.",
            preview,
            "Build",
        ):
            return
        log_path = ROOT / "logs" / f"build-{backend_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._building = True
        self.footer.set_text(f"Building {backend_id}... log: {log_path}")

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

            def done() -> bool:
                self._building = False
                self._build_proc = None
                if code == 0:
                    self._message("Build", f"Build finished for {backend_id}. See {log_path}")
                else:
                    self._message(
                        "Build",
                        f"Build failed for {backend_id} (exit {code}). See {log_path}",
                        typ=Gtk.MessageType.ERROR,
                    )
                self._refresh_preview()
                return False

            GLib.idle_add(done)

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    os.chdir(ROOT)
    app = LauncherApp()
    app.window.show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
