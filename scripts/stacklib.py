#!/usr/bin/env python3
"""Shared helpers for the local-ai-v100-3060-stack catalog, paths, and server status."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def expand_user_path(value: str) -> str:
    if not value:
        return value
    # Expand ${XDG_STATE_HOME:-~/.local/state}/llamacpp style defaults.
    def _repl(match: re.Match[str]) -> str:
        body = match.group(1)
        if ":-" in body:
            name, default = body.split(":-", 1)
            return os.environ.get(name, os.path.expanduser(default))
        return os.environ.get(body, "")

    value = re.sub(r"\$\{([^}]+)\}", _repl, value)
    return os.path.expanduser(value)


def load_catalog(root: Path | None = None) -> dict[str, Any]:
    root = Path(root or REPO_ROOT)
    with (root / "catalog.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def load_local_paths(root: Path | None = None) -> dict[str, Any]:
    root = Path(root or REPO_ROOT)
    path = root / ".local-paths.json"
    if not path.is_file():
        example = root / ".local-paths.example.json"
        raise FileNotFoundError(
            f"Missing {path}. Copy {example} to {path.name} and point each key at your local binaries and GGUFs."
        )
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    for group in ("backends", "models"):
        if group in data:
            data[group] = {k: expand_user_path(v) if isinstance(v, str) else v for k, v in data[group].items()}
    for key in ("opencode_config", "backups_dir", "state_dir"):
        if key in data and isinstance(data[key], str):
            data[key] = expand_user_path(data[key])
    return data


def get_config(catalog: dict[str, Any], config_id: str) -> dict[str, Any]:
    for item in catalog["configs"]:
        if item["id"] == config_id:
            return item
    raise KeyError(f"Unknown config id: {config_id}")


def get_backend(catalog: dict[str, Any], backend_id: str) -> dict[str, Any]:
    try:
        return catalog["backends"][backend_id]
    except KeyError as exc:
        raise KeyError(f"Unknown backend id: {backend_id}") from exc


def path_status(path: str | None) -> dict[str, Any]:
    if not path:
        return {"path": path, "exists": False, "executable": False}
    p = Path(path)
    return {
        "path": path,
        "exists": p.exists(),
        "executable": os.access(path, os.X_OK) if p.exists() else False,
        "is_file": p.is_file() if p.exists() else False,
    }


def build_command(
    config: dict[str, Any],
    backend_id: str,
    paths: dict[str, Any],
) -> dict[str, Any]:
    bins = paths.get("backends") or {}
    models = paths.get("models") or {}
    binary = bins.get(backend_id)
    model = models.get(config["model_key"])
    mmproj_key = config.get("mmproj_key")
    mmproj = models.get(mmproj_key) if mmproj_key else None
    if not binary:
        raise KeyError(f"No local path for backend '{backend_id}' in .local-paths.json")
    if not model:
        raise KeyError(f"No local path for model '{config['model_key']}' in .local-paths.json")
    if mmproj_key and not mmproj:
        raise KeyError(f"No local path for mmproj '{mmproj_key}' in .local-paths.json")

    host = config.get("host") or "127.0.0.1"
    port = int(config["port"])
    ctx = int(config["ctx"])
    np_slots = int(config.get("np") or 1)
    alias = config.get("alias") or config["id"]

    cmd: list[str] = [
        binary,
        "-m",
        model,
        "--alias",
        alias,
        "-c",
        str(ctx),
        "-np",
        str(np_slots),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if mmproj:
        cmd.extend(["--mmproj", mmproj])
    cmd.extend(list(config.get("extra_args") or []))

    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(config.get("env") or {})

    return {
        "cmd": cmd,
        "env": env,
        "binary": binary,
        "model": model,
        "mmproj": mmproj,
        "host": host,
        "port": port,
        "ctx": ctx,
        "np": np_slots,
        "alias": alias,
        "url": f"http://{host}:{port}",
        "quoted": " ".join(shlex.quote(part) for part in cmd),
        "binary_status": path_status(binary),
        "model_status": path_status(model),
        "mmproj_status": path_status(mmproj) if mmproj else None,
    }


def gpu_status() -> list[dict[str, str]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    query = "index,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw"
    try:
        out = subprocess.check_output(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            env=env,
            text=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        rows.append(
            {
                "index": parts[0],
                "name": parts[1],
                "memory_used_mib": parts[2],
                "memory_free_mib": parts[3],
                "memory_total_mib": parts[4],
                "util_pct": parts[5],
                "temp_c": parts[6],
                "power_w": parts[7],
            }
        )
    return rows


def format_gpu_status(rows: list[dict[str, str]] | None = None) -> str:
    rows = gpu_status() if rows is None else rows
    if not rows:
        return "nvidia-smi not available"
    lines = []
    for row in rows:
        lines.append(
            f"CUDA{row['index']} {row['name']}: {row['memory_used_mib']}/{row['memory_total_mib']} MiB "
            f"({row['memory_free_mib']} free), util {row['util_pct']}%, "
            f"{row['temp_c']} C, {row['power_w']} W"
        )
    return "\n".join(lines)


def _read_cmd_and_cwd(pid: int) -> tuple[list[str], str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return [], ""
    if not raw:
        return [], ""
    parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
    cwd = ""
    try:
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        pass
    return parts, cwd


def _port_from_cmd(cmd: list[str]) -> int | None:
    for i, token in enumerate(cmd):
        if token in ("--port", "-p") and i + 1 < len(cmd):
            try:
                return int(cmd[i + 1])
            except ValueError:
                return None
        if token.startswith("--port="):
            try:
                return int(token.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _listening_ports(pid: int) -> set[int]:
    ports: set[int] = set()
    try:
        out = subprocess.check_output(["ss", "-ltnp"], text=True, timeout=5)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return ports
    # ss may show pid=1234
    for line in out.splitlines():
        if f"pid={pid}" not in line and f"pid={pid}," not in line:
            continue
        match = re.search(r":(\d+)\s", line)
        if match:
            ports.add(int(match.group(1)))
    return ports


def running_servers() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd, cwd = _read_cmd_and_cwd(pid)
        if not cmd:
            continue
        base = os.path.basename(cmd[0])
        if "llama-server" not in base and not any("llama-server" in part for part in cmd[:2]):
            continue
        port = _port_from_cmd(cmd)
        listen = _listening_ports(pid)
        if port is None and listen:
            port = sorted(listen)[0]
        found.append(
            {
                "pid": pid,
                "port": port,
                "cmd": cmd,
                "cwd": cwd,
                "listening_ports": sorted(listen),
            }
        )
    found.sort(key=lambda item: (item["port"] is None, item["port"] or 0, item["pid"]))
    return found


def format_running_servers(servers: list[dict[str, Any]] | None = None) -> str:
    servers = running_servers() if servers is None else servers
    if not servers:
        return "No llama-server process found."
    lines = []
    for item in servers:
        port = item["port"] if item["port"] is not None else "?"
        lines.append(f"pid {item['pid']}  port {port}")
    return "\n".join(lines)


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.4)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def health_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        import urllib.request

        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def find_server_on_port(port: int) -> dict[str, Any] | None:
    for item in running_servers():
        if item["port"] == port or port in (item.get("listening_ports") or []):
            return item
    return None


def stop_port(port: int, timeout: float = 8.0, dry_run: bool = False) -> dict[str, Any]:
    """Stop the llama-server listening on port. Never used unless the caller asks."""
    server = find_server_on_port(port)
    result = {"port": port, "pid": server["pid"] if server else None, "dry_run": dry_run, "stopped": False, "message": ""}
    if not server:
        result["message"] = f"No llama-server found on port {port}."
        return result
    pid = server["pid"]
    if dry_run:
        result["message"] = f"Would send SIGTERM to pid {pid} on port {port}."
        return result
    try:
        os.kill(pid, 15)
    except OSError as exc:
        result["message"] = f"Could not signal pid {pid}: {exc}"
        return result
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not Path(f"/proc/{pid}").exists():
            result["stopped"] = True
            result["message"] = f"Stopped pid {pid} on port {port}."
            return result
        time.sleep(0.2)
    try:
        os.kill(pid, 9)
    except OSError:
        pass
    result["stopped"] = not Path(f"/proc/{pid}").exists()
    result["message"] = f"Sent SIGKILL to pid {pid} on port {port}." if result["stopped"] else f"pid {pid} is still running."
    return result


def launch_server(plan: dict[str, Any], state_dir: str, log_name: str, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return {"dry_run": True, "pid": None, "log": None, "message": "Dry run; server not started.", "cmd": plan["cmd"]}
    os.makedirs(state_dir, exist_ok=True)
    log_path = os.path.join(state_dir, log_name)
    pid_path = os.path.join(state_dir, Path(log_name).with_suffix(".pid").name)
    env = os.environ.copy()
    env.update(plan["env"])
    with open(log_path, "ab") as log_fh:
        log_fh.write(f"Command: {plan['quoted']}\n".encode())
        proc = subprocess.Popen(
            plan["cmd"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    Path(pid_path).write_text(str(proc.pid) + "\n", encoding="utf-8")
    return {"dry_run": False, "pid": proc.pid, "log": log_path, "pidfile": pid_path, "message": f"Started pid {proc.pid}. Log: {log_path}"}
