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
    if isinstance(data.get("comfyui"), dict):
        data["comfyui"] = {
            key: expand_user_path(value) if isinstance(value, str) else value
            for key, value in data["comfyui"].items()
        }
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


MODEL_REF_RE = re.compile(r"^\{model:([^}]+)\}$")


def resolve_model_refs(
    args: list[str], models: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Replace extra_args tokens of the form {model:<key>} with paths from .local-paths.json.

    Returns (resolved_args, extra_model_statuses).
    """
    out: list[str] = []
    extra_statuses: list[dict[str, Any]] = []
    for item in args:
        match = MODEL_REF_RE.match(item)
        if not match:
            out.append(item)
            continue
        key = match.group(1)
        path = models.get(key)
        if not path:
            raise KeyError(f"No local path for model '{key}' in .local-paths.json")
        out.append(path)
        extra_statuses.append({"key": key, **path_status(path)})
    return out, extra_statuses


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



def _flag_token_matches(token: str, names: list[str]) -> str | None:
    if token in names:
        return "exact"
    for name in names:
        if name.startswith("--") and token.startswith(name + "="):
            return "eq"
    return None


def _next_is_value(cmd: list[str], index: int) -> bool:
    if index + 1 >= len(cmd):
        return False
    token = str(cmd[index + 1])
    # Negative numbers (e.g. --reasoning-budget -1) are values, not flags.
    if token.startswith("-") and not re.fullmatch(r"-\d+(?:\.\d+)?", token):
        return False
    return True


def remove_flags(cmd: list[str], names: list[str], valued: bool = True) -> list[str]:
    """Return a copy of argv with the given flags (and their values) removed."""
    out: list[str] = []
    i = 0
    while i < len(cmd):
        kind = _flag_token_matches(cmd[i], names)
        if kind == "exact":
            if valued and _next_is_value(cmd, i):
                i += 2
            else:
                i += 1
            continue
        if kind == "eq":
            i += 1
            continue
        out.append(cmd[i])
        i += 1
    return out


def get_flag_value(cmd: list[str], names: list[str], default: str | None = None) -> str | None:
    i = 0
    while i < len(cmd):
        kind = _flag_token_matches(cmd[i], names)
        if kind == "exact":
            if _next_is_value(cmd, i):
                return str(cmd[i + 1])
            return default
        if kind == "eq":
            return cmd[i].split("=", 1)[1]
        i += 1
    return default


def set_valued_flag(cmd: list[str], names: list[str], value: str | int) -> list[str]:
    """Replace the first occurrence in place, drop duplicates, or append the flag."""
    value_s = str(value)
    i = 0
    while i < len(cmd):
        kind = _flag_token_matches(cmd[i], names)
        if kind == "exact" and _next_is_value(cmd, i):
            updated = cmd[: i + 1] + [value_s] + cmd[i + 2 :]
            return updated[: i + 2] + remove_flags(updated[i + 2 :], names, valued=True)
        if kind == "exact" or kind == "eq":
            updated = cmd[:i] + [names[0], value_s] + cmd[i + 1 :]
            return updated[: i + 2] + remove_flags(updated[i + 2 :], names, valued=True)
        i += 1
    return cmd + [names[0], value_s]


def set_bare_flag(cmd: list[str], name: str, present: bool) -> list[str]:
    cmd = remove_flags(cmd, [name], valued=False)
    if present:
        cmd = cmd + [name]
    return cmd


def _count_flag(cmd: list[str], names: list[str], valued: bool = True) -> int:
    count = 0
    i = 0
    while i < len(cmd):
        kind = _flag_token_matches(cmd[i], names)
        if kind == "exact":
            count += 1
            i += 2 if valued and _next_is_value(cmd, i) else 1
            continue
        if kind == "eq":
            count += 1
        i += 1
    return count


def _patch_chat_template_kwargs(cmd: list[str], overrides: dict[str, Any]) -> list[str]:
    raw = get_flag_value(cmd, ["--chat-template-kwargs"])
    if raw is None:
        return cmd
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return cmd
    if not isinstance(data, dict):
        return cmd
    reasoning = overrides.get("reasoning")
    effort = overrides.get("reasoning_effort")
    budget = overrides.get("reasoning_budget")
    if reasoning == "off" or budget == 0:
        if "enable_thinking" in data:
            data["enable_thinking"] = False
        if "medium_effort" in data:
            data["medium_effort"] = False
    else:
        if "enable_thinking" in data:
            data["enable_thinking"] = True
        if effort:
            data["reasoning_effort"] = effort
        if "medium_effort" in data:
            data["medium_effort"] = (effort == "medium") if effort else bool(data.get("medium_effort"))
    return set_valued_flag(cmd, ["--chat-template-kwargs"], json.dumps(data, separators=(",", ":")))


def apply_launch_overrides(cmd: list[str], overrides: dict[str, Any] | None) -> list[str]:
    """Apply runtime llama-server overrides without duplicating flags. Does not edit catalog data."""
    if not overrides:
        return list(cmd)
    cmd = list(cmd)
    if "ctx" in overrides and overrides["ctx"] is not None:
        cmd = set_valued_flag(cmd, ["-c", "--ctx-size"], int(overrides["ctx"]))
    if "np" in overrides and overrides["np"] is not None:
        cmd = set_valued_flag(cmd, ["-np", "--parallel"], int(overrides["np"]))
    if "port" in overrides and overrides["port"] is not None:
        cmd = set_valued_flag(cmd, ["--port", "-p"], int(overrides["port"]))
    if "ts" in overrides:
        ts = overrides["ts"]
        if ts:
            cmd = set_valued_flag(cmd, ["-ts", "--tensor-split"], ts)
        else:
            cmd = remove_flags(cmd, ["-ts", "--tensor-split"], valued=True)
    if "fit" in overrides:
        if overrides["fit"]:
            cmd = set_valued_flag(cmd, ["-fit", "--fit"], "on")
        else:
            cmd = remove_flags(cmd, ["-fit", "--fit"], valued=True)
    if "ctk" in overrides and overrides["ctk"]:
        cmd = set_valued_flag(cmd, ["-ctk", "--cache-type-k"], overrides["ctk"])
    if "ctv" in overrides and overrides["ctv"]:
        cmd = set_valued_flag(cmd, ["-ctv", "--cache-type-v"], overrides["ctv"])
    if "kv_unified" in overrides:
        mode = overrides["kv_unified"]
        cmd = set_bare_flag(cmd, "--kv-unified", mode == "unified")
        cmd = set_bare_flag(cmd, "--kv-unified-per-slot", mode == "per-slot")
    thinking_keys = {"reasoning", "reasoning_effort", "reasoning_budget"}
    if any(key in overrides for key in thinking_keys):
        reasoning = overrides.get("reasoning")
        budget = overrides.get("reasoning_budget")
        effort = overrides.get("reasoning_effort")
        if reasoning == "off" or budget == 0:
            cmd = set_valued_flag(cmd, ["--reasoning"], "off")
            cmd = set_valued_flag(cmd, ["--reasoning-budget"], 0)
        else:
            if reasoning == "on" or budget not in (None, 0):
                cmd = set_valued_flag(cmd, ["--reasoning"], "on")
            if effort:
                cmd = set_valued_flag(cmd, ["--reasoning-effort"], effort)
            if budget is not None:
                cmd = set_valued_flag(cmd, ["--reasoning-budget"], budget)
        cmd = _patch_chat_template_kwargs(cmd, overrides)
    return cmd


def parse_param_overrides(fields: dict[str, str]) -> dict[str, Any]:
    """Parse Parameters-pane text into structured overrides. Raises ValueError on bad input."""
    out: dict[str, Any] = {}

    if "ctx" in fields and str(fields["ctx"]).strip():
        raw = str(fields["ctx"]).strip()
        per_slot = raw.endswith("/slot")
        if per_slot:
            raw = raw[: -len("/slot")].strip()
        try:
            out["ctx"] = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid context size: {fields['ctx']}") from exc
        if per_slot:
            out["kv_unified"] = "per-slot"

    if "port" in fields and str(fields["port"]).strip():
        try:
            port = int(str(fields["port"]).strip())
        except ValueError as exc:
            raise ValueError(f"Invalid port: {fields['port']}") from exc
        if port < 1 or port > 65535:
            raise ValueError(f"Invalid port: {fields['port']}")
        out["port"] = port

    if "np" in fields and str(fields["np"]).strip():
        try:
            np_slots = int(str(fields["np"]).strip())
        except ValueError as exc:
            raise ValueError(f"Invalid parallel slots: {fields['np']}") from exc
        if np_slots < 1:
            raise ValueError(f"Invalid parallel slots: {fields['np']}")
        out["np"] = np_slots

    if "split" in fields and str(fields["split"]).strip():
        raw = str(fields["split"]).strip()
        lowered = raw.lower()
        if lowered == "single gpu":
            out["ts"] = None
            out["fit"] = False
        elif lowered == "auto (--fit)":
            out["ts"] = None
            out["fit"] = True
        else:
            fit = lowered.endswith("(--fit)")
            ts = raw[: raw.lower().rfind("(--fit)")].strip() if fit else raw
            if not re.fullmatch(r"\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)+", ts) and not re.fullmatch(r"\d+(?:\.\d+)?", ts):
                # allow a single weight or a comma list
                if not re.fullmatch(r"[0-9.,]+", ts.replace(" ", "")):
                    raise ValueError(f"Invalid GPU split: {fields['split']}")
            out["ts"] = ts.replace(" ", "")
            out["fit"] = fit

    if "kv" in fields and str(fields["kv"]).strip():
        raw = str(fields["kv"]).strip()
        lowered = raw.lower()
        mode = None
        if lowered.endswith("(unified per slot)"):
            mode = "per-slot"
            raw = raw[: lowered.rfind("(unified per slot)")].strip()
        elif lowered.endswith("(unified)"):
            mode = "unified"
            raw = raw[: lowered.rfind("(unified)")].strip()
        if lowered.startswith("f16 (default)") or raw.lower() == "f16 (default)":
            out["ctk"] = "f16"
            out["ctv"] = "f16"
        elif re.fullmatch(r"k\s*=\s*[^,]+,\s*v\s*=\s*\S+", raw, re.I):
            left, right = raw.split(",", 1)
            out["ctk"] = left.split("=", 1)[1].strip()
            out["ctv"] = right.split("=", 1)[1].strip()
        elif raw:
            # "q8_0" or leftover type token
            typ = raw.split()[0]
            if typ.lower() == "f16" and "default" in lowered:
                typ = "f16"
            out["ctk"] = typ
            out["ctv"] = typ
        if mode:
            out["kv_unified"] = mode
        elif "kv_unified" not in out:
            out["kv_unified"] = None

    if "thinking" in fields and str(fields["thinking"]).strip():
        raw = str(fields["thinking"]).strip()
        text = raw.lower()
        effort_match = re.fullmatch(r"on\s*\(([^)]+)\)", text)
        if text in {"off", "0", "false"}:
            out["reasoning"] = "off"
            out["reasoning_budget"] = 0
        elif effort_match:
            inner = effort_match.group(1).strip()
            out["reasoning"] = "on"
            if inner.startswith("budget "):
                try:
                    out["reasoning_budget"] = int(inner.split(None, 1)[1])
                except (ValueError, IndexError) as exc:
                    raise ValueError(f"Invalid thinking value: {raw}") from exc
            else:
                out["reasoning_effort"] = inner
        elif text in {"on", "true", "1"}:
            out["reasoning"] = "on"
        elif text in {"medium", "high", "xhigh", "low"}:
            out["reasoning"] = "on"
            out["reasoning_effort"] = text
        else:
            raise ValueError(f"Invalid thinking value: {raw}")

    if "budget" in fields and str(fields["budget"]).strip():
        raw = str(fields["budget"]).strip()
        text = raw.lower()
        if text in {"0 (off)", "0", "off"}:
            out["reasoning_budget"] = 0
            if out.get("reasoning") != "on":
                out["reasoning"] = "off"
        elif text in {"unlimited (-1)", "unlimited", "-1"}:
            if out.get("reasoning") == "off":
                # Thinking field wins when it is explicitly off.
                out["reasoning_budget"] = 0
            else:
                out["reasoning"] = out.get("reasoning") or "on"
                out["reasoning_budget"] = -1
        else:
            token = text[len("budget ") :].strip() if text.startswith("budget ") else text
            try:
                budget = int(token)
            except ValueError as exc:
                raise ValueError(f"Invalid thinking budget: {raw}") from exc
            out["reasoning_budget"] = budget
            if budget > 0 and out.get("reasoning") == "off":
                out["reasoning"] = "on"
            elif budget > 0 and "reasoning" not in out:
                out["reasoning"] = "on"
            elif budget == 0:
                out["reasoning"] = "off"
    return out


def build_command(
    config: dict[str, Any],
    backend_id: str,
    paths: dict[str, Any],
    overrides: dict[str, Any] | None = None,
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
    resolved_extra, extra_model_statuses = resolve_model_refs(
        list(config.get("extra_args") or []), models
    )
    cmd.extend(resolved_extra)
    if overrides:
        cmd = apply_launch_overrides(cmd, overrides)
        port = int(get_flag_value(cmd, ["--port", "-p"], str(port)) or port)
        ctx = int(get_flag_value(cmd, ["-c", "--ctx-size"], str(ctx)) or ctx)
        np_slots = int(get_flag_value(cmd, ["-np", "--parallel"], str(np_slots)) or np_slots)

    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    env.update(config.get("env") or {})
    env["CUDA_DEVICE_ORDER"] = env.get("CUDA_DEVICE_ORDER") or "PCI_BUS_ID"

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
        "extra_model_statuses": extra_model_statuses,
    }



# Display "GB" using GiB (bytes / 1024^3), matching 12288 MiB = 12.0 GB and 16384 MiB = 16.0 GB.
MIB_PER_GB = 1024.0
GIB_BYTES = 1024 ** 3
VRAM_BUDGET_DUAL_GB = 28.0   # RTX 3060 12 GB + Tesla V100 16 GB
VRAM_BUDGET_SINGLE_GB = 16.0  # Tesla V100 (physical GPU 1 under PCI_BUS_ID)
VRAM_GPU0_GB = 12.0           # RTX 3060 (physical GPU 0 under PCI_BUS_ID)
VRAM_GPU1_GB = 16.0           # Tesla V100 (physical GPU 1 under PCI_BUS_ID)

# Element size relative to the catalog kv_gb_per_1k_f16 figure (which assumes 2-byte f16/bf16).
KV_ELEM_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
    "q4_1": 0.625,
    "q5_0": 0.6875,
    "q5_1": 0.75,
    "iq4_nl": 0.5625,
}


def mib_to_gb(mib: str | float) -> float:
    return float(mib) / MIB_PER_GB


def kv_elem_bytes(type_name: str | None) -> float:
    if not type_name:
        return 2.0
    return KV_ELEM_BYTES.get(str(type_name).strip().lower(), 2.0)


def format_vram_estimate_text(used_gb: float, budget_gb: float) -> str:
    return f"~{used_gb:.1f} GB / {budget_gb:.1f} GB"


def modalities_block(config: dict[str, Any]) -> dict[str, list[str]]:
    """Return OpenCode-style input/output modalities for a catalog config."""
    raw = config.get("modalities")
    if not isinstance(raw, dict) and isinstance(config.get("opencode"), dict):
        raw = config["opencode"].get("modalities")
    if isinstance(raw, dict) and raw.get("input"):
        inputs = [str(item) for item in raw["input"]]
        outputs = [str(item) for item in (raw.get("output") or ["text"])]
        return {"input": inputs, "output": outputs or ["text"]}
    inputs = ["text"]
    if config.get("mmproj_key"):
        inputs.append("image")
    return {"input": inputs, "output": ["text"]}


def format_modalities(config: dict[str, Any] | None) -> str:
    """Compact ASCII label for the Parameters pane, e.g. 'text' or 'text, image'."""
    if not config:
        return ""
    return ", ".join(modalities_block(config)["input"])


def format_benchmark_summary(config: dict[str, Any] | None) -> str:
    """Compact ASCII benchmark readout from structured config['benchmarks']."""
    if not config:
        return ""
    bench = config.get("benchmarks")
    if not isinstance(bench, dict) or not bench:
        return "unmeasured"
    status = str(bench.get("status") or "unmeasured").strip().lower()
    if status == "unmeasured":
        return "unmeasured on 3060+V100"
    parts: list[str] = []
    if bench.get("pp_d0_tps") is not None or bench.get("tg_d0_tps") is not None:
        pp = f"{bench['pp_d0_tps']:.0f}" if bench.get("pp_d0_tps") is not None else "?"
        tg = f"{bench['tg_d0_tps']:.1f}" if bench.get("tg_d0_tps") is not None else "?"
        parts.append(f"d0 {pp}/{tg} t/s")
    if bench.get("pp_d32k_tps") is not None and bench.get("tg_d32k_tps") is not None:
        parts.append(f"32k {bench['pp_d32k_tps']:.0f}/{bench['tg_d32k_tps']:.1f} t/s")
    elif bench.get("pp_d32k_tps") is not None:
        parts.append(f"32k {bench['pp_d32k_tps']:.0f} pp")
    elif bench.get("tg_d32k_tps") is not None:
        parts.append(f"32k {bench['tg_d32k_tps']:.1f} tg")
    if bench.get("tg_d16k_tps") is not None and bench.get("tg_d32k_tps") is None:
        parts.append(f"16k {bench['tg_d16k_tps']:.1f} tg")
    if bench.get("live_prompt_tps") is not None and bench.get("live_gen_tps") is not None:
        lbl = f"live {bench['live_prompt_tps']:.0f}/{bench['live_gen_tps']:.1f} t/s"
        if bench.get("draft_accept") is not None:
            lbl += f" (acc {bench['draft_accept']:.2f})"
        parts.append(lbl)
    elif bench.get("live_gen_tps") is not None:
        lbl = f"live {bench['live_gen_tps']:.1f} tg"
        if bench.get("draft_accept") is not None:
            lbl += f" (acc {bench['draft_accept']:.2f})"
        parts.append(lbl)
    if bench.get("labels_per_min") is not None:
        parts.append(f"{bench['labels_per_min']:.1f} lbl/m")
    if bench.get("vram_3060_mib") is not None and bench.get("vram_v100_mib") is not None:
        g0 = mib_to_gb(bench["vram_3060_mib"])
        g1 = mib_to_gb(bench["vram_v100_mib"])
        parts.append(f"VRAM {g0:.1f}+{g1:.1f} GB")
    elif bench.get("vram_v100_mib") is not None:
        g1 = mib_to_gb(bench["vram_v100_mib"])
        parts.append(f"V100 {g1:.1f} GB")
    text = " | ".join(parts) if parts else status
    if status == "reference":
        text = "ref: " + text
    return text


def _runtime_from_config(config: dict[str, Any]) -> dict[str, Any]:
    extra = list(config.get("extra_args") or [])
    ctk = get_flag_value(extra, ["-ctk", "--cache-type-k"], "f16") or "f16"
    ctv = get_flag_value(extra, ["-ctv", "--cache-type-v"], ctk) or ctk
    ts = get_flag_value(extra, ["-ts", "--tensor-split"])
    fit = get_flag_value(extra, ["-fit", "--fit"])
    fit_on = (fit or "").lower() in {"on", "1", "true"}
    return {
        "ctx": int(config.get("ctx") or 0),
        "np": int(config.get("np") or 1),
        "ctk": ctk,
        "ctv": ctv,
        "ts": ts,
        "fit": fit_on,
    }


def _apply_overrides_to_runtime(runtime: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(runtime)
    if not overrides:
        return out
    if overrides.get("ctx") is not None:
        out["ctx"] = int(overrides["ctx"])
    if overrides.get("np") is not None:
        out["np"] = int(overrides["np"])
    if overrides.get("ctk"):
        out["ctk"] = str(overrides["ctk"])
    if overrides.get("ctv"):
        out["ctv"] = str(overrides["ctv"])
    if "ts" in overrides:
        out["ts"] = overrides["ts"]
    if "fit" in overrides:
        out["fit"] = bool(overrides["fit"])
    return out


def parse_cuda_visible_devices(env: dict[str, Any] | None) -> list[int] | None:
    """Return physical GPU indices in logical order, or None if unset/unparsed.

    Under CUDA_DEVICE_ORDER=PCI_BUS_ID on this catalog, index 0 is the 12 GB
    RTX 3060 and index 1 is the 16 GB Tesla V100. None means both cards are
    visible in that order. An explicit list such as [1] or [1, 0] remaps
    logical CUDA0/CUDA1, -ts, -mg, and -ot targets.
    """
    if not env or "CUDA_VISIBLE_DEVICES" not in env:
        return None
    raw = env.get("CUDA_VISIBLE_DEVICES")
    if raw is None or str(raw).strip() == "":
        return None
    out: list[int] = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        if re.fullmatch(r"\d+", part):
            out.append(int(part))
        else:
            return None
    return out or None


def compose_launch_env(
    plan_env: dict[str, Any] | None,
    inherited: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the process environment for llama-server.

    Always exports CUDA_DEVICE_ORDER=PCI_BUS_ID (unless the catalog overrides
    it). An inherited CUDA_VISIBLE_DEVICES is dropped unless the catalog set
    it, because a leftover 0, 1, or 1,0 silently remaps logical GPU ids and
    would invert -ts / -mg / -ot.
    """
    env = dict(inherited if inherited is not None else os.environ)
    plan_env = {str(k): str(v) for k, v in dict(plan_env or {}).items()}
    if "CUDA_VISIBLE_DEVICES" not in plan_env:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(plan_env)
    env["CUDA_DEVICE_ORDER"] = plan_env.get("CUDA_DEVICE_ORDER") or "PCI_BUS_ID"
    return env


def format_launch_env_prefix(plan_env: dict[str, Any] | None) -> str:
    plan_env = dict(plan_env or {})
    parts = [f"CUDA_DEVICE_ORDER={plan_env.get('CUDA_DEVICE_ORDER') or 'PCI_BUS_ID'}"]
    if "CUDA_VISIBLE_DEVICES" in plan_env:
        parts.append(f"CUDA_VISIBLE_DEVICES={plan_env['CUDA_VISIBLE_DEVICES']}")
    return " ".join(parts)


def _budget_gb(
    spec: dict[str, Any],
    runtime: dict[str, Any],
    env: dict[str, Any] | None = None,
) -> float:
    visible = parse_cuda_visible_devices(env)
    # A single visible device wins over -ts length: the other card is hidden.
    if visible is not None and len(visible) == 1:
        idx = visible[0]
        if idx == 0:
            return float(spec.get("vram_budget_3060_gb") or VRAM_GPU0_GB)
        if idx == 1:
            return float(spec.get("vram_budget_single_gb") or VRAM_GPU1_GB)
        return float(spec.get("vram_budget_single_gb") or VRAM_BUDGET_SINGLE_GB)
    ts = runtime.get("ts")
    fit = bool(runtime.get("fit"))
    if ts:
        parts = [p for p in str(ts).split(",") if p.strip()]
        gpus = max(1, len(parts))
    elif fit:
        gpus = int(spec.get("gpus") or 2)
    else:
        # No tensor split and no --fit: treat as a single-GPU fit.
        gpus = 1
    if gpus >= 2:
        return float(spec.get("vram_budget_gb") or VRAM_BUDGET_DUAL_GB)
    return float(spec.get("vram_budget_single_gb") or VRAM_BUDGET_SINGLE_GB)


def estimate_vram_gb(
    config: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate total VRAM for a catalog config, optionally with launch overrides.

    KV memory follows llama-server when -c/--ctx-size is set: that value is the
    total KV pool. -np partitions or shares the same pool (--kv-unified) and
    does not multiply KV size. A small per-slot compute buffer is added so
    changing -np still moves the estimate slightly.
    """
    spec = dict(config.get("vram_estimate") or {})
    runtime = _apply_overrides_to_runtime(_runtime_from_config(config), overrides)
    ctx = max(0, int(runtime["ctx"]))
    np_slots = max(1, int(runtime["np"]))
    k_bytes = kv_elem_bytes(runtime["ctk"])
    v_bytes = kv_elem_bytes(runtime["ctv"])
    # Catalog kv figures are for f16 (2 bytes) on K and V combined; scale by mean elem size.
    kv_scale = ((k_bytes + v_bytes) / 2.0) / 2.0
    weights = float(spec.get("weights_vram_gb") or 0.0)
    kv_per_1k = float(spec.get("kv_gb_per_1k_f16") or 0.0)
    swa_f16 = float(spec.get("kv_swa_gb_f16") or 0.0)
    swa_window = int(spec.get("kv_swa_window") or 0)
    overhead = float(spec.get("overhead_gb") or 1.3)
    kv_gb = kv_per_1k * (ctx / 1000.0) * kv_scale
    if swa_f16:
        frac = 1.0
        if swa_window > 0:
            frac = min(1.0, ctx / float(swa_window))
        kv_gb += swa_f16 * kv_scale * frac
    slot_overhead = 0.04 * max(0, np_slots - 1)
    used = weights + kv_gb + overhead + slot_overhead
    budget = _budget_gb(spec, runtime, config.get("env"))
    return {
        "used_gb": used,
        "budget_gb": budget,
        "weights_gb": weights,
        "kv_gb": kv_gb,
        "overhead_gb": overhead + slot_overhead,
        "text": format_vram_estimate_text(used, budget),
        "ctx": ctx,
        "np": np_slots,
        "ctk": runtime["ctk"],
        "ctv": runtime["ctv"],
        "basis": spec.get("basis") or "",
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
        used_gb = mib_to_gb(row["memory_used_mib"])
        total_gb = mib_to_gb(row["memory_total_mib"])
        free_gb = mib_to_gb(row["memory_free_mib"])
        lines.append(
            f"CUDA{row['index']} {row['name']}: {used_gb:.1f}/{total_gb:.1f} GB "
            f"({free_gb:.1f} free), util {row['util_pct']}%, "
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


def http_ok(url: str, path: str = "/health", timeout: float = 2.0) -> bool:
    try:
        import urllib.request

        with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def health_ok(url: str, timeout: float = 2.0) -> bool:
    return http_ok(url, "/health", timeout)


def find_server_on_port(port: int) -> dict[str, Any] | None:
    for item in running_servers():
        if item["port"] == port or port in (item.get("listening_ports") or []):
            return item
    return None


def server_matches_plan(server: dict[str, Any] | None, plan: dict[str, Any]) -> bool:
    """Return True if a running llama-server matches this exact launch plan."""
    if not server:
        return False
    running_cmd = list(server.get("cmd") or [])
    plan_cmd = list(plan.get("cmd") or [])
    if not running_cmd or not plan_cmd or len(running_cmd) != len(plan_cmd):
        return False
    if os.path.realpath(running_cmd[0]) != os.path.realpath(plan_cmd[0]):
        return False
    return running_cmd[1:] == plan_cmd[1:]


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



VRAM_FREE_MIB = 2048.0  # per-GPU used memory at or below this counts as freed


def comfyui_settings(
    catalog: dict[str, Any] | None = None,
    paths: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge catalog service metadata with resolved .local-paths.json entries."""
    if catalog is None:
        try:
            catalog = load_catalog()
        except Exception:
            catalog = {}
    if paths is None:
        try:
            paths = load_local_paths()
        except FileNotFoundError:
            paths = {}
    meta = ((catalog or {}).get("services") or {}).get("comfyui") or {}
    local = ((paths or {}).get("comfyui") or {})
    port = int(local.get("port") or meta.get("port") or 8188)
    host = str(local.get("host") or meta.get("host") or "127.0.0.1")
    health_path = str(local.get("health_path") or meta.get("health_path") or "/system_stats")
    settings = {
        "name": str(meta.get("name") or local.get("name") or "ComfyUI"),
        "port": port,
        "host": host,
        "health_path": health_path,
        "url": f"http://{host}:{port}",
        "vram_free_mib": float(local.get("vram_free_mib") or meta.get("vram_free_mib") or VRAM_FREE_MIB),
        "start": local.get("start") or "",
        "dir": local.get("dir") or "",
        "venv": local.get("venv") or "",
        "pidfile": local.get("pidfile") or "",
        "notes": meta.get("notes") or "",
    }
    return settings


def comfyui_configured(settings: dict[str, Any] | None = None) -> bool:
    settings = settings or comfyui_settings()
    start = settings.get("start") or ""
    return bool(start) and Path(start).is_file() and os.access(start, os.X_OK)


def _cmdline_text(cmd: list[str]) -> str:
    return " ".join(cmd)


def _looks_like_comfyui(
    cmd: list[str],
    cwd: str,
    settings: dict[str, Any] | None = None,
) -> bool:
    if not cmd:
        return False
    joined = _cmdline_text(cmd)
    has_main = "main.py" in joined or any(str(part).endswith("main.py") for part in cmd)
    if not has_main:
        return False
    settings = settings or {}
    venv = settings.get("venv") or ""
    comfy_dir = settings.get("dir") or ""
    if venv and any(venv in str(part) for part in cmd):
        return True
    if comfy_dir and (comfy_dir in (cwd or "") or any(comfy_dir in str(part) for part in cmd)):
        return True
    lowered = (joined + " " + (cwd or "")).lower()
    return "comfyui" in lowered


def _pidfile_pid(pidfile: str) -> int | None:
    if not pidfile:
        return None
    path = Path(pidfile)
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        return int(raw.split()[0]) if raw else None
    except (OSError, ValueError):
        return None


def find_comfyui_processes(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    settings = settings or comfyui_settings()
    found: list[dict[str, Any]] = []
    seen: set[int] = set()
    proc = Path("/proc")
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            cmd, cwd = _read_cmd_and_cwd(pid)
            if not _looks_like_comfyui(cmd, cwd, settings):
                continue
            listen = _listening_ports(pid)
            port = settings["port"] if settings["port"] in listen else (sorted(listen)[0] if listen else settings["port"])
            found.append({"pid": pid, "cmd": cmd, "cwd": cwd, "port": port, "listening_ports": sorted(listen)})
            seen.add(pid)
    pid = _pidfile_pid(str(settings.get("pidfile") or ""))
    if pid and pid not in seen and Path(f"/proc/{pid}").exists():
        cmd, cwd = _read_cmd_and_cwd(pid)
        if _looks_like_comfyui(cmd, cwd, settings) or not cmd:
            listen = _listening_ports(pid)
            found.append({"pid": pid, "cmd": cmd, "cwd": cwd, "port": settings["port"], "listening_ports": sorted(listen)})
    found.sort(key=lambda item: item["pid"])
    return found


def comfyui_status(
    catalog: dict[str, Any] | None = None,
    paths: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = comfyui_settings(catalog, paths)
    procs = find_comfyui_processes(settings)
    healthy = http_ok(settings["url"], settings["health_path"], timeout=2.0)
    running = bool(procs) or healthy or port_in_use(settings["port"], settings["host"])
    return {
        **settings,
        "running": running,
        "healthy": healthy,
        "configured": comfyui_configured(settings),
        "processes": procs,
        "pid": procs[0]["pid"] if procs else _pidfile_pid(str(settings.get("pidfile") or "")),
    }


def format_occupancy(
    servers: list[dict[str, Any]] | None = None,
    comfy: dict[str, Any] | None = None,
) -> str:
    """One-line summary of which GPU occupant is active: llama, ComfyUI, both, or none."""
    servers = running_servers() if servers is None else servers
    comfy = comfyui_status() if comfy is None else comfy
    parts: list[str] = []
    if comfy and comfy.get("running"):
        name = comfy.get("name") or "ComfyUI"
        port = comfy.get("port") or "?"
        pid = comfy.get("pid")
        bit = f"{name} on port {port}"
        if pid:
            bit += f" pid {pid}"
        if comfy.get("healthy"):
            bit += f" ({comfy.get('url')})"
        parts.append(bit)
    for item in servers or []:
        port = item.get("port") if item.get("port") is not None else "?"
        parts.append(f"llama-server on port {port} pid {item['pid']}")
    if not parts:
        return "Active: none (GPUs are free)"
    if len(parts) == 1:
        return "Active: " + parts[0]
    return "Active: " + " and ".join(parts) + " (both holding VRAM)"


def vram_used_mib(rows: list[dict[str, str]] | None = None) -> list[float]:
    rows = gpu_status() if rows is None else rows
    used: list[float] = []
    for row in rows or []:
        try:
            used.append(float(row["memory_used_mib"]))
        except (TypeError, ValueError, KeyError):
            continue
    return used


def vram_is_freed(rows: list[dict[str, str]] | None = None, threshold_mib: float = VRAM_FREE_MIB) -> bool:
    used = vram_used_mib(rows)
    return bool(used) and all(value <= float(threshold_mib) for value in used)


def wait_for_vram_free(
    timeout: float = 45.0,
    interval: float = 0.4,
    threshold_mib: float = VRAM_FREE_MIB,
    pump: Any = None,
) -> dict[str, Any]:
    """Poll nvidia-smi until every GPU is at or under threshold_mib, or time out."""
    start = time.time()
    last = gpu_status()
    while True:
        last = gpu_status()
        if vram_is_freed(last, threshold_mib=threshold_mib):
            return {
                "freed": True,
                "elapsed": time.time() - start,
                "rows": last,
                "message": "VRAM is free.\n" + format_gpu_status(last),
            }
        if time.time() - start >= timeout:
            return {
                "freed": False,
                "elapsed": time.time() - start,
                "rows": last,
                "message": "Timed out waiting for VRAM to free.\n" + format_gpu_status(last),
            }
        if pump:
            pump(interval)
        else:
            time.sleep(interval)


def _signal_pids(pids: list[int], timeout: float = 15.0) -> dict[str, Any]:
    result = {"pids": list(pids), "stopped": False, "message": ""}
    if not pids:
        result["stopped"] = True
        result["message"] = "No processes to stop."
        return result
    for pid in pids:
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        if all(not Path(f"/proc/{pid}").exists() for pid in pids):
            result["stopped"] = True
            result["message"] = "Stopped pids " + ", ".join(str(p) for p in pids) + "."
            return result
        time.sleep(0.2)
    for pid in pids:
        if Path(f"/proc/{pid}").exists():
            try:
                os.kill(pid, 9)
            except OSError:
                pass
    alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
    result["stopped"] = not alive
    if result["stopped"]:
        result["message"] = "Forced stop of pids " + ", ".join(str(p) for p in pids) + "."
    else:
        result["message"] = "Still running: " + ", ".join(str(p) for p in alive) + "."
    return result


def stop_all_llama_servers(timeout: float = 8.0, dry_run: bool = False) -> dict[str, Any]:
    servers = running_servers()
    if not servers:
        return {"stopped": True, "servers": [], "message": "No llama-server is running.", "dry_run": dry_run}
    if dry_run:
        ports = [str(item.get("port") or item["pid"]) for item in servers]
        return {
            "stopped": False,
            "servers": servers,
            "message": "Would stop llama-server on " + ", ".join(ports) + ".",
            "dry_run": True,
        }
    messages = []
    for item in servers:
        if item.get("port") is not None:
            messages.append(stop_port(int(item["port"]), timeout=timeout, dry_run=False)["message"])
        else:
            messages.append(_signal_pids([int(item["pid"])], timeout=timeout)["message"])
    leftover = running_servers()
    return {
        "stopped": not leftover,
        "servers": servers,
        "leftover": leftover,
        "message": " ".join(messages),
        "dry_run": False,
    }


def stop_comfyui(
    catalog: dict[str, Any] | None = None,
    paths: dict[str, Any] | None = None,
    timeout: float = 15.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    settings = comfyui_settings(catalog, paths)
    procs = find_comfyui_processes(settings)
    pids = [int(item["pid"]) for item in procs]
    result: dict[str, Any] = {
        "stopped": False,
        "pids": pids,
        "dry_run": dry_run,
        "message": "",
        "settings": settings,
    }
    if not pids and not settings.get("pidfile"):
        if not port_in_use(settings["port"], settings["host"]) and not http_ok(settings["url"], settings["health_path"]):
            result["stopped"] = True
            result["message"] = "ComfyUI is not running."
            return result
    if dry_run:
        result["message"] = "Would stop ComfyUI pids " + (", ".join(str(p) for p in pids) or "(port " + str(settings["port"]) + ")") + "."
        return result
    start = settings.get("start") or ""
    if start and Path(start).is_file() and os.access(start, os.X_OK):
        try:
            proc = subprocess.run(
                [start, "--stop"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout + 5,
                check=False,
            )
            result["script_output"] = (proc.stdout or "").strip()
        except (subprocess.TimeoutExpired, OSError) as exc:
            result["script_output"] = str(exc)
    leftover = find_comfyui_processes(settings)
    if leftover:
        sweep = _signal_pids([int(item["pid"]) for item in leftover], timeout=timeout)
        result["sweep"] = sweep["message"]
    pidfile = settings.get("pidfile") or ""
    if pidfile:
        try:
            Path(pidfile).unlink(missing_ok=True)
        except OSError:
            pass
    still = find_comfyui_processes(settings)
    still_up = bool(still) or http_ok(settings["url"], settings["health_path"], timeout=1.0)
    result["stopped"] = not still_up
    result["pids"] = [int(item["pid"]) for item in still] if still else pids
    if result["stopped"]:
        result["message"] = "Stopped ComfyUI."
    else:
        result["message"] = "ComfyUI did not stop completely."
    extra = result.get("script_output") or ""
    if extra:
        result["message"] += "\n" + extra
    return result


def start_comfyui(
    catalog: dict[str, Any] | None = None,
    paths: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    settings = comfyui_settings(catalog, paths)
    start = settings.get("start") or ""
    if not start:
        return {"started": False, "message": "ComfyUI start command is not set in .local-paths.json.", "settings": settings}
    if not Path(start).is_file() or not os.access(start, os.X_OK):
        return {"started": False, "message": f"ComfyUI start script is missing or not executable: {start}", "settings": settings}
    if dry_run:
        return {"started": False, "dry_run": True, "message": f"Would run {start}", "settings": settings}
    if http_ok(settings["url"], settings["health_path"], timeout=2.0):
        return {"started": True, "already": True, "message": f"ComfyUI is already running at {settings['url']}", "settings": settings}
    try:
        proc = subprocess.run(
            [start],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )
        output = (proc.stdout or "").strip()
        ok = proc.returncode == 0 or http_ok(settings["url"], settings["health_path"], timeout=2.0)
        message = output or (f"Started ComfyUI at {settings['url']}." if ok else "ComfyUI start script failed.")
        return {"started": ok, "message": message, "returncode": proc.returncode, "settings": settings}
    except subprocess.TimeoutExpired:
        if http_ok(settings["url"], settings["health_path"], timeout=2.0):
            return {"started": True, "message": f"ComfyUI is up at {settings['url']} (start script still running).", "settings": settings}
        return {"started": False, "message": "Timed out starting ComfyUI.", "settings": settings}
    except OSError as exc:
        return {"started": False, "message": f"Could not start ComfyUI: {exc}", "settings": settings}


def _tail_text(path: str, max_lines: int = 12) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:]).strip()


def launch_server(
    plan: dict[str, Any],
    state_dir: str,
    log_name: str,
    dry_run: bool = False,
    early_check_sec: float = 0.6,
) -> dict[str, Any]:
    if dry_run:
        return {"dry_run": True, "started": False, "pid": None, "log": None, "message": "Dry run; server not started.", "cmd": plan["cmd"]}
    os.makedirs(state_dir, exist_ok=True)
    log_path = os.path.join(state_dir, log_name)
    pid_path = os.path.join(state_dir, Path(log_name).with_suffix(".pid").name)
    env = compose_launch_env(plan.get("env"), inherited=os.environ)
    with open(log_path, "ab") as log_fh:
        log_fh.write(f"Command: {plan['quoted']}\n".encode())
        log_fh.flush()
        proc = subprocess.Popen(
            plan["cmd"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    Path(pid_path).write_text(str(proc.pid) + "\n", encoding="utf-8")
    if early_check_sec > 0:
        time.sleep(early_check_sec)
        rc = proc.poll()
        if rc is not None:
            tail = _tail_text(log_path, max_lines=12)
            msg = f"llama-server (pid {proc.pid}) exited immediately with code {rc}. Log: {log_path}"
            if tail:
                msg += f"\n\nLast log lines:\n{tail}"
            return {"dry_run": False, "started": False, "returncode": rc, "pid": proc.pid, "log": log_path, "pidfile": pid_path, "message": msg}
    return {"dry_run": False, "started": True, "pid": proc.pid, "log": log_path, "pidfile": pid_path, "message": f"Started pid {proc.pid}. Log: {log_path}"}
