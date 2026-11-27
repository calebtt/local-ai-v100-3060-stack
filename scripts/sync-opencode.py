#!/usr/bin/env python3
"""Sync llama.cpp provider blocks in an OpenCode config from catalog.json.

Preserves existing apiKey values, non-llama.cpp providers, and plugins.
Does not change model/small_model unless --set-default is passed.
Never prints secret values.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import stacklib  # noqa: E402

DUMMY_KEY = "local-not-needed"


def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments that are not inside strings. Leaves https:// alone."""
    out = []
    i = 0
    n = len(text)
    in_string = False
    escape = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] not in "\n\r":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def load_jsonc(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    return json.loads(strip_jsonc(raw))


def dumps_jsonc(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2) + "\n"


def expand_target(path_value: str) -> Path:
    return Path(stacklib.expand_user_path(path_value))


def opencode_entries(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    seen: set[tuple[str, str]] = set()
    for config in catalog["configs"]:
        meta = config.get("opencode") or {}
        if not meta.get("include_in_opencode"):
            continue
        key = (meta["provider_id"], meta["model_id"])
        if key in seen:
            continue
        seen.add(key)
        entries.append({"config": config, "meta": meta})
    return entries


def desired_providers(catalog: dict[str, Any]) -> dict[str, Any]:
    providers: dict[str, Any] = {}
    for item in opencode_entries(catalog):
        meta = item["meta"]
        config = item["config"]
        provider_id = meta["provider_id"]
        model_id = meta["model_id"]
        provider = providers.setdefault(
            provider_id,
            {
                "npm": "@ai-sdk/openai-compatible",
                "name": meta.get("provider_name") or meta.get("display_name") or config["name"],
                "options": {
                    "baseURL": f"http://{config.get('host', '127.0.0.1')}:{config['port']}/v1",
                    "apiKey": DUMMY_KEY,
                },
                "models": {},
            },
        )
        # Prefer the first included config's port if two models share a provider
        # (e.g. Nemotron vision + text on 5003). Keep both models.
        model_body = {
            "name": meta.get("display_name") or config["name"],
            "tool_call": bool(meta.get("tool_call", True)),
            "limit": {
                "context": int(meta.get("context") or config["ctx"]),
                "output": int(meta.get("output") or config.get("output_limit") or 65536),
            },
            "modalities": stacklib.modalities_block(config),
        }
        provider["models"][model_id] = model_body
        # If this provider already existed in the desired map with a generic name,
        # keep a provider-level name that is stable.
        if provider_id == "llamacpp-nemotron":
            provider["name"] = "llama.cpp Nemotron"
    return providers


def is_llamacpp_provider(provider_id: str, body: dict[str, Any]) -> bool:
    if provider_id.startswith("llamacpp-") or provider_id.startswith("llama.cpp"):
        return True
    npm = (body or {}).get("npm") or ""
    base = ((body or {}).get("options") or {}).get("baseURL") or ""
    return "openai-compatible" in npm and "127.0.0.1:" in str(base)


def redact_for_display(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if re.search(r"api[_-]?key|token|secret|password", str(key), re.I):
                out[key] = "<redacted>"
            else:
                out[key] = redact_for_display(item)
        return out
    if isinstance(value, list):
        return [redact_for_display(item) for item in value]
    return value


def deep_equal_ignore_keys(left: Any, right: Any, ignore: set[str]) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        keys = (set(left) | set(right)) - ignore
        return all(deep_equal_ignore_keys(left.get(k), right.get(k), ignore) for k in keys)
    return left == right


def plan_sync(
    existing: dict[str, Any],
    catalog: dict[str, Any],
    prune_stale: bool,
) -> dict[str, Any]:
    current = existing.get("provider") or {}
    desired = desired_providers(catalog)
    desired_ids = set(desired)
    additions: list[str] = []
    updates: list[dict[str, Any]] = []
    stale: list[dict[str, Any]] = []
    unchanged: list[str] = []

    new_providers = copy.deepcopy(current)

    for provider_id, body in desired.items():
        if provider_id not in current:
            additions.append(provider_id)
            new_providers[provider_id] = copy.deepcopy(body)
            continue
        merged = copy.deepcopy(current[provider_id])
        existing_key = ((merged.get("options") or {}).get("apiKey"))
        merged["npm"] = body["npm"]
        merged["name"] = body["name"]
        options = dict(merged.get("options") or {})
        options["baseURL"] = body["options"]["baseURL"]
        if existing_key:
            options["apiKey"] = existing_key
        elif "apiKey" not in options:
            options["apiKey"] = DUMMY_KEY
        merged["options"] = options
        models = dict(merged.get("models") or {})
        models.update(copy.deepcopy(body["models"]))
        merged["models"] = models
        if deep_equal_ignore_keys(merged, current[provider_id], {"apiKey"}):
            unchanged.append(provider_id)
        else:
            # Summarize without secrets
            old_url = ((current[provider_id].get("options") or {}).get("baseURL"))
            new_url = options.get("baseURL")
            old_models = sorted((current[provider_id].get("models") or {}).keys())
            new_models = sorted(models.keys())
            updates.append(
                {
                    "id": provider_id,
                    "old_baseURL": old_url,
                    "new_baseURL": new_url,
                    "old_models": old_models,
                    "new_models": new_models,
                    "name": body["name"],
                }
            )
        new_providers[provider_id] = merged

    for provider_id, body in current.items():
        if provider_id in desired_ids:
            continue
        if is_llamacpp_provider(provider_id, body):
            url = ((body.get("options") or {}).get("baseURL"))
            stale.append({"id": provider_id, "baseURL": url})
            if prune_stale:
                new_providers.pop(provider_id, None)

    result = copy.deepcopy(existing)
    result["provider"] = new_providers
    # Do not touch model / small_model / plugins / websearch / compaction here.
    # --set-default may adjust model and small_model after this plan is built.
    return {
        "result": result,
        "additions": additions,
        "updates": updates,
        "stale": stale,
        "unchanged": unchanged,
        "prune_stale": prune_stale,
        "default_model": None,
        "default_skip": None,
    }


def render_plan(plan: dict[str, Any]) -> str:
    lines = []
    if plan["additions"]:
        lines.append("Additions:")
        for provider_id in plan["additions"]:
            lines.append(f"  + {provider_id}")
    else:
        lines.append("Additions: none")
    if plan["updates"]:
        lines.append("Updates:")
        for item in plan["updates"]:
            extra = ""
            if item["old_baseURL"] != item["new_baseURL"]:
                extra += f"  {item['old_baseURL']} -> {item['new_baseURL']}"
            if item["old_models"] != item["new_models"]:
                extra += f"  models {item['old_models']} -> {item['new_models']}"
            lines.append(f"  ~ {item['id']}: {item['name']}{extra}")
    else:
        lines.append("Updates: none")
    if plan["stale"]:
        verb = "would remove" if plan["prune_stale"] else "present (pass --prune-stale to remove)"
        lines.append(f"Stale llama.cpp providers ({verb}):")
        for item in plan["stale"]:
            lines.append(f"  - {item['id']}  {item.get('baseURL') or ''}")
    else:
        lines.append("Stale llama.cpp providers: none")
    lines.append(f"Unchanged llama.cpp providers: {len(plan['unchanged'])}")
    if plan.get("default_skip"):
        lines.append(plan["default_skip"])
    elif plan.get("default_model"):
        item = plan["default_model"]
        old_model = item.get("old_model") or "(unset)"
        old_small = item.get("old_small_model") or "(unset)"
        lines.append(
            f"Set default model and small_model to {item['value']} "
            f"(was model={old_model}, small_model={old_small})"
        )
    return "\n".join(lines)


def write_example(catalog: dict[str, Any], dest: Path) -> None:
    providers = desired_providers(catalog)
    # Example is public: dummy key only.
    data = {
        "$schema": "https://opencode.ai/config.json",
        "provider": providers,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(dumps_jsonc(data), encoding="utf-8")


def backup_file(src: Path, backups_dir: Path) -> Path:
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = backups_dir / f"opencode.jsonc.{stamp}.bak"
    shutil.copy2(src, dest)
    return dest


def apply_set_default(plan: dict[str, Any], catalog: dict[str, Any], config_id: str) -> dict[str, Any]:
    """Set model and small_model to provider_id/model_id when the config has an OpenCode profile."""
    try:
        config = stacklib.get_config(catalog, config_id)
    except KeyError:
        plan["default_skip"] = f"Unknown config id: {config_id}"
        plan["default_error"] = True
        return plan
    meta = config.get("opencode") or {}
    if not meta.get("include_in_opencode"):
        plan["default_skip"] = (
            f"Config '{config_id}' has no OpenCode profile "
            "(batch-only or not included); not changing model or small_model."
        )
        return plan
    provider_id = meta["provider_id"]
    model_id = meta["model_id"]
    value = f"{provider_id}/{model_id}"
    result = plan["result"]
    plan["default_model"] = {
        "id": config_id,
        "value": value,
        "old_model": result.get("model"),
        "old_small_model": result.get("small_model"),
    }
    result["model"] = value
    result["small_model"] = value
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Show the plan; do not write the live config")
    parser.add_argument("--apply", action="store_true", help="Write the live OpenCode config after backing it up")
    parser.add_argument("--prune-stale", action="store_true", help="Remove llama.cpp providers that are not in the catalog")
    parser.add_argument("--write-example", action="store_true", help="Write the scrubbed opencode/opencode.jsonc.example")
    parser.add_argument("--target", help="Override path to opencode.jsonc")
    parser.add_argument(
        "--set-default",
        metavar="CONFIG_ID",
        help="Also set model and small_model to this config's provider/model (works with --dry-run and --apply)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.dry_run and not args.apply and not args.write_example:
        args.dry_run = True

    catalog = stacklib.load_catalog()
    example_path = ROOT / "opencode" / "opencode.jsonc.example"
    if args.write_example or args.apply or args.dry_run:
        write_example(catalog, example_path)
        print(f"Wrote scrubbed example: {example_path}")

    paths = None
    try:
        paths = stacklib.load_local_paths()
    except FileNotFoundError as exc:
        if args.apply:
            print(exc, file=sys.stderr)
            return 1

    target_value = args.target
    if not target_value:
        if paths and paths.get("opencode_config"):
            target_value = paths["opencode_config"]
        else:
            target_value = str(Path.home() / ".config/opencode/opencode.jsonc")
    target = expand_target(target_value)

    if not target.is_file():
        print(f"OpenCode config not found: {target}", file=sys.stderr)
        return 1 if args.apply else 0

    existing = load_jsonc(target)
    plan = plan_sync(existing, catalog, prune_stale=args.prune_stale)
    if args.set_default:
        plan = apply_set_default(plan, catalog, args.set_default)
    print(f"Target: {target}")
    print(render_plan(plan))
    if plan.get("default_error"):
        return 2

    if args.dry_run and not args.apply:
        print("Dry run; live OpenCode config was not modified.")
        return 0

    if not args.apply:
        return 0

    backups_dir = Path(paths["backups_dir"]) if paths and paths.get("backups_dir") else Path.home() / "backups"
    backup = backup_file(target, backups_dir)
    print(f"Backup: {backup}")
    target.write_text(dumps_jsonc(plan["result"]), encoding="utf-8")
    print(f"Updated {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
