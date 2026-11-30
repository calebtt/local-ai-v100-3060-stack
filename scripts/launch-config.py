#!/usr/bin/env python3
"""Launch, preview, or stop a catalog model configuration."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import stacklib  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Config id from catalog.json")
    parser.add_argument("--backend", help="Backend id (defaults to the config's recommended backend)")
    parser.add_argument("--dry-run", action="store_true", help="Print the command; do not start or stop a server")
    parser.add_argument("--launch", action="store_true", help="Start llama-server for the selected config")
    parser.add_argument("--stop", action="store_true", help="Stop the llama-server on this config's port (or --port)")
    parser.add_argument("--port", type=int, help="Port override for launch, --stop, or status lookup")
    parser.add_argument("--ctx", type=int, help="Override context size (-c) for launch or dry-run")
    parser.add_argument("--np", type=int, help="Override parallel slots (-np) for launch or dry-run")
    parser.add_argument("--ts", help="Override GPU tensor split (-ts), e.g. 11,16")
    parser.add_argument("--reasoning-budget", type=int, help="Override --reasoning-budget for launch or dry-run")
    parser.add_argument("--list", action="store_true", help="List catalog configs and exit")
    parser.add_argument("--status", action="store_true", help="Show GPU and running llama-server status")
    return parser.parse_args()


def list_configs(catalog: dict) -> None:
    print(f"{'ID':<32} {'CAT':<12} {'PORT':<6} {'CTX':<8} {'BACKEND':<22} NAME")
    for item in catalog["configs"]:
        print(
            f"{item['id']:<32} {item['category']:<12} {item['port']:<6} {item['ctx']:<8} "
            f"{item['default_backend']:<22} {item['name']}"
        )


def main() -> int:
    args = parse_args()
    catalog = stacklib.load_catalog()
    if args.list:
        list_configs(catalog)
        return 0
    if args.status:
        catalog = stacklib.load_catalog()
        try:
            paths = stacklib.load_local_paths()
        except FileNotFoundError:
            paths = {}
        comfy = stacklib.comfyui_status(catalog, paths)
        print(stacklib.format_gpu_status())
        print(stacklib.format_occupancy(stacklib.running_servers(), comfy))
        print(stacklib.format_running_servers())
        return 0

    if args.stop and not args.config and args.port is None:
        print("--stop requires --config or --port", file=sys.stderr)
        return 2
    if args.stop and not args.config:
        result = stacklib.stop_port(args.port, dry_run=args.dry_run)
        print(result["message"])
        return 0 if args.dry_run or result["stopped"] or "No llama-server" in result["message"] else 1

    if not args.config:
        print("Specify --config ID (or --list / --status).", file=sys.stderr)
        return 2

    config = stacklib.get_config(catalog, args.config)
    backend_id = args.backend or config["default_backend"]
    if backend_id not in config["compatible_backends"]:
        print(
            f"Warning: backend '{backend_id}' is not in compatible_backends for {config['id']}: "
            f"{', '.join(config['compatible_backends'])}",
            file=sys.stderr,
        )
    stacklib.get_backend(catalog, backend_id)
    paths = stacklib.load_local_paths()
    overrides: dict = {}
    if args.port is not None and not args.stop:
        overrides["port"] = args.port
    if args.ctx is not None:
        overrides["ctx"] = args.ctx
    if args.np is not None:
        overrides["np"] = args.np
    if args.ts:
        overrides["ts"] = args.ts
    if args.reasoning_budget is not None:
        overrides["reasoning_budget"] = args.reasoning_budget
        overrides["reasoning"] = "off" if args.reasoning_budget == 0 else "on"
    plan = stacklib.build_command(config, backend_id, paths, overrides=overrides or None)

    print(f"Config:   {config['id']}  ({config['name']})")
    print(f"Category: {config['category']}")
    print(f"Backend:  {backend_id}")
    print(f"Binary:   {plan['binary']}  [{'ok' if plan['binary_status']['executable'] else 'MISSING'}]")
    print(f"Model:    {plan['model']}  [{'ok' if plan['model_status']['exists'] else 'MISSING'}]")
    if plan["mmproj"]:
        print(f"mmproj:   {plan['mmproj']}  [{'ok' if plan['mmproj_status']['exists'] else 'MISSING'}]")
    for extra_m in plan.get("extra_model_statuses") or []:
        print(
            f"Extra({extra_m['key']}): {extra_m['path']}  [{'ok' if extra_m['exists'] else 'MISSING'}]"
        )
    print(f"Port:     {plan['port']}")
    print(f"Context:  {plan['ctx']}")
    print(f"Slots:    {plan['np']}")
    print(f"URL:      {plan['url']}/v1")
    print(f"Thinking: {config.get('thinking', 'on')}")
    print(f"Bench:    {stacklib.format_benchmark_summary(config)}")
    print("Command:")
    print(f"  {stacklib.format_launch_env_prefix(plan['env'])} {plan['quoted']}")

    if args.stop:
        port = args.port or plan["port"]
        result = stacklib.stop_port(port, dry_run=args.dry_run)
        print(result["message"])
        return 0 if args.dry_run or result["stopped"] or "No llama-server" in result["message"] else 1

    if args.launch and not args.dry_run:
        if not plan["binary_status"]["executable"]:
            print("Cannot launch: llama-server binary is missing.", file=sys.stderr)
            return 1
        if not plan["model_status"]["exists"]:
            print("Cannot launch: model file is missing.", file=sys.stderr)
            return 1
        if plan["mmproj_status"] and not plan["mmproj_status"]["exists"]:
            print("Cannot launch: mmproj file is missing.", file=sys.stderr)
            return 1
        missing_extra = [
            item["key"] for item in (plan.get("extra_model_statuses") or []) if not item["exists"]
        ]
        if missing_extra:
            print(f"Cannot launch: extra model file(s) missing: {', '.join(missing_extra)}", file=sys.stderr)
            return 1
        on_port = stacklib.find_server_on_port(plan["port"])
        if stacklib.health_ok(plan["url"]) and stacklib.server_matches_plan(on_port, plan):
            print(f"Already running at {plan['url']}")
            return 0
        if stacklib.running_servers():
            print(
                "Another llama-server is running. Stop it first "
                f"(python3 scripts/launch-config.py --stop --port PORT). "
                f"Running:\n{stacklib.format_running_servers()}",
                file=sys.stderr,
            )
            return 1
        state_dir = paths.get("state_dir") or str(Path.home() / ".local/state/llamacpp")
        result = stacklib.launch_server(plan, state_dir, f"{config['id']}.log", dry_run=False)
        print(result["message"])
        return 0 if result.get("started", True) else 1

    if args.dry_run or not args.launch:
        print("Dry run; server not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
