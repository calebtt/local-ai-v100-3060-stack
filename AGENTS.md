# Agent notes for the 3060 + V100 local AI stack

This repository is a catalog plus tools, not a vendored llama.cpp tree.

## Do

- Treat `catalog.json` as the source of truth for backends, flags, ports, and OpenCode metadata.
- Keep personal paths in the gitignored `.local-paths.json` only. The committed `.local-paths.example.json` must stay generic (`./builds/...`, `./models/...`, `~/...`). In `catalog.json` `extra_args`, use `{model:<key>}` for a path that lives in `.local-paths.json` (for example a draft GGUF); never put `/home/<user>` or media-mount paths in the catalog.
- Keep thinking **on** for every `category: interactive` config. Never add `--reasoning off`, `--reasoning-budget 0`, or `enable_thinking: false` to an interactive entry. Batch configs may disable thinking; say so in `notes`.
- Use a 65536 OpenCode output cap for interactive profiles unless there is a specific reason not to.
- Export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on this hardware. Tensor splits assume CUDA0 is the RTX 3060 12GB and CUDA1 is the Tesla V100-SXM2-16GB. Leave `CUDA_VISIBLE_DEVICES` unset unless a catalog config pins a single card (Bonsai uses `CUDA_VISIBLE_DEVICES=1` so the V100 is logical GPU 0).
- Prefer the `v100mmq` backend (`af5c58347`, CUDA architectures `70-real;86-real`, PR #32504) for new general-purpose runs. For head-dim-256 models (Qwen 27B, Flash-Next, Qwen 3.6, Gemma 4), prefer the `v100mmq-fa256` copies, which add the Volta FA `nbatch_V2` 64→128 patch (issue #32810).
- Build backends with `scripts/build-backend.sh` into `builds/`. Do not modify any llama.cpp checkout outside this repo unless the user explicitly asks.
- Run `python3 scripts/sync-opencode.py --dry-run` and show the plan before `--apply`. Always back up the live OpenCode config first.
- Run `scripts/check-prereqs.sh` and `python3 scripts/launch-config.py --dry-run --config <id>` after changing flags.
- Keep public files free of secrets, `/home/<user>`, media-mount paths, hostnames, and real `apiKey` values.

## Don't

- Don't push to GitHub or create remotes unless the user explicitly asks, after reviewing the files.
- Don't commit `.local-paths.json`, logs, GGUFs, or `builds/`.
- Don't unload a running model, change GPU power limits, or start a long GPU job unless the user asked for that exact action. The graphical launcher may stop llama-server or ComfyUI when the user clicks Launch Selected or Load ComfyUI; that is intentional. Do not change the V100 power limit.
- Keep ComfyUI install and start-script paths in the gitignored `.local-paths.json` only (`comfyui.start`, `comfyui.dir`, `comfyui.venv`, `comfyui.pidfile`).
- Don't publish a live `~/.config/opencode/opencode.jsonc`. The example file uses `local-not-needed`.
- Don't replace a small patch set with a full llama.cpp fork.

## Useful commands

```bash
python3 scripts/launch-config.py --list
python3 scripts/launch-config.py --config bolt-fast-128k --dry-run
python3 scripts/launch-config.py --status
python3 scripts/sync-opencode.py --dry-run --prune-stale
python3 scripts/sync-opencode.py --set-default bolt-fast-128k --dry-run
./scripts/build-backend.sh --dry-run kolibri
./scripts/check-prereqs.sh
./scripts/smoke-test.sh          # only checks an already-running server
/usr/bin/python3 launcher_gui.py
```

## Hardware reminder

Documented in the README and `catalog.json`: Gigabyte Z790 AORUS ELITE X AX, Intel Core i7-12700KF, 128 GB DDR5, RTX 3060 12GB + Tesla V100-SXM2-16GB. The board product name is public hardware and is fine to mention. A machine hostname is not.
