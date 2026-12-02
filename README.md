# Local AI stack for an RTX 3060 12GB + Tesla V100-SXM2-16GB

A catalog of local GGUF configs, pinned llama.cpp backends (small patches, not full forks), an OpenCode profile sync tool, and a native GTK 3 launcher that can also swap with ComfyUI. Tuned for a mixed Volta + Ampere desktop: an Intel Core i7-12700KF with 128 GB DDR5, an RTX 3060 12GB, and a Tesla V100 SXM2 16GB on a PCIe adapter.

This repository does **not** vendor a full llama.cpp fork. Backends are pinned upstream (or third-party) commits plus, where needed, a small patch under `patches/`.

If you are an AI coding agent, start with [AGENTS.md](AGENTS.md). The machine-readable source of truth is [catalog.json](catalog.json).

## Hardware

These configs were tuned on the following machine. Other hardware may need different tensor splits, context lengths, or expert offload.

| Part | Details |
|---|---|
| Board | Gigabyte Z790 AORUS ELITE X AX |
| CPU | Intel Core i7-12700KF (8P+4E, 20 threads, no iGPU) |
| System RAM | 128 GB DDR5 (about 125.6 GiB usable) |
| CUDA0 | NVIDIA GeForce RTX 3060 12 GB |
| CUDA1 | NVIDIA Tesla V100-SXM2-16GB on an SXM2-to-PCIe adapter (passively cooled; needs forced airflow) |
| Device order | `CUDA_DEVICE_ORDER=PCI_BUS_ID` (required so `-ts` is not inverted). Leave `CUDA_VISIBLE_DEVICES` unset unless a config pins one card; a leftover `0`, `1`, or `1,0` remaps logical GPU ids. |
| Driver | Proprietary NVIDIA driver for Volta, for example `nvidia-driver-580`. The open kernel module does not support the V100. |
| OS / CUDA (tested) | Ubuntu 24.04 LTS, CUDA toolkit 12.0, driver 580.x |

A V100 SXM2 module in a PC needs that adapter (or an SXM-capable chassis) and forced airflow because the card is passively cooled. `-sm row` fails on this mixed Volta + Ampere pair; configs use `-sm layer`.

## Quickstart

Copy [`.local-paths.example.json`](.local-paths.example.json) to `.local-paths.json` and point every backend and model key at your local `llama-server` binaries and GGUF files. That file is gitignored and is the only place absolute paths should live.

```bash
git clone https://github.com/calebtt/local-ai-v100-3060-stack.git
cd local-ai-v100-3060-stack
cp .local-paths.example.json .local-paths.json
# Edit .local-paths.json so each backend and model key points at your files.

./scripts/check-prereqs.sh
./scripts/build-backend.sh v100mmq          # or use an existing llama-server path
python3 scripts/launch-config.py --list
python3 scripts/launch-config.py --config bolt-fast-128k --dry-run
python3 launcher_gui.py
```

Do not commit `.local-paths.json`. It is gitignored and is the only place that should contain your absolute paths.

## What's in the catalog

Interactive configs keep model thinking **on** and use a 65536 OpenCode output cap unless a model's context is smaller than that role needs. Batch configs are for labelling / high concurrency and may turn thinking off; use the matching interactive id for chat.

| Config id | Port | Context | Default backend |
|---|---|---|---|
| `bolt-fast-128k` | 5010 | 128k | `v100mmq` |
| `bolt-fast-128k-dflash3` | 5010 | 128k, LiLiCorr DFlash n=3 | `v100mmq` |
| `bolt-fast-np4` | 5010 | 16k, 4 slots | `v100mmq` |
| `qwen27b-q6-128k` | 5009 | 128k | `v100mmq-fa256` |
| `qwen27b-q4` | 5006 | 128k | `v100mmq-fa256` |
| `qwen27b-q4-mtp3` | 5006 | 128k, MTP n=3 | `v100mmq-fa256` |
| `qwen27b-q3` | 5004 | 256k | `v100mmq-fa256` |
| `qwen27b-q3-mtp3` | 5004 | 128k, MTP n=3 | `v100mmq-fa256` |
| `qwen27b-q4-np4` | 5016 | 128k, 4 slots | `v100mmq-fa256` |
| `inkling2-mini-q4-dflash3` | 5013 | 32k, DFlash2 n=3 | `inkling2-master` |
| `inkling2-mini-q4-dflash3-64k` | 5023 | 64k, DFlash2 n=3 | `inkling2-master` |
| `inkling2-mini-q4` | 5013 | 28k + mmproj | `inkling2-colocate` |
| `inkling2-mini-q4-long` | 5014 | 128k | `inkling2-colocate` |
| `inkling2-mini-uncensored-long` | 5015 | 128k | `inkling2-colocate` |
| `flash-next-128k` | 5012 | 128k + mmproj | `v100mmq-fa256` |
| `flash-next-256k` | 5005 | 256k + mmproj | `v100mmq-fa256` |
| `nemotron-super-128k-vision` | 5003 | 128k + mmproj, 6 GPU MoE | `v100mmq` |
| `nemotron-super-256k-text` | 5003 | 256k text, 7 GPU MoE | `v100mmq` |
| `qwen38-35b-mtp3` | 5025 | 128k, MTP n=3 | `v100mmq-fa256` |
| `qwen38-35b-np8` | 5025 | 64k, 8 slots batch | `v100mmq-fa256` |
| `qwen36-interactive` | 5021 | 128k, 2 slots | `v100mmq-fa256` |
| `qwen36-np4` / `np6` / `np8` | 5021 | batch | `v100mmq-fa256` |
| `gemma4-interactive` | 5020 | 128k (`-ts 3,16`) | `v100mmq` |
| `gemma4-np4` | 5020 | 32k, 4 slots (`-ts 3,16`) | `v100mmq` |
| `kolibri-interactive` / `kolibri-np4` | 5022 | 32k | `kolibri` |
| `bonsai-ptq1` | 5030 | 128k, MTP n=3 + mmproj (V100) | `prismml` |
| `sensenova-loop-9b` | 5024 | 64k, MTP n=3 + mmproj (V100) | `sensenova` |
| `arete-q3` | 5007 | 256k | `v100mmq-fa256` |

Only one server should run at a time on this two-GPU machine. Several configs share a port (Bolt 128k vs np4, Qwen 27B Q4 vs MTP, Qwen 27B Q3 vs MTP, Qwen 3.6 variants, Gemma, Kolibri, Nemotron Super vision vs text).

The recommended general CUDA build is **`v100mmq`**: `ggml-org/llama.cpp` at `af5c58347`, which includes [PR #32504](https://github.com/ggml-org/llama.cpp/pull/32504) (V100 MoE MMQ). Build it with `-DCMAKE_CUDA_ARCHITECTURES=70-real;86-real`. On this hardware, Bolt prompt speed improved about 35–39% versus an older 70;75;86 build, with generation unchanged. Keep `q8_0` KV; f16 KV can run out of memory on the V100 at 32k with Bolt.

Head-dim-256 models (Qwen 27B, Flash-Next, Qwen 3.6, Qwen 3.8 35B-A3B, Arete) default to **`v100mmq-fa256`** (with unpatched `v100mmq` still selectable in the backend dropdown). That backend is the same pin plus a one-line Volta flash-attention patch ([issue #32810](https://github.com/ggml-org/llama.cpp/issues/32810); `nbatch_V2` 64→128). On this hardware, 32k prompt speed rose 2.15× on Qwen 27B Q4 (327 → 705 tok/s), 2.14× on Qwen 27B Q6 (264 → 564 tok/s), and 2.47× on Qwen 3.6 35B-A3B (753 → 1856 tok/s) with identical perplexity. Gemma 4 keeps `v100mmq` as default because its 5 full-attention layers use head-dim 512 (only its 1024-token SWA layers use head-dim 256).

## Backends without full forks

See [patches/README.md](patches/README.md) and the `backends` object in `catalog.json`.

| Backend | Source | Commit | Local patches |
|---|---|---|---|
| `v100mmq` | ggml-org/llama.cpp | `af5c58347` | none (includes PR #32504) |
| `v100mmq-fa256` | ggml-org/llama.cpp | `af5c58347` + `patches/fa256-volta-nbatchV2-af5c58347.patch` | Volta FA head-dim-256 `nbatch_V2` 64→128 (issue #32810) |
| `kolibri` | ggml-org/llama.cpp | `af5c58347` + `patches/kolibri-pr32891-af5c58347.patch` | Kolibri-1.1 / PR #32891, `GGML_OP_COUNT=102` |
| `inkling2-colocate` | ggml-org/llama.cpp | `e6d624b` + colocate patch | loop-pass device placement |
| `inkling-unsloth` | ggml-org/llama.cpp | `c66103334` + Unsloth loader patch | Unsloth inkling2_loop metadata |
| `inkling2-master` | ggml-org/llama.cpp | `16f090f92` + `patches/inkling2-sm-tensor-16f090f92.patch` | Inkling DFlash / SM-tensor support |
| `prismml` | PrismML-Eng/llama.cpp | tag `prism-b12178-03ec600` | none |
| `sensenova` | OpenSenseNova/llama.cpp | `24ea7bb78` | none |
| `llama-baseline` | ggml-org/llama.cpp | `7d7f028` (b12211) | none |

`scripts/build-backend.sh <id>` clones the pin into `builds/<id>/` (gitignored), applies any listed patch, and compiles with the catalog CMake flags. It does not modify any llama.cpp tree outside this repository. Pass `--dry-run` to print the plan.

## OpenCode profile sync

```bash
python3 scripts/sync-opencode.py --dry-run --prune-stale
# Review the plan, then:
python3 scripts/sync-opencode.py --apply --prune-stale
```

The tool upserts `llamacpp-*` providers from catalog entries that set `include_in_opencode`. It preserves your existing `apiKey`, the `model` / `small_model` defaults, non-llama.cpp providers, and plugins (for example SearxNG). `--prune-stale` removes leftover llama.cpp providers that are not in the catalog (for example an old port-5008 Bolt entry). A timestamped backup is written under `backups_dir` from `.local-paths.json` (default `~/backups`) before any write.

The file [opencode/opencode.jsonc.example](opencode/opencode.jsonc.example) is a scrubbed public example that uses the dummy key `local-not-needed`. Never commit a live OpenCode config.

## Graphical launcher

```bash
/usr/bin/python3 launcher_gui.py
```

The GUI is a native GTK 3 app. On Ubuntu/Debian Desktop, run it with the system interpreter (`/usr/bin/python3`). That Python already has `python3-gi` and `gir1.2-gtk-3.0` (preinstalled on Ubuntu Desktop) and uses the desktop's crisp antialiased system font. A conda or miniforge interpreter usually lacks those bindings and falls back to harder-to-read X11 bitmap fonts.

Labels, buttons, and the Launch Notes panel use the default proportional UI font. The Command Preview and GPU / Server Status views use the standard system monospace font (`font-family: monospace` only; font size is not overridden).

You can:

- filter configurations by Interactive / Batch
- pick any compatible llama.cpp backend and see whether its binary exists
- read Launch Notes for the selected config
- preview the exact command, port, and context
- inspect common launch parameters (modalities, context, thinking, thinking budget, port, slots, GPU split, KV cache, MoE offload, and a read-only Est. VRAM figure in GB); unlock them to override `llama-server` flags for this launch only, then Reset to catalog defaults. Modalities, Output cap, MoE offload, and Est. VRAM stay read-only.
- watch a live `nvidia-smi` readout and any running `llama-server` PID/port
- see which occupant is active (a llama-server, ComfyUI, both, or none)
- swap between llama-server and ComfyUI in one click: Launch Selected stops ComfyUI if it is running, waits for VRAM to free, then starts the model; Load ComfyUI unloads llama-server the same way. Confirmations are off unless you check Ask before swapping
- launch or stop a server, optionally setting the OpenCode default (`model` / `small_model`) to the selected interactive config
- dry-run OpenCode profile sync in a scrollable dialog and apply it after confirmation
- build a missing backend into `builds/`

A desktop entry template is in [desktop/local-ai-launcher.desktop.example](desktop/local-ai-launcher.desktop.example). Point `Exec` at `/usr/bin/python3` (or another Python that has GTK 3 bindings).

## Related single-model repos

Focused, standalone write-ups (launch script + OpenCode snippet) also exist:

- [nemotron-bolt-v100-3060-opencode](https://github.com/calebtt/nemotron-bolt-v100-3060-opencode) — Bolt 24GB all-GPU
- `nemotron-super-120b-llamacpp-longctx` — Nemotron Super 120B long context
- `qwen3.8-flash-next-llamacpp-256k` — Flash-Next 128k / 256k

This monorepo is the place that keeps backends, the full catalog, and the GUI in sync.

## License

MIT. The models you point `.local-paths.json` at have their own licenses (NVIDIA OpenMDW, Qwen, Gemma, and others). This repository only covers scripts, patch sets, and documentation.
