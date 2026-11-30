# Backend patch sets

These are small, reviewable diffs — not full forks of llama.cpp.

Each catalog backend either is a pinned upstream (or third-party) commit with no local
changes, or it is a pinned commit plus one of the files in this directory.

| Patch | Apply onto | What it does |
|---|---|---|
| `fa256-volta-nbatchV2-af5c58347.patch` | `ggml-org/llama.cpp` at `af5c58347` | One-line Volta flash-attention fix for head-dim-256 models ([issue #32810](https://github.com/ggml-org/llama.cpp/issues/32810)): set `nbatch_V2` from 64 to 128 in the `CONFIG_CASE(256,256,...)` row of `fattn-mma-f16.cuh`. Used by the `v100mmq-fa256` backend. The pin already includes the V100 MoE MMQ fix (PR #32504). |
| `kolibri-pr32891-af5c58347.patch` | `ggml-org/llama.cpp` at `af5c58347` | Kolibri-1.1 support from [PR #32891](https://github.com/ggml-org/llama.cpp/pull/32891), merge resolution onto this pin, and `GGML_OP_COUNT=102`. The pin already includes the V100 MoE MMQ fix (PR #32504). |
| `inkling2-unsloth-loader-c66103334.patch` | `ggml-org/llama.cpp` at `c66103334` | Load Unsloth Inkling-2-Mini GGUFs that set `general.architecture=inkling2` but include loop metadata and only 24 physical layers. |
| `inkling2-multigpu-colocate-e6d624b.patch` | `ggml-org/llama.cpp` at `e6d624b` | On layer-split multi-GPU, keep each Inkling-2 loop pass's independent state on the device that owns the shared loop weights. |
| `inkling2-sm-tensor-16f090f92.patch` | `ggml-org/llama.cpp` at `16f090f92` | Optional unmerged tensor-split enablement ([PR #32748](https://github.com/ggml-org/llama.cpp/pull/32748)) on top of the `inkling2-master` pin (which already includes Inkling CUDA fusions PR #33060 and DFlash2 PR #33073). Layer split remains faster on 3060 + V100. |

Apply them with `scripts/build-backend.sh <backend-id>`, or by hand:

```bash
git clone https://github.com/ggml-org/llama.cpp src
git -C src checkout --detach <commit-from-catalog>
git -C src apply /path/to/this-repo/<patch>
```

Do not apply a patch onto a different commit than the one listed above, and do not
apply the Kolibri patch onto a tree that already contains PR #32891.
