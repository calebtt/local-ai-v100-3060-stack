#!/usr/bin/env bash
# Clone a pinned llama.cpp (or fork) commit, apply any catalog patch set, and build it.
# Usage: scripts/build-backend.sh [--dry-run] <backend-id>
# Builds land in $STACK_ROOT/builds/<backend-id>/ and never touch existing ~/llama.cpp* trees.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
ID="${1:-}"
if [[ -z "$ID" ]]; then
  echo "Usage: $0 [--dry-run] <backend-id>" >&2
  echo "Backends are defined in catalog.json." >&2
  exit 2
fi

if ! command -v python3 >/dev/null; then
  echo "python3 is required to read catalog.json" >&2
  exit 1
fi

eval "$(python3 - "$ROOT" "$ID" << 'PY'
import json, shlex, sys
root, backend_id = sys.argv[1], sys.argv[2]
catalog = json.loads(open(f"{root}/catalog.json", encoding="utf-8").read())
backends = catalog.get("backends") or {}
if backend_id not in backends:
    print(f"echo Unknown backend: {backend_id} >&2; exit 2")
    raise SystemExit(0)
b = backends[backend_id]
def export(name, value):
    print(f"{name}={shlex.quote(value)}")
export("BE_REPO", b["repo"])
export("BE_COMMIT", b["commit"])
export("BE_GENERATOR", b.get("generator") or "Ninja")
export("BE_BIN", b.get("default_bin") or "build/bin/llama-server")
patches = b.get("patches") or []
print(f"BE_PATCHES={shlex.quote(chr(10).join(patches))}")
flags = b.get("cmake_flags") or []
print(f"BE_CMAKE_FLAGS={shlex.quote(' '.join(flags))}")
# also emit flags as a bash array via a record
print("BE_CMAKE_ARR=(")
for flag in flags:
    print(f"  {shlex.quote(flag)}")
print(")")
PY
)"

SRC="$ROOT/builds/$ID/src"
BUILD="$ROOT/builds/$ID/build"

echo "Backend:  $ID"
echo "Repo:     $BE_REPO"
echo "Commit:   $BE_COMMIT"
echo "Patches:  ${BE_PATCHES:-"(none)"}"
echo "Generator:$BE_GENERATOR"
echo "Source:   $SRC"
echo "Build:    $BUILD"
echo "CMake:    ${BE_CMAKE_ARR[*]}"

run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY-RUN:'
    printf ' %q' "$@"
    echo
  else
    "$@"
  fi
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY-RUN: would clone/fetch $BE_REPO into $SRC, check out $BE_COMMIT, apply patches, and compile."
fi

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$ROOT/builds/$ID"
fi

if [[ ! -d "$SRC/.git" ]]; then
  run git clone --filter=blob:none "$BE_REPO" "$SRC"
else
  echo "Reusing existing clone at $SRC"
  run git -C "$SRC" remote set-url origin "$BE_REPO"
  run git -C "$SRC" fetch --filter=blob:none origin "$BE_COMMIT"
fi

# Detached checkout of the exact pin. Never moves the user's ~/llama.cpp* trees.
run git -C "$SRC" checkout --detach "$BE_COMMIT"
run git -C "$SRC" reset --hard "$BE_COMMIT"
# Drop leftover patch files if this source dir was used before.
if [[ "$DRY_RUN" != "1" ]]; then
  git -C "$SRC" clean -fd >/dev/null
fi

if [[ -n "${BE_PATCHES}" ]]; then
  while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    patch="$ROOT/$rel"
    if [[ ! -f "$patch" ]]; then
      echo "Missing patch file: $patch" >&2
      exit 1
    fi
    echo "Applying $rel"
    run git -C "$SRC" apply --check "$patch"
    run git -C "$SRC" apply "$patch"
  done <<< "$BE_PATCHES"
fi

CMAKE=(cmake -S "$SRC" -B "$BUILD" -G "$BE_GENERATOR")
CMAKE+=("${BE_CMAKE_ARR[@]}")
run "${CMAKE[@]}"
if [[ "$BE_GENERATOR" == "Ninja" ]]; then
  run cmake --build "$BUILD" --parallel
else
  run cmake --build "$BUILD" --parallel "$(nproc)"
fi

echo "Done. Expected binary: $ROOT/builds/$ID/$BE_BIN"
if [[ "$DRY_RUN" != "1" && -x "$ROOT/builds/$ID/$BE_BIN" ]]; then
  echo "Built: $ROOT/builds/$ID/$BE_BIN"
fi
