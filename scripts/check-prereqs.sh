#!/usr/bin/env bash
# Non-destructive checks for tools, catalog, backends, and model files.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
STATUS=0
WARN=0
fail() { echo "FAIL: $*"; STATUS=1; }
note() { echo "OK:   $*"; }
maybe() { echo "WARN: $*"; WARN=$((WARN+1)); }

command -v python3 >/dev/null && note "python3 $(python3 --version 2>&1)" || fail "python3 missing"
command -v git >/dev/null && note "git $(git --version)" || fail "git missing"
command -v cmake >/dev/null && note "cmake $(cmake --version | head -1)" || maybe "cmake not on PATH (needed only to build a backend)"
command -v ninja >/dev/null && note "ninja $(ninja --version 2>/dev/null)" || maybe "ninja not on PATH (catalog backends default to the Ninja generator)"
command -v nvcc >/dev/null && note "nvcc present" || maybe "nvcc not on PATH (needed only to build a backend)"
if command -v nvidia-smi >/dev/null; then
  note "nvidia-smi available"
  CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-gpu=index,name,memory.total --format=csv
else
  maybe "nvidia-smi not on PATH"
fi

python3 - "$ROOT" << 'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "scripts"))
import stacklib
status = 0
try:
    catalog = stacklib.load_catalog(root)
    print(f"OK:   catalog.json ({len(catalog['backends'])} backends, {len(catalog['configs'])} configs)")
except Exception as exc:
    print("FAIL: catalog/stacklib:", exc)
    raise SystemExit(1)
def _gtk_ok():
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk  # noqa: F401
    return True

gtk_ok = False
try:
    gtk_ok = _gtk_ok()
except Exception:
    gtk_ok = False
if gtk_ok:
    print(f"OK:   GTK 3 available in {sys.executable} (graphical launcher)")
else:
    # A conda/miniforge python3 often lacks typelibs; Ubuntu Desktop has them on /usr/bin/python3.
    import subprocess
    probe = subprocess.run(
        ["/usr/bin/python3", "-c", "import gi; gi.require_version('Gtk','3.0'); from gi.repository import Gtk"],
        capture_output=True,
    )
    if probe.returncode == 0:
        print("WARN: GTK 3 is not available in this python3; use /usr/bin/python3 for the GUI (python3-gi / gir1.2-gtk-3.0)")
    else:
        print("WARN: GTK 3 not available; install python3-gi and gir1.2-gtk-3.0 and run the GUI with /usr/bin/python3")
try:
    paths = stacklib.load_local_paths(root)
except FileNotFoundError as exc:
    print("WARN:", exc)
    raise SystemExit(0)
missing = 0
for group in ("backends", "models"):
    for key, path in (paths.get(group) or {}).items():
        st = stacklib.path_status(path)
        if not st["exists"]:
            print(f"MISS: {group}.{key}: {path}")
            missing += 1
        else:
            print(f"OK:   {group}.{key}")
if missing:
    print(f"WARN: {missing} local path(s) do not exist yet")
    raise SystemExit(0)
print("OK:   all backend binaries and model files in .local-paths.json exist")
raise SystemExit(0)
PY
PYSTATUS=$?
if [[ "$PYSTATUS" -eq 1 ]]; then STATUS=1; fi
echo
if [[ "$STATUS" -ne 0 ]]; then
  echo "Some required checks failed."
  exit 1
fi
echo "Prereq check finished with ${WARN} warning(s)."
exit 0
