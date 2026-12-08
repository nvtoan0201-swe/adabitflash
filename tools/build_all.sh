#!/usr/bin/env bash
# Regenerate PTX (needs nvcc) and rebuild libadabitflash.so (needs only cmake + g++ + libcuda).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${ABF_SKIP_PTX:-0}" != 1 ]]; then "$ROOT/tools/build_ptx.sh" >/dev/null; fi
cmake -S "$ROOT/csrc" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$ROOT/adabitflash/lib" >/dev/null
cmake --build "$ROOT/build" -j 8 2>&1 | grep -E "error|warning:" || true
echo "built $ROOT/adabitflash/lib/libadabitflash.so"
