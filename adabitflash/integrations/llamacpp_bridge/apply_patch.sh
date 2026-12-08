#!/usr/bin/env bash
# Usage: apply_patch.sh /path/to/llama.cpp
# Copies the AdaBitFlash bridge into ggml-cuda and hooks ggml_cuda_flash_attn_ext().
set -euo pipefail
LLAMA="${1:?path to llama.cpp checkout}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CUDA_DIR="$LLAMA/ggml/src/ggml-cuda"
cp "$HERE/abf-bridge.cu" "$HERE/abf-bridge.cuh" "$CUDA_DIR/"
cp "$ROOT/csrc/adabitflash.h" "$CUDA_DIR/adabitflash.h"
FATTN="$CUDA_DIR/fattn.cu"
if ! grep -q "ggml_cuda_abf_try_flash_attn_ext" "$FATTN"; then
  sed -i 's|#include "fattn-common.cuh"|#include "fattn-common.cuh"\n#include "abf-bridge.cuh"|' "$FATTN"
  sed -i 's|^void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context \& ctx, ggml_tensor \* dst) {|&\n    if (ggml_cuda_abf_try_flash_attn_ext(ctx, dst)) {\n        return;\n    }|' "$FATTN"
fi
grep -n "abf" "$FATTN"
echo "patched $LLAMA (build with -DGGML_CUDA=ON; run with ABF_LLAMA=1 ABF_LIB=$ROOT/adabitflash/lib/libadabitflash.so)"
