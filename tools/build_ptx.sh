#!/usr/bin/env bash
# Regenerates adabitflash/ptx/*.ptx from csrc/kernels/*.cu (build-time only;
# the runtime needs nothing but libcuda.so). PTX targets compute_80 so the
# driver can JIT it for any GPU with compute capability >= 8.0.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NVCC="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$NVCC" ]] || { echo "nvcc not found: put it on PATH or set NVCC=/path/to/nvcc" >&2; exit 1; }
OUT="$ROOT/adabitflash/ptx"
SRC="$ROOT/csrc/kernels"
FLAGS=(-ptx -arch=compute_80 -O3 -std=c++17 -lineinfo -Xptxas=-v)
mkdir -p "$OUT"
"$NVCC" "${FLAGS[@]}" "$SRC/encode_q_kv.cu" -o "$OUT/encode_q_kv.ptx"
"$NVCC" "${FLAGS[@]}" -DABF_BITS=4 "$SRC/decode.cu" -o "$OUT/decode_v4_4bit.ptx"
"$NVCC" "${FLAGS[@]}" -DABF_BITS=6 "$SRC/decode.cu" -o "$OUT/decode_v45_6bit.ptx"
"$NVCC" "${FLAGS[@]}" "$SRC/prefill.cu" -o "$OUT/prefill_b1.ptx"
"$NVCC" "${FLAGS[@]}" "$SRC/gemv_bitplane.cu" -o "$OUT/gemv_bitplane.ptx"
# Make the -lineinfo file table machine-independent (repo-relative sources, "cuda/" for toolkit headers)
CUDA_INC="$(cd "$(dirname "$NVCC")/.." && pwd)"
for f in "$OUT"/*.ptx; do
  sed -i -E '/^\s*\.file\s/{s#"'"$ROOT"'/#"#; s#"'"$(dirname "$NVCC")"'/\.\.//?#"cuda/#; s#"'"$CUDA_INC"'/#"cuda/#}' "$f"
done
# Register/SMEM report for sm_89 (informational)
if [[ "${ABF_REPORT:-0}" == 1 ]]; then
  PTXAS="$(dirname "$NVCC")/ptxas"
  for f in "$OUT"/*.ptx; do "$PTXAS" -arch=sm_89 -v "$f" -o /dev/null 2>&1 | grep -E "Compiling|registers|spill" ; done
fi
echo "PTX written to $OUT"
