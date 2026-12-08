// Phase 3 (optional in the plan): weight-only bit-plane GEMV for Linear layers.
//
// A weight row is split into 128-wide input blocks; each block is sign-flipped, Hadamard-rotated
// (same FWHT as the KV encoders) and BBW-encoded with B bit-planes + one fp16 delta:
//   planes [out][nblk][B][4] u32, delta [out][nblk] fp16     (B + 1/8 bits per weight)
// Because the block rotation R is orthonormal, W x = sum_b (R W_b)^T (R x_b), so the GEMV runs on
// the rotated input x_rot (computed once per call) against the rotated, quantized rows.
// Weight buffers may live in VRAM or in zero-copy pinned DDR5 (models larger than VRAM).
//
//   abf_wq_encode_b{B}  : W fp16/bf16 [out][in] -> planes + deltas (warp per (row, block))
//   abf_x_rotate        : x [M][in] -> x_rot f32 [M][in]
//   abf_gemv_b{B}       : y[m][o] = sum_b delta[o,b] * sum_i (2u-MAXL)[o,b,i] * x_rot[m,b,i]
#include "abf_common.cuh"

using namespace abf;

struct AbfWqEncodeParams {
  const void* w;            // [out][in] fp16/bf16
  uint32_t* planes;         // [out][nblk][B][4]
  uint16_t* delta;          // [out][nblk]
  const float* signs;       // [128]
  int out, in, in_bf16, _pad;
};

struct AbfXRotateParams {
  const void* x;            // [M][in] fp16/bf16 (row stride = ldx elements)
  float* xr;                // [M][in] f32
  const float* signs;
  long long ldx;
  int M, in, in_bf16, _pad;
};

struct AbfGemvParams {
  const uint32_t* planes;
  const uint16_t* delta;
  const float* xr;          // [M][in] f32 rotated input
  void* y;                  // [M][out] (row stride ldy elements)
  const void* bias;         // nullable [out] (same dtype as y unless y is f32 -> bias f32)
  long long ldy;
  int M, out, in, y_dtype;  // y_dtype: 0=f32 1=f16 2=bf16
};

template <int B>
__device__ __forceinline__ void wq_encode_body(const AbfWqEncodeParams& p) {
  const int nblk = p.in / 128;
  const long long item = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (item >= (long long)p.out * nblk) return;
  const int lane = threadIdx.x & 31;
  const int o = (int)(item / nblk), b = (int)(item % nblk);
  float x[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int d = e * 32 + lane;
    x[e] = __fmul_rn(load_act(p.w, (long long)o * p.in + b * 128 + d, p.in_bf16), p.signs[d]);
  }
  rotate_warp<128>(x, lane);
  int u[4];
  uint32_t planes[B][4];
  uint16_t d16;
  float df;
  bbw_encode_warp<B, 128>(x, u, planes, d16, df);
  if (lane < B * 4) p.planes[item * B * 4 + lane] = pick_plane<B>(planes, lane >> 2, lane & 3);
  if (lane == 0) p.delta[item] = d16;
}

extern "C" __global__ void __launch_bounds__(256) abf_wq_encode_b4(const AbfWqEncodeParams p) { wq_encode_body<4>(p); }
extern "C" __global__ void __launch_bounds__(256) abf_wq_encode_b6(const AbfWqEncodeParams p) { wq_encode_body<6>(p); }

// warp per (row, 128-block): x_rot = H (x * s) / sqrt(128)
extern "C" __global__ void __launch_bounds__(256) abf_x_rotate(const AbfXRotateParams p) {
  const int nblk = p.in / 128;
  const long long item = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (item >= (long long)p.M * nblk) return;
  const int lane = threadIdx.x & 31;
  const int m = (int)(item / nblk), b = (int)(item % nblk);
  float x[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int d = e * 32 + lane;
    x[e] = __fmul_rn(load_act(p.x, (long long)m * p.ldx + b * 128 + d, p.in_bf16), p.signs[d]);
  }
  rotate_warp<128>(x, lane);
#pragma unroll
  for (int e = 0; e < 4; ++e) p.xr[(long long)m * p.in + b * 128 + e * 32 + lane] = x[e];
}

// Grid (ceil(out/8), M), 256 threads: warp per output row. Lane l owns input dims e*32+l of
// each block, i.e. bit l of word e of every plane. The row's packed planes are staged into SMEM
// with coalesced loads (32 blocks per round) and read back as broadcasts.
template <int B>
__device__ __forceinline__ void gemv_body(const AbfGemvParams& p) {
  constexpr int MAXL = (1 << B) - 1;
  constexpr int CH = 32;                       // blocks staged per round
  __shared__ uint4 s_w[8][CH * B];             // per-warp staging (3 KB per warp at B=6)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + warp;
  const int m = blockIdx.y;
  if (o >= p.out) return;
  const int nblk = p.in / 128;
  const uint4* pl = reinterpret_cast<const uint4*>(p.planes) + (size_t)o * nblk * B;
  const uint16_t* dl = p.delta + (size_t)o * nblk;
  const float* xr = p.xr + (size_t)m * p.in;
  float acc = 0.f;
  for (int b0 = 0; b0 < nblk; b0 += CH) {
    const int nb = min(CH, nblk - b0);
    // coalesced 16-byte loads of this warp's row chunk (VRAM or zero-copy DDR5), then broadcast from SMEM
    for (int i = lane; i < nb * B; i += 32) s_w[warp][i] = __ldcs(pl + (size_t)b0 * B + i);
    __syncwarp();
    for (int bb = 0; bb < nb; ++bb) {
      const int b = b0 + bb;
      float xv[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) xv[e] = xr[b * 128 + e * 32 + lane];
      int lv[4] = {-MAXL, -MAXL, -MAXL, -MAXL};    // level 2u - MAXL of each owned weight
#pragma unroll
      for (int q = 0; q < B; ++q) {
        const uint4 w = s_w[warp][bb * B + q];
        const int wt = 1 << (B - q);               // 2 * 2^(B-1-q)
        lv[0] += ((w.x >> lane) & 1) * wt;
        lv[1] += ((w.y >> lane) & 1) * wt;
        lv[2] += ((w.z >> lane) & 1) * wt;
        lv[3] += ((w.w >> lane) & 1) * wt;
      }
      const float part = (float)lv[0] * xv[0] + (float)lv[1] * xv[1] + (float)lv[2] * xv[2] + (float)lv[3] * xv[3];
      acc = fmaf(h2f(dl[b]), part, acc);
    }
    __syncwarp();
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    const size_t yi = (size_t)m * p.ldy + o;
    if (p.y_dtype == 0) {
      if (p.bias) acc += reinterpret_cast<const float*>(p.bias)[o];
      reinterpret_cast<float*>(p.y)[yi] = acc;
    } else if (p.y_dtype == 1) {
      if (p.bias) acc += __half2float(reinterpret_cast<const __half*>(p.bias)[o]);
      reinterpret_cast<__half*>(p.y)[yi] = __float2half_rn(acc);
    } else {
      if (p.bias) acc += __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(p.bias)[o] << 16);
      reinterpret_cast<__nv_bfloat16*>(p.y)[yi] = __float2bfloat16_rn(acc);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) abf_gemv_b4(const AbfGemvParams p) { gemv_body<4>(p); }
extern "C" __global__ void __launch_bounds__(256) abf_gemv_b6(const AbfGemvParams p) { gemv_body<6>(p); }

// Dequantize rotated rows back to the model basis (for prefill GEMMs): W_hat [out][in] in act dtype.
template <int B>
__device__ __forceinline__ void dequant_body(const AbfWqEncodeParams& p) {
  constexpr int MAXL = (1 << B) - 1;
  const int nblk = p.in / 128;
  const long long item = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (item >= (long long)p.out * nblk) return;
  const int lane = threadIdx.x & 31;
  const int o = (int)(item / nblk), b = (int)(item % nblk);
  const uint4* pl = reinterpret_cast<const uint4*>(p.planes) + item * B;
  const float df = h2f(p.delta[item]);
  float x[4];
  int lv[4] = {-MAXL, -MAXL, -MAXL, -MAXL};
#pragma unroll
  for (int q = 0; q < B; ++q) {
    const uint4 w = pl[q];
    const int wt = 1 << (B - q);
    lv[0] += ((w.x >> lane) & 1) * wt;
    lv[1] += ((w.y >> lane) & 1) * wt;
    lv[2] += ((w.z >> lane) & 1) * wt;
    lv[3] += ((w.w >> lane) & 1) * wt;
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) x[e] = df * (float)lv[e];
  fwht_warp<128>(x, lane);  // H is symmetric and H*H = 128 I: inverse rotation = H / sqrt(128), then signs
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int d = e * 32 + lane;
    const float v = x[e] * InvSqrtD<128>::v * p.signs[d];
    uint16_t* w = reinterpret_cast<uint16_t*>(const_cast<void*>(p.w));
    w[(long long)o * p.in + b * 128 + d] =
        p.in_bf16 ? __bfloat16_as_ushort(__float2bfloat16_rn(v)) : __half_as_ushort(__float2half_rn(v));
  }
}
extern "C" __global__ void __launch_bounds__(256) abf_wq_dequant_b4(const AbfWqEncodeParams p) { dequant_body<4>(p); }
extern "C" __global__ void __launch_bounds__(256) abf_wq_dequant_b6(const AbfWqEncodeParams p) { dequant_body<6>(p); }
