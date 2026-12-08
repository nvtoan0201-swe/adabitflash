// Shared device code for all AdaBitFlash kernels.
//
// Conventions
//  * A warp owns one D-dim vector; lane l holds dims e*32 + l (e < D/32), so
//    __ballot_sync over element e directly yields packed word e of a bit-plane.
//  * All encode arithmetic uses explicit _rn intrinsics so nvcc never contracts
//    into FMA: adabitflash/reference.py mirrors these ops bit-exactly.
//  * Bit-planes are bipolar: bit 1 -> +1, bit 0 -> -1. A B-bit level u in
//    [0, 2^B-1] reconstructs as delta * (2u - (2^B-1)).
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "../abf_params.h"

#define ABF_FULL 0xffffffffu
#define ABF_LOG2E 1.4426950408889634f
#define ABF_NEG (-1.0e30f)

namespace abf {

template <int D> struct InvSqrtD;
template <> struct InvSqrtD<64>  { static constexpr float v = 0.125f; };
template <> struct InvSqrtD<128> { static constexpr float v = 0x1.6a09e6p-4f; };

template <int B> struct BitsCfg;
// clip_sigma and the optimal Gaussian shrinkage of the 1-bit prefix (stage-1 screener).
template <> struct BitsCfg<4> { static constexpr float clip = 2.95f; static constexpr float gamma1 = 0.5071f; static constexpr int wq_hi = 1; };
template <> struct BitsCfg<6> { static constexpr float clip = 3.60f; static constexpr float gamma1 = 0.43634f; static constexpr int wq_hi = 4; };

__device__ __forceinline__ float load_act(const void* p, long long idx, int is_bf16) {
  const uint16_t u = reinterpret_cast<const uint16_t*>(p)[idx];
  if (is_bf16) return __uint_as_float(static_cast<uint32_t>(u) << 16);
  return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor_sync(ABF_FULL, v, m));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(ABF_FULL, v, m);
  return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(ABF_FULL, v, m);
  return v;
}

__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Order-preserving f32 <-> u32 map so atomicMax on u32 == max on f32. 0 < any real.
__device__ __forceinline__ uint32_t f2ord(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float ord2f(uint32_t u) {
  return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

// Unnormalized in-register Walsh-Hadamard transform over a warp-owned vector.
// Stage order (strides 1,2,...,D/2 in dim-index space) matches reference.fwht.
template <int D>
__device__ __forceinline__ void fwht_warp(float (&x)[D / 32], int lane) {
  constexpr int E = D / 32;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const bool upper = (lane & s) != 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float o = __shfl_xor_sync(ABF_FULL, x[e], s);
      x[e] = upper ? __fsub_rn(o, x[e]) : __fadd_rn(x[e], o);
    }
  }
#pragma unroll
  for (int s = 1; s < E; s <<= 1) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      if ((e & s) == 0) {
        const float a = x[e], b = x[e + s];
        x[e] = __fadd_rn(a, b);
        x[e + s] = __fsub_rn(a, b);
      }
    }
  }
}

// x (already sign-flipped, centered) -> normalized rotation r = H x / sqrt(D).
template <int D>
__device__ __forceinline__ void rotate_warp(float (&x)[D / 32], int lane) {
  fwht_warp<D>(x, lane);
#pragma unroll
  for (int e = 0; e < D / 32; ++e) x[e] = __fmul_rn(x[e], InvSqrtD<D>::v);
}

// Sum of squares with a fixed reduction tree (sequential per lane, xor-butterfly).
template <int D>
__device__ __forceinline__ float sumsq_warp(const float (&r)[D / 32]) {
  float acc = 0.f;
#pragma unroll
  for (int e = 0; e < D / 32; ++e) acc = __fadd_rn(acc, __fmul_rn(r[e], r[e]));
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(ABF_FULL, acc, m));
  return acc;
}

// Bipolar binary-weighted (BBW) B-bit encode of a rotated warp vector.
// Outputs per-lane levels u, the fp16 delta (bits + float value) and packed planes
// (identical in all lanes; words >= D/32 are zero padding).
template <int B, int D>
__device__ __forceinline__ void bbw_encode_warp(const float (&r)[D / 32], int (&u)[D / 32],
                                                uint32_t (&planes)[B][4], uint16_t& d16, float& df) {
  constexpr int E = D / 32;
  constexpr int MAXL = (1 << B) - 1;
  const float ss = sumsq_warp<D>(r);
  const float mean = __fmul_rn(ss, 1.0f / D);
  const float rms = __fadd_rn(__fsqrt_rn(mean), 1e-8f);
  const float delta = __fdiv_rn(__fmul_rn(BitsCfg<B>::clip, rms), (float)MAXL);
  uint16_t h = __half_as_ushort(__float2half_rn(delta));
  if ((h & 0x7fffu) > 0x7bffu) h = 0x7bffu;           // inf/nan -> max finite
  if ((h & 0x7fffu) < 0x0400u) h = 0x0400u;           // zero/subnormal -> min normal
  d16 = h;
  df = h2f(h);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    float t = __fdiv_rn(r[e], df);
    t = __fadd_rn(t, (float)MAXL);
    t = __fmul_rn(t, 0.5f);
    int q = __float2int_rn(t);
    q = q < 0 ? 0 : (q > MAXL ? MAXL : q);
    u[e] = q;
  }
#pragma unroll
  for (int p = 0; p < B; ++p) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      planes[p][w] = (w < E) ? __ballot_sync(ABF_FULL, (u[w] >> (B - 1 - p)) & 1) : 0u;
    }
  }
}

// planes[p][w] with run-time (p, w) without spilling the array to local memory.
template <int B>
__device__ __forceinline__ uint32_t pick_plane(const uint32_t (&planes)[B][4], int p, int w) {
  uint32_t v = 0u;
#pragma unroll
  for (int i = 0; i < B; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (i == p && j == w) v = planes[i][j];
  return v;
}

// Norm of the reconstructed vector: sqrt(sum (2u-MAXL)^2) * delta (exact integer sum).
template <int B, int D>
__device__ __forceinline__ float recon_norm_warp(const int (&u)[D / 32], float df) {
  constexpr int MAXL = (1 << B) - 1;
  int s = 0;
#pragma unroll
  for (int e = 0; e < D / 32; ++e) { const int v = 2 * u[e] - MAXL; s += v * v; }
  s = warp_sum_i(s);
  return __fmul_rn(__fsqrt_rn((float)s), df);
}

// ---------------------------------------------------------------------------
// Tensor-core 1-bit MMA (m16n8k128), fragments per PTX ISA:
//   A: a0 = row gid, k-word t ; a1 = row gid+8, k-word t
//   B: b0 = col gid, k-word t
//   C: c0,c1 = row gid, cols 2t,2t+1 ; c2,c3 = row gid+8, cols 2t,2t+1
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_xor(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  d[0] = d[1] = d[2] = d[3] = 0;
  asm("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ void mma_and(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  d[0] = d[1] = d[2] = d[3] = 0;
  asm("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b));
}

// Fp16 MMA m16n8k16 (f32 accumulate), used by the prefill kernel.
__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// M-folded row weights: rows are (plane, head) = plane*4 + head. For a thread in
// row-group gid, d0 is plane (gid<4 ? 0 : 1) and d2 is plane (gid<4 ? 2 : 3).
// Combining with relative weights 8,4,2,1 then one xor-16 shuffle sums all 4 planes.
__device__ __forceinline__ int fold_even(const int (&d)[4], bool is_lo) {
  return is_lo ? (d[0] * 8 + d[2] * 2) : (d[0] * 4 + d[2]);
}
__device__ __forceinline__ int fold_odd(const int (&d)[4], bool is_lo) {
  return is_lo ? (d[1] * 8 + d[3] * 2) : (d[1] * 4 + d[3]);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Barrier across the CTAs that share one KV head (counters are reset in-kernel by the
// decode kernel's last stage, so launches are self-contained and graph-replay safe).
// Requires co-residency, which the host guarantees with cuLaunchCooperativeKernel.
__device__ __forceinline__ void head_barrier(uint32_t* ctr, uint32_t target, bool wait = true) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(ctr, 1u);
    if (wait) {
      while ((int)(ld_acquire(ctr) - target) < 0) __nanosleep(20);
    }
    __threadfence();
  }
  __syncthreads();
}

}  // namespace abf
