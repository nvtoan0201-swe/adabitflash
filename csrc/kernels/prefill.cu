// Phase 3: chunked bit-plane prefill attention.
//
// A chunk of C query tokens (already appended to the cache) attends causally to
// every cached token: sealed bit-plane pages (dequantized on the fly into SMEM)
// followed by the rolling tail (pre-rotated FP16). All math runs in the rotated
// (FWHT) domain, which is orthonormal, so attention is preserved; the host then
// unrotates the output with abf_unrotate_d{D}.
//
// Grid (ceil(C / (64/G)), H_kv), 128 threads; the 64 rows of a block are (query token, query head)
// pairs of one GQA group, so each dequantized tile is reused by all G heads. Keys are
// processed in 64-token tiles with FlashAttention-2 style online softmax on
// mma.m16n8k16 (f16 -> f32). Tiles strictly after the block's last query are
// skipped (causal block sparsity), so cost is ~half of dense.
#include "abf_common.cuh"

using namespace abf;

namespace {

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int B, int D>
__device__ __forceinline__ void prefill_body(const AbfPrefillParams& p) {
  constexpr int MAXL = (1 << B) - 1;
  constexpr bool PK = (D == 64);        // two tokens per K column (see decode.cu)
  constexpr int NCOL = PK ? 64 : 128;
  constexpr int KBYTES = B * NCOL * 16, VBYTES = B * D * 16;
  constexpr int KP = D + 8;     // Ks row pitch (halves)
  constexpr int VP = 64 + 8;    // Vt row pitch (halves)
  constexpr int NK = D / 16;    // k-steps over head dim
  constexpr int ND = D / 8;     // output n-tiles
  __shared__ __align__(16) __half Ks[64 * KP];
  __shared__ __align__(16) __half Vt[D * VP];

  // One block = one KV head x MT query tokens x all G query heads of the group (row = token*G + g),
  // so every dequantized K/V tile is shared by the whole GQA group.
  const int hk = blockIdx.y, G = p.G, MT = 64 / G;
  const int q0 = blockIdx.x * MT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
  const uint32_t num_pages = p.state[0], tail_len = p.state[1];
  const int total = (int)(num_pages * ABF_PAGE + tail_len);
  const int rA = warp * 16 + gid, rB = rA + 8;                 // the two rows this thread owns
  const int tA = q0 + rA / G, tB = q0 + rB / G;                 // query token of each row
  const bool vA = rA < MT * G && tA < p.C, vB = rB < MT * G && tB < p.C;
  const int jA = hk * G + rA % G, jB = hk * G + rB % G;         // query head of each row
  const int qa0 = p.pos0 + tA, qa1 = p.pos0 + tB;
  const int last_q = p.pos0 + min(p.C, q0 + MT) - 1;
  const float sc2 = p.scale * ABF_LOG2E;

  // Q fragments
  uint32_t qa[NK][4];
  {
    const uint16_t* qA = p.qrot + ((size_t)jA * p.C + tA) * D;
    const uint16_t* qB = p.qrot + ((size_t)jB * p.C + tB) * D;
#pragma unroll
    for (int kk = 0; kk < NK; ++kk) {
      const int c0 = kk * 16 + 2 * t;
      qa[kk][0] = vA ? *reinterpret_cast<const uint32_t*>(qA + c0) : 0u;
      qa[kk][1] = vB ? *reinterpret_cast<const uint32_t*>(qB + c0) : 0u;
      qa[kk][2] = vA ? *reinterpret_cast<const uint32_t*>(qA + c0 + 8) : 0u;
      qa[kk][3] = vB ? *reinterpret_cast<const uint32_t*>(qB + c0 + 8) : 0u;
    }
  }
  float o[ND][4];
#pragma unroll
  for (int n = 0; n < ND; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = ABF_NEG, m1 = ABF_NEG, l0 = 0.f, l1 = 0.f;

  const int n_arch_tiles = 2 * (int)num_pages;
  for (int kt = 0; kt * 64 < total && kt * 64 <= last_q; ++kt) {
    __syncthreads();
    const int kstart = kt * 64;
    const bool from_chunk = p.chunk_krot != nullptr && kstart >= p.pos0;
    if (from_chunk) {
      // whole tile inside the current chunk: exact (rotated) K/V
      const uint16_t* ck = p.chunk_krot + ((size_t)hk * p.C + (kstart - p.pos0)) * D;
      const uint16_t* cv = p.chunk_vrot + ((size_t)hk * p.C + (kstart - p.pos0)) * D;
      const int nvalid = total - kstart;
      for (int it = tid; it < 64 * D; it += 128) {
        const int tok = it / D, d = it % D;
        Ks[tok * KP + d] = __ushort_as_half(tok < nvalid ? ck[(size_t)tok * D + d] : (uint16_t)0);
        Vt[d * VP + tok] = __ushort_as_half(tok < nvalid ? cv[(size_t)tok * D + d] : (uint16_t)0);
      }
    } else if (kt < n_arch_tiles) {
      const int pg = kt >> 1, hf = kt & 1;
      const uint32_t* kpl = reinterpret_cast<const uint32_t*>(p.blk_table[2 * pg] + (unsigned long long)hk * KBYTES);
      const uint32_t* vpl = reinterpret_cast<const uint32_t*>(p.blk_table[2 * pg + 1] + (unsigned long long)hk * VBYTES);
      const uint16_t* kd = p.kd16 + ((size_t)hk * p.P_max + pg) * ABF_PAGE + hf * 64;
      const uint16_t* vd = p.vd16 + ((size_t)hk * p.P_max + pg) * ABF_PAGE + hf * 64;
      for (int it = tid; it < 64 * (D / 32); it += 128) {
        const int tok = it / (D / 32), w = it % (D / 32);
        const float kdf = h2f(kd[tok]);
        uint32_t b[B];
#pragma unroll
        for (int pl = 0; pl < B; ++pl) {
          const int tp = hf * 64 + tok;
          b[pl] = PK ? kpl[(pl * NCOL + (tp & 63)) * 4 + (tp >> 6) * 2 + w] : kpl[(pl * NCOL + tp) * 4 + w];
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(&Ks[tok * KP + w * 32]);
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
          int v0 = -MAXL, v1 = -MAXL;
#pragma unroll
          for (int pl = 0; pl < B; ++pl) {
            v0 += ((b[pl] >> i) & 1) << (B - pl);
            v1 += ((b[pl] >> (i + 1)) & 1) << (B - pl);
          }
          dst[i >> 1] = pack_h2(kdf * (float)v0, kdf * (float)v1);
        }
      }
      for (int it = tid; it < D * 2; it += 128) {
        const int dim = it >> 1, wl = it & 1;
        uint32_t b[B];
#pragma unroll
        for (int pl = 0; pl < B; ++pl) b[pl] = vpl[(pl * D + dim) * 4 + hf * 2 + wl];
        uint32_t* dst = reinterpret_cast<uint32_t*>(&Vt[dim * VP + wl * 32]);
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
          int v0 = -MAXL, v1 = -MAXL;
#pragma unroll
          for (int pl = 0; pl < B; ++pl) {
            v0 += ((b[pl] >> i) & 1) << (B - pl);
            v1 += ((b[pl] >> (i + 1)) & 1) << (B - pl);
          }
          dst[i >> 1] = pack_h2(h2f(vd[wl * 32 + i]) * (float)v0, h2f(vd[wl * 32 + i + 1]) * (float)v1);
        }
      }
    } else {
      const int tt = kt - n_arch_tiles;
      const uint16_t* tk = p.tail_krot + ((size_t)hk * p.tail_cap + tt * 64) * D;
      const uint16_t* tv = p.tail_vrot + ((size_t)hk * p.tail_cap + tt * 64) * D;
      const int nvalid = (int)tail_len - tt * 64;
      for (int it = tid; it < 64 * D; it += 128) {
        const int tok = it / D, d = it % D;
        const uint16_t kv = tok < nvalid ? tk[(size_t)tok * D + d] : (uint16_t)0;
        const uint16_t vv = tok < nvalid ? tv[(size_t)tok * D + d] : (uint16_t)0;
        Ks[tok * KP + d] = __ushort_as_half(kv);
        Vt[d * VP + tok] = __ushort_as_half(vv);
      }
    }
    __syncthreads();
    if (!from_chunk && p.chunk_krot != nullptr && kstart + 64 > p.pos0) {
      // tile straddles the chunk start: overwrite keys >= pos0 with their exact values
      __syncthreads();
      const int j0 = p.pos0 - kstart;
      const uint16_t* ck = p.chunk_krot + (size_t)hk * p.C * D;
      const uint16_t* cv = p.chunk_vrot + (size_t)hk * p.C * D;
      for (int it = tid; it < (64 - j0) * D; it += 128) {
        const int tok = j0 + it / D, d = it % D;
        const bool ok = kstart + tok < total;
        Ks[tok * KP + d] = __ushort_as_half(ok ? ck[(size_t)(tok - j0) * D + d] : (uint16_t)0);
        Vt[d * VP + tok] = __ushort_as_half(ok ? cv[(size_t)(tok - j0) * D + d] : (uint16_t)0);
      }
    }
    __syncthreads();

    // S = Q K^T  (16 x 64 per warp)
    float s[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
      const __half* kr = &Ks[(n * 8 + gid) * KP + 2 * t];
#pragma unroll
      for (int kk = 0; kk < NK; ++kk) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + kk * 16);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + kk * 16 + 8);
        mma_f16(s[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
      }
    }
    // mask + online softmax
    float mx0 = ABF_NEG, mx1 = ABF_NEG;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = kt * 64 + n * 8 + 2 * t + e;
        const bool ok = key < total;
        s[n][e] = (ok && key <= qa0) ? s[n][e] * sc2 : -INFINITY;
        s[n][2 + e] = (ok && key <= qa1) ? s[n][2 + e] * sc2 : -INFINITY;
        mx0 = fmaxf(mx0, s[n][e]);
        mx1 = fmaxf(mx1, s[n][2 + e]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(ABF_FULL, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(ABF_FULL, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(ABF_FULL, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(ABF_FULL, mx1, 2));
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float al0 = fast_exp2(m0 - mn0), al1 = fast_exp2(m1 - mn1);
    m0 = mn0; m1 = mn1;
    l0 *= al0; l1 *= al1;
#pragma unroll
    for (int n = 0; n < ND; ++n) { o[n][0] *= al0; o[n][1] *= al0; o[n][2] *= al1; o[n][3] *= al1; }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0] = fast_exp2(s[n][0] - m0); s[n][1] = fast_exp2(s[n][1] - m0);
      s[n][2] = fast_exp2(s[n][2] - m1); s[n][3] = fast_exp2(s[n][3] - m1);
      l0 += s[n][0] + s[n][1];
      l1 += s[n][2] + s[n][3];
    }
    // O += P V
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = pack_h2(s[2 * kk][0], s[2 * kk][1]);
      const uint32_t a1 = pack_h2(s[2 * kk][2], s[2 * kk][3]);
      const uint32_t a2 = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      const uint32_t a3 = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int n = 0; n < ND; ++n) {
        const __half* vr = &Vt[(n * 8 + gid) * VP + kk * 16 + 2 * t];
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
        mma_f16(o[n], a0, a1, a2, a3, b0, b1);
      }
    }
  }
  l0 += __shfl_xor_sync(ABF_FULL, l0, 1);
  l0 += __shfl_xor_sync(ABF_FULL, l0, 2);
  l1 += __shfl_xor_sync(ABF_FULL, l1, 1);
  l1 += __shfl_xor_sync(ABF_FULL, l1, 2);
  const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
  float* outA = p.out_rot + ((size_t)jA * p.C + tA) * D;
  float* outB = p.out_rot + ((size_t)jB * p.C + tB) * D;
#pragma unroll
  for (int n = 0; n < ND; ++n) {
    const int col = n * 8 + 2 * t;
    if (vA) *reinterpret_cast<float2*>(outA + col) = make_float2(o[n][0] * i0, o[n][1] * i0);
    if (vB) *reinterpret_cast<float2*>(outB + col) = make_float2(o[n][2] * i1, o[n][3] * i1);
  }
}

}  // namespace

#define ABF_PF(B, D) \
  extern "C" __global__ void __launch_bounds__(128) abf_prefill_b##B##_d##D(const AbfPrefillParams p) { prefill_body<B, D>(p); }
ABF_PF(4, 64) ABF_PF(4, 128) ABF_PF(6, 64) ABF_PF(6, 128)
