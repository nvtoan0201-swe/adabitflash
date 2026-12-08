// Phase 1: 100% on-GPU encoders.
//   abf_encode_q_b{B}_d{D}_t{T} : FWHT + BBW query encode into M-folded mma tiles
//   abf_seal_b{B}_d{D}          : seal 128-token pages (K centering, FWHT, BBW,
//                                 KP0 swizzle, V bit-plane transpose, page residual bound)
//   abf_kmean_d{D}              : per-head channel mean of K (centering vector)
//   abf_copy_tokens             : append raw tokens into the rolling FP16/BF16 tail
//   abf_update_ptrs             : stream-ordered page-table updates (tier migration)
//   abf_rotate_d{D} / abf_unrotate_d{D} : dense rotation helpers for prefill
//   abf_l2_prefetch             : warm L2 with the next layer's KP0 (copy-engine overlap)
#include "abf_common.cuh"

using namespace abf;

// --------------------------------------------------------------------------
// Query encode (shared with the fused decode kernel through encode_q_into()).
// --------------------------------------------------------------------------
template <int B, int D>
__device__ __forceinline__ void encode_q_vec(const void* q, long long base, int in_bf16, const float* signs,
                                             int lane, uint32_t (&planes)[B][4], float& df, float& qn,
                                             float (&raw)[D / 32]) {
  constexpr int E = D / 32;
  float x[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = e * 32 + lane;
    raw[e] = load_act(q, base + d, in_bf16);
    x[e] = __fmul_rn(raw[e], signs[d]);
  }
  rotate_warp<D>(x, lane);
  int u[E];
  uint16_t d16;
  bbw_encode_warp<B, D>(x, u, planes, d16, df);
  qn = recon_norm_warp<B, D>(u, df);
}

// Writes one head's planes into tile layout: qhi[tile][row][word], row = plane*4 + (g%4)
// (planes 0..3); for B=6 planes 4,5 go to qlo rows (g%4) and 8+(g%4).
template <int B>
__device__ __forceinline__ void store_q_tiles(uint32_t* qhi, uint32_t* qlo, int g, int lane,
                                              const uint32_t (&planes)[B][4]) {
  const int tile = g >> 2, hg = g & 3;
  if (lane < 16) {
    const int p = lane >> 2, w = lane & 3;
    qhi[(tile * 16 + p * 4 + hg) * 4 + w] = pick_plane<B>(planes, p, w);
  }
  if (B == 6 && lane >= 16 && lane < 24) {
    const int p = 4 + ((lane - 16) >> 2), w = lane & 3;
    const int row = (p == 4) ? hg : 8 + hg;
    qlo[(tile * 16 + row) * 4 + w] = pick_plane<B>(planes, p, w);
  }
}

template <int B, int D, int T>
__device__ __forceinline__ void encode_q_kernel_body(const AbfEncodeQParams& p) {
  const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t* qhi = p.qhi + (size_t)h * T * 64;
  uint32_t* qlo = p.qlo + (size_t)h * T * 64;
  for (int i = threadIdx.x; i < T * 64; i += blockDim.x) { qhi[i] = 0u; qlo[i] = 0u; }
  __syncthreads();
  for (int g = warp; g < p.G; g += blockDim.x >> 5) {
    uint32_t planes[B][4];
    float df, qn, raw[D / 32];
    encode_q_vec<B, D>(p.q, (long long)(h * p.G + g) * p.q_head_stride, p.in_bf16, p.signs, lane, planes, df, qn, raw);
    store_q_tiles<B>(qhi, qlo, g, lane, planes);
    if (lane == 0) { p.qd[h * p.G + g] = df; p.qn[h * p.G + g] = qn; }
  }
}

#define ABF_ENCQ(B, D, T)                                                                 \
  extern "C" __global__ void __launch_bounds__(128) abf_encode_q_b##B##_d##D##_t##T(const AbfEncodeQParams p) { \
    encode_q_kernel_body<B, D, T>(p);                                                     \
  }
ABF_ENCQ(4, 64, 1) ABF_ENCQ(4, 64, 2) ABF_ENCQ(4, 128, 1) ABF_ENCQ(4, 128, 2)
ABF_ENCQ(6, 64, 1) ABF_ENCQ(6, 64, 2) ABF_ENCQ(6, 128, 1) ABF_ENCQ(6, 128, 2)

// --------------------------------------------------------------------------
// Seal: encode n_pages full pages for all KV heads (see seal_body for the grid).
// Page-group block layout for head h at blk_ptr + h*BLK:
//   K planes [B][128 tok][4 u32]  (B*2048 B)
//   V planes [B][D dim][4 u32]    (B*D*16 B, bit t of word w = token w*32+t)
// --------------------------------------------------------------------------
// Seal: grid (n_pages, H, 2 * TQ), 256 threads. blockIdx.z = part * TQ + q: part 0 encodes K,
// part 1 encodes V, for token group q. Every output decomposes by 32-token group (K columns,
// V word q of every dim, KP0 slots, per-token deltas), so one page spreads over 2*TQ CTAs.
// D=128: TQ=4 groups of tokens [32q, 32q+32). D=64 (two tokens per K column): TQ=2 groups of
// columns [32q, 32q+32), i.e. tokens 32q..32q+31 and 64+32q..64+32q+31.
template <int B, int D>
__device__ __forceinline__ void seal_body(const AbfSealParams& p) {
  constexpr int E = D / 32;
  constexpr bool PK = (D == 64);
  constexpr int NCOL = PK ? 64 : 128;
  constexpr int TQ = NCOL / 32;            // token groups per page
  constexpr int TOK = ABF_PAGE / TQ;       // tokens per CTA (32 or 64)
  constexpr int NW = 8;
  constexpr int TPW = TOK / NW;
  constexpr int UPITCH = D + 4;
  constexpr int KBYTES = B * NCOL * 16, VBYTES = B * D * 16;
  __shared__ __align__(16) uint32_t s_k[B * 32 * 4];   // this group's 32 K columns
  __shared__ uint8_t s_u[TOK * UPITCH];
  __shared__ float s_rmax[NW];

  const int j = blockIdx.x, h = blockIdx.y;
  const bool isK = blockIdx.z < TQ;
  const int q = blockIdx.z % TQ;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pg = p.page0 + j;
  const long long src0 = (long long)h * p.head_stride + (long long)j * ABF_PAGE * p.tok_stride;
  const float c0 = __fmul_rn(__fmul_rn(BitsCfg<B>::gamma1, 1.0f), (float)(1 << (B - 1)));
  auto tok_of = [&](int li) { return PK ? (li < 32 ? q * 32 + li : 64 + q * 32 + (li - 32)) : q * 32 + li; };

  // issue all loads first so their latencies overlap
  const uint16_t* src = reinterpret_cast<const uint16_t*>(isK ? p.k : p.v);
  uint16_t raw[TPW][E];
#pragma unroll
  for (int i = 0; i < TPW; ++i) {
    const long long base = src0 + (long long)tok_of(warp * TPW + i) * p.tok_stride;
#pragma unroll
    for (int e = 0; e < E; ++e) raw[i][e] = src[base + e * 32 + lane];
  }
  float kmv[E], sgn[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    kmv[e] = isK ? p.kmean[h * D + e * 32 + lane] : 0.f;
    sgn[e] = p.signs[e * 32 + lane];
  }
  float rmax = 0.f;

#pragma unroll
  for (int i = 0; i < TPW; ++i) {
    const int li = warp * TPW + i, t = tok_of(li);
    float x[E];
    int u[E];
    uint32_t planes[B][4];
    uint16_t d16;
    float df;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float a = p.in_bf16 ? __uint_as_float(static_cast<uint32_t>(raw[i][e]) << 16) : h2f(raw[i][e]);
      x[e] = __fmul_rn(__fsub_rn(a, kmv[e]), sgn[e]);
    }
    rotate_warp<D>(x, lane);
    bbw_encode_warp<B, D>(x, u, planes, d16, df);
    if (isK) {
      const int col = (t & (NCOL - 1)) - q * 32;          // local column 0..31
      if (PK) {
        if (lane < B * 2) {
          const int pl = lane >> 1, w = lane & 1;
          s_k[(pl * 32 + col) * 4 + (t >> 6) * 2 + w] = pick_plane<B>(planes, pl, w);
        }
      } else if (lane < B * 4) {
        const int pl = lane >> 2, w = lane & 3;
        s_k[(pl * 32 + col) * 4 + w] = pick_plane<B>(planes, pl, w);
      }
      if (lane == 0) p.kd16[((size_t)h * p.P_max + pg) * ABF_PAGE + t] = d16;
      // residual of the 1-bit prefix used by the stage-1 screener
      const float cp = __fmul_rn(c0, df);
      float res[E];
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const bool bit = (u[e] >> (B - 1)) & 1;
        res[e] = __fsub_rn(x[e], bit ? cp : -cp);
      }
      rmax = fmaxf(rmax, __fsqrt_rn(sumsq_warp<D>(res)));
    } else {
#pragma unroll
      for (int e = 0; e < E; ++e) s_u[li * UPITCH + e * 32 + lane] = (uint8_t)u[e];
      if (lane == 0) p.vd16[((size_t)h * p.P_max + pg) * ABF_PAGE + t] = d16;
    }
  }
  if (lane == 0) s_rmax[warp] = rmax;
  __syncthreads();

  if (!isK) {
    // V bit-planes: word (q, or q+2 for the second token block when PK) of every dim
    uint32_t* vdst = reinterpret_cast<uint32_t*>(p.blk_ptr[2 * j + 1] + (unsigned long long)h * VBYTES);
    for (int it = warp; it < D * (TOK / 32); it += NW) {
      const int d = it % D, g = it / D;                    // g: 32-token block inside this CTA
      const int uu = s_u[(g * 32 + lane) * UPITCH + d];
      uint32_t m[B];
#pragma unroll
      for (int pl = 0; pl < B; ++pl) m[pl] = __ballot_sync(ABF_FULL, (uu >> (B - 1 - pl)) & 1);
      if (lane < B) {
        uint32_t val = m[0];
#pragma unroll
        for (int pl = 1; pl < B; ++pl) if (lane == pl) val = m[pl];
        vdst[(lane * D + d) * 4 + q + 2 * g] = val;
      }
    }
    return;
  }

  // KP0 swizzle: slot q*32 + l -> {column q*32 + j*8 + gid, word t} for j = 0..3
  if (threadIdx.x < 32) {
    const int l = threadIdx.x, gid = l >> 2, tt = l & 3;
    uint4 val;
    val.x = s_k[(0 * 8 + gid) * 4 + tt];
    val.y = s_k[(1 * 8 + gid) * 4 + tt];
    val.z = s_k[(2 * 8 + gid) * 4 + tt];
    val.w = s_k[(3 * 8 + gid) * 4 + tt];
    reinterpret_cast<uint4*>(p.kp0s)[((size_t)pg * p.H + h) * NCOL + q * 32 + l] = val;
  }
  // this group's 32 K columns of every plane (coalesced 16-byte stores)
  {
    uint4* kdst = reinterpret_cast<uint4*>(p.blk_ptr[2 * j] + (unsigned long long)h * KBYTES);
    const uint4* sk = reinterpret_cast<const uint4*>(s_k);
    for (int i = threadIdx.x; i < B * 32; i += blockDim.x) kdst[(i >> 5) * NCOL + q * 32 + (i & 31)] = sk[i];
  }
  if (threadIdx.x == 0) {
    float m = s_rmax[0];
    for (int w = 1; w < NW; ++w) m = fmaxf(m, s_rmax[w]);
    // non-negative floats order like their bit patterns; rpage is zero before a page is sealed
    atomicMax(reinterpret_cast<unsigned int*>(p.rpage) + (size_t)h * p.P_max + pg, __float_as_uint(m));
    if (h == 0 && q == 0) {
      p.blk_table[2 * pg] = p.blk_ptr[2 * j];
      p.blk_table[2 * pg + 1] = p.blk_ptr[2 * j + 1];
      if (j == 0 && p.set_state) { p.state[0] = p.page0 + p.n_pages; p.state[1] = p.tail_after; }
    }
  }
}

#define ABF_SEAL(B, D) \
  extern "C" __global__ void __launch_bounds__(256) abf_seal_b##B##_d##D(const AbfSealParams p) { seal_body<B, D>(p); }
ABF_SEAL(4, 64) ABF_SEAL(4, 128) ABF_SEAL(6, 64) ABF_SEAL(6, 128)

// --------------------------------------------------------------------------
// K channel mean: grid (H), block 256.
// --------------------------------------------------------------------------
template <int D>
__device__ __forceinline__ void kmean_body(const AbfKMeanParams& p) {
  constexpr int R = 256 / D;
  __shared__ float s_acc[256];
  const int h = blockIdx.x, d = threadIdx.x % D, ph = threadIdx.x / D;
  float acc = 0.f;
  for (int t = ph; t < p.n; t += R) acc += load_act(p.k, (long long)h * p.head_stride + (long long)t * p.tok_stride + d, p.in_bf16);
  s_acc[threadIdx.x] = acc;
  __syncthreads();
  if (ph == 0) {
    for (int r = 1; r < R; ++r) acc += s_acc[r * D + d];
    p.kmean[h * D + d] = p.n > 0 ? acc / (float)p.n : 0.f;
  }
}
extern "C" __global__ void __launch_bounds__(256) abf_kmean_d64(const AbfKMeanParams p) { kmean_body<64>(p); }
extern "C" __global__ void __launch_bounds__(256) abf_kmean_d128(const AbfKMeanParams p) { kmean_body<128>(p); }

// --------------------------------------------------------------------------
// Tail append: grid (n, H), block 64; copies 16-bit elements.
// --------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) abf_copy_tokens(const AbfCopyParams p) {
  const int i = blockIdx.x, h = blockIdx.y;
  const uint16_t* k = reinterpret_cast<const uint16_t*>(p.k);
  const uint16_t* v = reinterpret_cast<const uint16_t*>(p.v);
  uint16_t* tk = reinterpret_cast<uint16_t*>(p.tail_k);
  uint16_t* tv = reinterpret_cast<uint16_t*>(p.tail_v);
  const long long src = (long long)h * p.head_stride + (long long)i * p.tok_stride;
  const long long dst = ((long long)h * p.tail_cap + p.pos + i) * p.D;
  for (int d = threadIdx.x; d < p.D; d += blockDim.x) {
    tk[dst + d] = k[src + d];
    tv[dst + d] = v[src + d];
  }
  if (i == 0 && h == 0 && threadIdx.x == 0) p.state[1] = p.new_tail_len;
}

extern "C" __global__ void abf_update_ptrs(const AbfPtrUpdateParams p) {
  const int i = threadIdx.x;
  if (i < p.n) p.blk_table[p.idx[i]] = p.val[i];
}

extern "C" __global__ void abf_l2_prefetch(const AbfPrefetchParams p) {
  const char* base = reinterpret_cast<const char*>(p.ptr);
  for (unsigned long long off = (blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x) * 128ull; off < p.bytes;
       off += (unsigned long long)gridDim.x * blockDim.x * 128ull) {
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(base + off));
  }
}

// --------------------------------------------------------------------------
// Dense rotation for prefill: warp per row. Grid (ceil(n_heads*n_tok/4)), block 128.
// --------------------------------------------------------------------------
template <int D>
__device__ __forceinline__ void rotate_body(const AbfRotateParams& p) {
  constexpr int E = D / 32;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= (long long)p.n_heads * p.n_tok) return;
  const int j = (int)(row / p.n_tok), i = (int)(row % p.n_tok);
  const long long base = (long long)j * p.head_stride + (long long)i * p.tok_stride;
  const float* km = p.kmean ? p.kmean + (j / p.kv_div) * D : nullptr;
  float x[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = e * 32 + lane;
    float v = load_act(p.x, base + d, p.in_bf16);
    if (km) v = __fsub_rn(v, km[d]);
    x[e] = __fmul_rn(v, p.signs[d]);
  }
  rotate_warp<D>(x, lane);
#pragma unroll
  for (int e = 0; e < E; ++e) p.out[row * D + e * 32 + lane] = __half_as_ushort(__float2half_rn(x[e]));
}
extern "C" __global__ void __launch_bounds__(128) abf_rotate_d64(const AbfRotateParams p) { rotate_body<64>(p); }
extern "C" __global__ void __launch_bounds__(128) abf_rotate_d128(const AbfRotateParams p) { rotate_body<128>(p); }

template <int D>
__device__ __forceinline__ void unrotate_body(const AbfUnrotateParams& p) {
  constexpr int E = D / 32;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= (long long)p.n_heads * p.n_tok) return;
  const int j = (int)(row / p.n_tok), i = (int)(row % p.n_tok);
  float x[E];
#pragma unroll
  for (int e = 0; e < E; ++e) x[e] = p.x[row * D + e * 32 + lane];
  fwht_warp<D>(x, lane);
  const long long base = (long long)j * p.head_stride + (long long)i * p.tok_stride;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = e * 32 + lane;
    const float v = x[e] * InvSqrtD<D>::v * p.signs[d];
    if (p.out_dtype == 0) reinterpret_cast<float*>(p.out)[base + d] = v;
    else if (p.out_dtype == 1) reinterpret_cast<__half*>(p.out)[base + d] = __float2half_rn(v);
    else reinterpret_cast<__nv_bfloat16*>(p.out)[base + d] = __float2bfloat16_rn(v);
  }
}
extern "C" __global__ void __launch_bounds__(128) abf_unrotate_d64(const AbfUnrotateParams p) { unrotate_body<64>(p); }
extern "C" __global__ void __launch_bounds__(128) abf_unrotate_d128(const AbfUnrotateParams p) { unrotate_body<128>(p); }
