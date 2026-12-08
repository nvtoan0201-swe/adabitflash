// Phase 2: production decode kernel (one cooperative launch per layer).
//
// Grid (NC, H_launch): NC persistent CTAs per KV head, 128 threads (4 warps).
// Compiled once per bit-width (-DABF_BITS=4 -> decode_v4_4bit.ptx,
// -DABF_BITS=6 -> decode_v45_6bit.ptx), instantiated for D in {64,128} and
// T in {1,2} query tiles (G <= 4 or G <= 8 query heads per KV head).
//
// Per CTA:
//   0. Fused query encode (FWHT + BBW) into M-folded tiles in SMEM.
//      CTA NC-1 additionally computes exact attention over the FP16 tail.
//   1. Stage 1: 1-bit L2-pinned K-plane-0 screener (mma.b1.xor) -> page maxima.
//   1.5 Distributed sub-Gaussian pruning -> per-head active page list.
//   2. Stage 2: active pages only, 6-bit Q x B-bit K (xor.popc) and
//      8-bit P x B-bit V (and.popc), K<->V staggered cp.async double buffer.
//   3. CTA 0: split merge + inverse FWHT + tail merge -> out [H*G][D] f32.
#include "abf_common.cuh"

#ifndef ABF_BITS
#define ABF_BITS 6
#endif

using namespace abf;

namespace {

template <int B, int D, int T>
struct DecodeSmem {
  static constexpr int G_MAX = 4 * T;
  uint32_t k[B * 512];          // K planes of current page  [B][NCOL][4] (NCOL = 64 for D=64)
  uint32_t v[B * D * 4];        // V planes of current page  [B][D][4]
  uint16_t kd[128];
  uint16_t vd[128];
  float s[G_MAX][128];          // stage-2 scores (log2 domain)
  float qf[G_MAX][D];           // raw query (tail attention)
  uint32_t qhi[T][16][4];
  uint32_t qlo[T][16][4];
  uint32_t pp[T][2][16][4];     // 8-bit P planes: [hi/lo][row=plane*4+head][word]
  float qd[G_MAX], qn[G_MAX], qkm[G_MAX];
  float wm[G_MAX], wpop[G_MAX], mp[G_MAX], lp[G_MAX];
  uint32_t epoch;
};

template <int B, int D, int T>
__device__ __forceinline__ void decode_body(const AbfDecodeParams& p) {
  constexpr int E = D / 32;
  constexpr int MAXL = (1 << B) - 1;   // K/V levels
  constexpr int QB = 6;                // queries are encoded on the fly, so always use 6 bits
  constexpr int QMAXL = (1 << QB) - 1;
  // D=64 packs two tokens per 128-bit K column (token c in words 0-1, token c+64 in words 2-3).
  // Two MMAs with A1=[q|q] and A2=[q|~q] give p1 = a+b and p2 = a+64-b, so each token's
  // popcount is recovered exactly: a = (p1+p2-64)/2, b = (p1-p2+64)/2 (linear in plane weights).
  constexpr bool PK = (D == 64);
  constexpr int NCOL = PK ? 64 : 128;  // K columns per page
  constexpr int KBYTES = B * NCOL * 16, VBYTES = B * D * 16;
  __shared__ __align__(16) DecodeSmem<B, D, T> sm;

  const int h = p.head0 + blockIdx.y, c = blockIdx.x, NC = gridDim.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
  const bool is_lo = gid < 4;
  const int hrow = gid & 3;
  const int G = p.G, P_max = p.P_max;
  uint32_t* ws = p.ws + h * ABF_WS_PER_HEAD;
  const uint32_t num_pages = p.state[0];
  const uint32_t tail_len = p.state[1];

  if (tid == 0) sm.epoch = ws[0];
  for (int i = tid; i < T * 64; i += 128) {
    (&sm.qhi[0][0][0])[i] = 0u;
    (&sm.qlo[0][0][0])[i] = 0u;
  }
  __syncthreads();
  const uint32_t epoch = sm.epoch, par = epoch & 1u;
  // Barrier counters are zeroed by CTA 0 at the end of every launch (all CTAs have passed
  // barriers 1-2 and arrived at 3 by then), so the target never depends on launch history
  // and kernels with different CTA counts may share the workspace.
  const uint32_t target = (uint32_t)NC;

  // ---- 0. fused query encode ----
  for (int g = warp; g < G; g += 4) {
    constexpr int EE = E;
    const long long base = (long long)(h * G + g) * p.q_head_stride;
    float x[EE], raw[EE];
#pragma unroll
    for (int e = 0; e < EE; ++e) {
      const int d = e * 32 + lane;
      raw[e] = load_act(p.q, base + d, p.in_bf16);
      x[e] = __fmul_rn(raw[e], p.signs[d]);
      sm.qf[g][d] = raw[e];
    }
    rotate_warp<D>(x, lane);
    int u[EE];
    uint32_t planes[QB][4];
    uint16_t d16;
    float df;
    bbw_encode_warp<QB, D>(x, u, planes, d16, df);
    const float qn = recon_norm_warp<QB, D>(u, df);
    float km = 0.f;
#pragma unroll
    for (int e = 0; e < EE; ++e) km += raw[e] * p.kmean[h * D + e * 32 + lane];
    km = warp_sum(km);
    const int tile = g >> 2, hg = g & 3;
    if (lane < 16) sm.qhi[tile][(lane >> 2) * 4 + hg][lane & 3] = pick_plane<QB>(planes, lane >> 2, lane & 3);
    if (lane >= 16 && lane < 24) {
      const int pl = 4 + ((lane - 16) >> 2);
      sm.qlo[tile][pl == 4 ? hg : 8 + hg][lane & 3] = pick_plane<QB>(planes, pl, lane & 3);
    }
    if (lane == 0) { sm.qd[g] = df; sm.qn[g] = qn; sm.qkm[g] = km; }
  }
  __syncthreads();

  const float sc2 = p.scale * ABF_LOG2E;
  float* part_o = p.part_o + (size_t)h * (NC + 1) * G * D;
  float* part_m = p.part_m + (size_t)h * (NC + 1) * G;
  float* part_l = p.part_l + (size_t)h * (NC + 1) * G;

  // ---- 0b. exact attention over the rolling tail (CTA NC-1) ----
  // 32-token chunks staged in SMEM (the stage-2 buffers are idle here):
  //   K transposed [D][32] so lane = token reads are conflict-free, V row-major [32][D].
  if (c == NC - 1) {
    const uint16_t* tk = reinterpret_cast<const uint16_t*>(p.tail_k) + (size_t)h * p.tail_cap * D;
    const uint16_t* tv = reinterpret_cast<const uint16_t*>(p.tail_v) + (size_t)h * p.tail_cap * D;
    uint16_t* kt = reinterpret_cast<uint16_t*>(sm.k);   // >= D*32*2 bytes for every (B, D)
    uint16_t* vr = reinterpret_cast<uint16_t*>(sm.v);   // >= 32*D*2 bytes
    float m_t[2], l_t[2], o_t[2][E];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      m_t[i] = ABF_NEG;
      l_t[i] = 0.f;
#pragma unroll
      for (int e = 0; e < E; ++e) o_t[i][e] = 0.f;
    }
    for (int c0 = 0; c0 < (int)tail_len; c0 += 32) {
      const int nv = min(32, (int)tail_len - c0);
      for (int i = tid; i < 32 * D / 8; i += 128) {   // 16-byte vectors
        const int tok = i / (D / 8), d0 = (i % (D / 8)) * 8;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (tok < nv) {
          kv = *reinterpret_cast<const uint4*>(tk + (size_t)(c0 + tok) * D + d0);
          vv = *reinterpret_cast<const uint4*>(tv + (size_t)(c0 + tok) * D + d0);
        }
        *reinterpret_cast<uint4*>(vr + tok * D + d0) = vv;
        const uint16_t* ke = reinterpret_cast<const uint16_t*>(&kv);
#pragma unroll
        for (int j = 0; j < 8; ++j) kt[(d0 + j) * 32 + tok] = ke[j];
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int g = warp + 4 * i;
        if (g >= G) continue;
        float acc = 0.f;
        for (int d = 0; d < D; ++d) {
          const uint16_t kb = kt[d * 32 + lane];
          const float kf = p.in_bf16 ? __uint_as_float((uint32_t)kb << 16) : h2f(kb);
          acc = fmaf(sm.qf[g][d], kf, acc);
        }
        const float sv = lane < nv ? (acc - sm.qkm[g]) * sc2 : ABF_NEG;
        const float m_new = fmaxf(m_t[i], warp_max(sv));
        const float alpha = fast_exp2(m_t[i] - m_new);
        const float w = lane < nv ? fast_exp2(sv - m_new) : 0.f;
        l_t[i] = l_t[i] * alpha + warp_sum(w);
        m_t[i] = m_new;
#pragma unroll
        for (int e = 0; e < E; ++e) o_t[i][e] *= alpha;
        for (int tok = 0; tok < nv; ++tok) {
          const float wt = __shfl_sync(ABF_FULL, w, tok);
#pragma unroll
          for (int e = 0; e < E; ++e) {
            const uint16_t vb = vr[tok * D + e * 32 + lane];
            o_t[i][e] = fmaf(wt, p.in_bf16 ? __uint_as_float((uint32_t)vb << 16) : h2f(vb), o_t[i][e]);
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int g = warp + 4 * i;
      if (g >= G) continue;
#pragma unroll
      for (int e = 0; e < E; ++e) part_o[((size_t)NC * G + g) * D + e * 32 + lane] = o_t[i][e];
      if (lane == 0) { part_m[NC * G + g] = m_t[i]; part_l[NC * G + g] = l_t[i]; }
    }
  }

  // A fragments (Q tiles) in registers
  uint32_t ahi0[T], ahi1[T], alo0[T], alo1[T];   // A1 = [q|q] when PK
  uint32_t bhi0[T], bhi1[T], blo0[T], blo1[T];   // A2 = [q|~q] (PK only)
  float qsc1[T], qsc2[T];
#pragma unroll
  for (int tl = 0; tl < T; ++tl) {
    const int tw = PK ? (t & 1) : t;
    ahi0[tl] = sm.qhi[tl][gid][tw];
    ahi1[tl] = sm.qhi[tl][gid + 8][tw];
    alo0[tl] = sm.qlo[tl][gid][tw];
    alo1[tl] = sm.qlo[tl][gid + 8][tw];
    const bool flip = PK && t >= 2;
    bhi0[tl] = flip ? ~ahi0[tl] : ahi0[tl];
    bhi1[tl] = flip ? ~ahi1[tl] : ahi1[tl];
    blo0[tl] = flip ? ~alo0[tl] : alo0[tl];
    blo1[tl] = flip ? ~alo1[tl] : alo1[tl];
    const int head = tl * 4 + hrow;
    const float qd = head < G ? sm.qd[head] : 0.f;
    qsc1[tl] = qd * (float)BitsCfg<QB>::wq_hi * BitsCfg<B>::gamma1 * (float)(1 << (B - 1)) * p.scale;
    qsc2[tl] = qd * sc2;
  }

  // ---- 1. stage-1 screener ----
  const uint4* kp0s = reinterpret_cast<const uint4*>(p.kp0s) + (size_t)h * NCOL;
  const uint16_t* kd_h = p.kd16 + (size_t)h * P_max * ABF_PAGE;
  const uint16_t* vd_h = p.vd16 + (size_t)h * P_max * ABF_PAGE;
  float gm_run[T];
#pragma unroll
  for (int tl = 0; tl < T; ++tl) gm_run[tl] = ABF_NEG;
  // dense mode (pruning disabled / auto-fallback) skips the screener entirely
  const uint32_t s1_pages = p.dense ? 0u : num_pages;
  for (uint32_t pg = c * 4 + warp; pg < s1_pages; pg += NC * 4) {
    float mx[T];
#pragma unroll
    for (int tl = 0; tl < T; ++tl) mx[tl] = ABF_NEG;
    const uint4* base = kp0s + (size_t)pg * p.H * NCOL + lane;
#pragma unroll
    for (int q = 0; q < NCOL / 32; ++q) {
      const uint4 bv = base[q * 32];
      const uint32_t bb[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = q * 32 + j * 8 + 2 * t;
        const uint32_t kdp = *reinterpret_cast<const uint32_t*>(kd_h + (size_t)pg * ABF_PAGE + col);
        const float kde = h2f((uint16_t)(kdp & 0xffffu)), kdo = h2f((uint16_t)(kdp >> 16));
        float kde2 = 0.f, kdo2 = 0.f;
        if (PK) {
          const uint32_t kdp2 = *reinterpret_cast<const uint32_t*>(kd_h + (size_t)pg * ABF_PAGE + col + 64);
          kde2 = h2f((uint16_t)(kdp2 & 0xffffu));
          kdo2 = h2f((uint16_t)(kdp2 >> 16));
        }
#pragma unroll
        for (int tl = 0; tl < T; ++tl) {
          int d[4];
          mma_xor(d, ahi0[tl], ahi1[tl], bb[j]);
          int se = fold_even(d, is_lo), so = fold_odd(d, is_lo);
          se += __shfl_xor_sync(ABF_FULL, se, 16);
          so += __shfl_xor_sync(ABF_FULL, so, 16);
          if (PK) {
            mma_xor(d, bhi0[tl], bhi1[tl], bb[j]);
            int se2 = fold_even(d, is_lo), so2 = fold_odd(d, is_lo);
            se2 += __shfl_xor_sync(ABF_FULL, se2, 16);
            so2 += __shfl_xor_sync(ABF_FULL, so2, 16);
            const int ae = (se + se2 - 64 * 15) >> 1, be = (se - se2 + 64 * 15) >> 1;
            const int ao = (so + so2 - 64 * 15) >> 1, bo = (so - so2 + 64 * 15) >> 1;
            mx[tl] = fmaxf(mx[tl], fmaxf(fmaxf((float)(15 * D - 2 * ae) * kde, (float)(15 * D - 2 * ao) * kdo),
                                         fmaxf((float)(15 * D - 2 * be) * kde2, (float)(15 * D - 2 * bo) * kdo2)));
          } else {
            const float fe = (float)(15 * D - 2 * se) * kde;
            const float fo = (float)(15 * D - 2 * so) * kdo;
            mx[tl] = fmaxf(mx[tl], fmaxf(fe, fo));
          }
        }
      }
    }
#pragma unroll
    for (int tl = 0; tl < T; ++tl) {
      float v = mx[tl];
      v = fmaxf(v, __shfl_xor_sync(ABF_FULL, v, 1));
      v = fmaxf(v, __shfl_xor_sync(ABF_FULL, v, 2));
      v *= qsc1[tl];
      const int head = tl * 4 + hrow;
      if (is_lo && t == 0 && head < G) {
        p.bmax[((size_t)h * P_max + pg) * G + head] = v;
        gm_run[tl] = fmaxf(gm_run[tl], v);
      }
    }
  }
  if (is_lo && t == 0) {
#pragma unroll
    for (int tl = 0; tl < T; ++tl) {
      const int head = tl * 4 + hrow;
      if (head < G && gm_run[tl] > ABF_NEG) atomicMax(&ws[8 + par * 8 + head], f2ord(gm_run[tl]));
    }
  }
  head_barrier(&ws[1], target);

  // ---- 1.5 pruning ----
  {
    float gthr[ABF_MAX_G], qn[ABF_MAX_G];
    const float coef = p.z_sigma * p.scale * InvSqrtD<D>::v;
#pragma unroll
    for (int g = 0; g < ABF_MAX_G; ++g) {
      if (g < G) {
        gthr[g] = ord2f(__ldcg(&ws[8 + par * 8 + g])) - p.tau;
        qn[g] = coef * sm.qn[g];
      }
    }
    uint32_t* act = p.act_list + (size_t)h * P_max;
    for (uint32_t b = c * 128 + tid; b < num_pages; b += NC * 128) {
      bool keep = p.dense || b == 0 || b + 1 == num_pages;
      if (!keep) {
        const float R = p.rpage[(size_t)h * P_max + b];
        const float* bm = p.bmax + ((size_t)h * P_max + b) * G;
#pragma unroll
        for (int g = 0; g < ABF_MAX_G; ++g)
          if (g < G) keep |= (__ldcg(bm + g) + qn[g] * R) >= gthr[g];
      }
      if (keep) act[atomicAdd(&ws[4 + par], 1u)] = b;
    }
  }
  head_barrier(&ws[2], target);
  const uint32_t n_act = __ldcg(&ws[4 + par]);

  // ---- 2. stage-2 refinement on active pages ----
  float acc[T][4][2];
  float m_run[T], l_run[T];
#pragma unroll
  for (int tl = 0; tl < T; ++tl) {
    m_run[tl] = ABF_NEG;
    l_run[tl] = 0.f;
#pragma unroll
    for (int dg = 0; dg < 4; ++dg) acc[tl][dg][0] = acc[tl][dg][1] = 0.f;
  }
  const uint32_t* act = p.act_list + (size_t)h * P_max;

  auto issue_k = [&](uint32_t pg) {
    const char* blk = reinterpret_cast<const char*>(p.blk_table[2 * pg] + (unsigned long long)h * KBYTES);
    for (int i = tid; i < KBYTES / 16; i += 128) cp_async16(&sm.k[i * 4], blk + i * 16);
    if (tid < 16) cp_async16(&sm.kd[tid * 8], kd_h + (size_t)pg * ABF_PAGE + tid * 8);
    cp_async_commit();
  };
  auto issue_v = [&](uint32_t pg) {
    const char* blk = reinterpret_cast<const char*>(p.blk_table[2 * pg + 1] + (unsigned long long)h * VBYTES);
    for (int i = tid; i < VBYTES / 16; i += 128) cp_async16(&sm.v[i * 4], blk + i * 16);
    if (tid < 16) cp_async16(&sm.vd[tid * 8], vd_h + (size_t)pg * ABF_PAGE + tid * 8);
    cp_async_commit();
  };

  uint32_t idx = c;
  if (idx < n_act) {
    uint32_t pg = __ldcg(act + idx);
    issue_k(pg);
    while (true) {
      issue_v(pg);
      cp_async_wait<1>();
      __syncthreads();

      // 2A: exact 6-bit Q x B-bit K (warp owns NCOL/4 columns; PK columns hold 2 tokens)
#pragma unroll
      for (int sub = 0; sub < NCOL / 32; ++sub) {
        const int coln = warp * (NCOL / 4) + sub * 8 + gid;
        uint32_t b[B];
#pragma unroll
        for (int pl = 0; pl < B; ++pl) b[pl] = sm.k[pl * NCOL * 4 + coln * 4 + t];
        const int tokl = warp * (NCOL / 4) + sub * 8 + 2 * t;
        const uint32_t kdp = *reinterpret_cast<const uint32_t*>(&sm.kd[tokl]);
        const float kde = h2f((uint16_t)(kdp & 0xffffu)), kdo = h2f((uint16_t)(kdp >> 16));
#pragma unroll
        for (int tl = 0; tl < T; ++tl) {
          int ae = 0, ao = 0, le = 0, lo = 0;          // A1 sums (hi rows, lo rows)
          int ae2 = 0, ao2 = 0, le2 = 0, lo2 = 0;      // A2 sums (PK only)
#pragma unroll
          for (int pl = 0; pl < B; ++pl) {
            int d[4];
            mma_xor(d, ahi0[tl], ahi1[tl], b[pl]);
            ae += fold_even(d, is_lo) << (B - 1 - pl);
            ao += fold_odd(d, is_lo) << (B - 1 - pl);
            mma_xor(d, alo0[tl], alo1[tl], b[pl]);
            le += (d[0] * 2 + d[2]) << (B - 1 - pl);
            lo += (d[1] * 2 + d[3]) << (B - 1 - pl);
            if (PK) {
              mma_xor(d, bhi0[tl], bhi1[tl], b[pl]);
              ae2 += fold_even(d, is_lo) << (B - 1 - pl);
              ao2 += fold_odd(d, is_lo) << (B - 1 - pl);
              mma_xor(d, blo0[tl], blo1[tl], b[pl]);
              le2 += (d[0] * 2 + d[2]) << (B - 1 - pl);
              lo2 += (d[1] * 2 + d[3]) << (B - 1 - pl);
            }
          }
          ae += __shfl_xor_sync(ABF_FULL, ae, 16);
          ao += __shfl_xor_sync(ABF_FULL, ao, 16);
          if (PK) {
            ae2 += __shfl_xor_sync(ABF_FULL, ae2, 16);
            ao2 += __shfl_xor_sync(ABF_FULL, ao2, 16);
          }
          const int head = tl * 4 + hrow;
          if (is_lo && head < G) {
            constexpr int KD = D * MAXL * QMAXL;
            if (PK) {
              constexpr int CH = 64 * 15 * MAXL, CL = 64 * 3 * MAXL;  // 64 * sum(row weights) * sum(K weights)
              const int tae = 4 * ((ae + ae2 - CH) >> 1) + ((le + le2 - CL) >> 1);
              const int tao = 4 * ((ao + ao2 - CH) >> 1) + ((lo + lo2 - CL) >> 1);
              const int tbe = 4 * ((ae - ae2 + CH) >> 1) + ((le - le2 + CL) >> 1);
              const int tbo = 4 * ((ao - ao2 + CH) >> 1) + ((lo - lo2 + CL) >> 1);
              const uint32_t kdp2 = *reinterpret_cast<const uint32_t*>(&sm.kd[tokl + 64]);
              sm.s[head][tokl] = (float)(KD - 2 * tae) * kde * qsc2[tl];
              sm.s[head][tokl + 1] = (float)(KD - 2 * tao) * kdo * qsc2[tl];
              sm.s[head][tokl + 64] = (float)(KD - 2 * tbe) * h2f((uint16_t)(kdp2 & 0xffffu)) * qsc2[tl];
              sm.s[head][tokl + 65] = (float)(KD - 2 * tbo) * h2f((uint16_t)(kdp2 >> 16)) * qsc2[tl];
            } else {
              sm.s[head][tokl] = (float)(KD - 2 * (4 * ae + le)) * kde * qsc2[tl];
              sm.s[head][tokl + 1] = (float)(KD - 2 * (4 * ao + lo)) * kdo * qsc2[tl];
            }
          }
        }
      }
      cp_async_wait<0>();
      __syncthreads();

      const uint32_t nidx = idx + NC;
      const bool has_next = nidx < n_act;
      uint32_t npg = 0;
      if (has_next) {
        npg = __ldcg(act + nidx);
        issue_k(npg);
      }

      // 2B: per-page softmax + 8-bit P packing via ballot
      for (int g = warp; g < G; g += 4) {
        float s[4], w[4], e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = sm.s[g][lane + 32 * j];
        float mp = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        mp = warp_max(mp);
        float lp = 0.f, wm = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          w[j] = fast_exp2(s[j] - mp);
          lp += w[j];
          e[j] = w[j] * h2f(sm.vd[lane + 32 * j]);
          wm = fmaxf(wm, e[j]);
        }
        lp = warp_sum(lp);
        wm = warp_max(wm) + 1e-30f;
        const float inv = 255.f / wm;
        int u[4], us = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u[j] = min(__float2int_rn(e[j] * inv), 255);
          us += u[j];
        }
        us = warp_sum_i(us);
        const int tile = g >> 2, hg = g & 3;
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t m = __ballot_sync(ABF_FULL, (u[j] >> (7 - bit)) & 1);
            if (lane == 0) sm.pp[tile][bit >> 2][(bit & 3) * 4 + hg][j] = m;
          }
        }
        if (lane == 0) {
          sm.wm[g] = wm * (1.f / 255.f);
          sm.wpop[g] = (float)(MAXL * us);
          sm.mp[g] = mp;
          sm.lp[g] = lp;
        }
      }
      __syncthreads();

      // 2C: exact 8-bit P x B-bit V (warp owns dims warp*32 .. +31)
#pragma unroll
      for (int tl = 0; tl < T; ++tl) {
        const int head = tl * 4 + hrow;
        const float mp = head < G ? sm.mp[head] : 0.f;
        const float lp = head < G ? sm.lp[head] : 0.f;
        const float m_new = fmaxf(m_run[tl], mp);
        const float alpha = fast_exp2(m_run[tl] - m_new);
        const float beta = fast_exp2(mp - m_new);
        l_run[tl] = l_run[tl] * alpha + lp * beta;
        m_run[tl] = m_new;
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) { acc[tl][dg][0] *= alpha; acc[tl][dg][1] *= alpha; }
      }
      if (warp * 32 < D) {
        uint32_t pa[T][4];
        float bsc[T], wpop[T];
#pragma unroll
        for (int tl = 0; tl < T; ++tl) {
          pa[tl][0] = sm.pp[tl][0][gid][t];
          pa[tl][1] = sm.pp[tl][0][gid + 8][t];
          pa[tl][2] = sm.pp[tl][1][gid][t];
          pa[tl][3] = sm.pp[tl][1][gid + 8][t];
          const int head = tl * 4 + hrow;
          const float mp = head < G ? sm.mp[head] : 0.f;
          bsc[tl] = head < G ? fast_exp2(mp - m_run[tl]) * sm.wm[head] : 0.f;
          wpop[tl] = head < G ? sm.wpop[head] : 0.f;
        }
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          const int dimn = warp * 32 + dg * 8 + gid;
          uint32_t b[B];
#pragma unroll
          for (int pl = 0; pl < B; ++pl) b[pl] = sm.v[(pl * D + dimn) * 4 + t];
#pragma unroll
          for (int tl = 0; tl < T; ++tl) {
            int he = 0, ho = 0, le = 0, lo = 0;
#pragma unroll
            for (int pl = 0; pl < B; ++pl) {
              int d[4];
              mma_and(d, pa[tl][0], pa[tl][1], b[pl]);
              he += fold_even(d, is_lo) << (B - 1 - pl);
              ho += fold_odd(d, is_lo) << (B - 1 - pl);
              mma_and(d, pa[tl][2], pa[tl][3], b[pl]);
              le += fold_even(d, is_lo) << (B - 1 - pl);
              lo += fold_odd(d, is_lo) << (B - 1 - pl);
            }
            int ae = 16 * he + le, ao = 16 * ho + lo;
            ae += __shfl_xor_sync(ABF_FULL, ae, 16);
            ao += __shfl_xor_sync(ABF_FULL, ao, 16);
            acc[tl][dg][0] += ((float)(2 * ae) - wpop[tl]) * bsc[tl];
            acc[tl][dg][1] += ((float)(2 * ao) - wpop[tl]) * bsc[tl];
          }
        }
      }
      __syncthreads();
      if (!has_next) break;
      idx = nidx;
      pg = npg;
    }
  }

  // partial results of this CTA
#pragma unroll
  for (int tl = 0; tl < T; ++tl) {
    const int head = tl * 4 + hrow;
    if (is_lo && head < G) {
      if (warp * 32 < D) {
        float* po = part_o + ((size_t)c * G + head) * D + warp * 32 + 2 * t;
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) *reinterpret_cast<float2*>(po + dg * 8) = make_float2(acc[tl][dg][0], acc[tl][dg][1]);
      }
      if (warp == 0 && t == 0) { part_m[c * G + head] = m_run[tl]; part_l[c * G + head] = l_run[tl]; }
    }
  }
  head_barrier(&ws[3], target, c == 0);
  if (c != 0) return;

  // ---- 3. merge splits, inverse FWHT, merge tail ----
  // Lanes scan the split statistics in parallel; only splits that refined at least
  // one page are accumulated, four at a time so their L2 loads overlap.
  constexpr int SPL = 4;  // supports NC + 1 <= 128 splits
  for (int g = warp; g < G; g += 4) {
    float ms[SPL], ls[SPL];
    float mloc = ABF_NEG;
#pragma unroll
    for (int j = 0; j < SPL; ++j) {
      const int s = j * 32 + lane;
      ms[j] = ABF_NEG;
      ls[j] = 0.f;
      if (s <= NC) {
        ls[j] = __ldcg(part_l + s * G + g);
        ms[j] = __ldcg(part_m + s * G + g);
        if (ls[j] > 0.f) mloc = fmaxf(mloc, ms[j]);
      }
    }
    const float mmax = warp_max(mloc);
    float Lloc = 0.f;
#pragma unroll
    for (int j = 0; j < SPL; ++j) {
      ms[j] = ls[j] > 0.f ? fast_exp2(ms[j] - mmax) : 0.f;   // ms now holds the split weight
      Lloc += ls[j] * ms[j];
    }
    const float L = warp_sum(Lloc);
    float o[E];
#pragma unroll
    for (int e = 0; e < E; ++e) o[e] = 0.f;
#pragma unroll
    for (int j = 0; j < SPL; ++j) {
      uint32_t mask = __ballot_sync(ABF_FULL, ms[j] > 0.f && j * 32 + lane < NC);
      while (mask) {
        int src[4];
        float f[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          src[u] = mask ? __ffs(mask) - 1 : -1;
          if (mask) mask &= mask - 1;
          f[u] = __shfl_sync(ABF_FULL, ms[j], src[u] < 0 ? 0 : src[u]);
        }
        float vals[4][E];
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int e = 0; e < E; ++e)
            vals[u][e] = src[u] < 0 ? 0.f : __ldcg(part_o + ((size_t)(j * 32 + src[u]) * G + g) * D + e * 32 + lane);
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int e = 0; e < E; ++e) o[e] = fmaf(src[u] < 0 ? 0.f : f[u], vals[u][e], o[e]);
      }
    }
    fwht_warp<D>(o, lane);
    float tsel = 0.f;
#pragma unroll
    for (int j = 0; j < SPL; ++j) if (j == (NC >> 5)) tsel = ms[j];
    const float ft = __shfl_sync(ABF_FULL, tsel, NC & 31);  // tail split weight
    const float invL = L > 0.f ? 1.f / L : 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = e * 32 + lane;
      float v = o[e] * InvSqrtD<D>::v * p.signs[d];
      if (ft > 0.f) v += ft * __ldcg(part_o + ((size_t)NC * G + g) * D + d);
      v *= invL;
      const size_t oi = (size_t)(h * G + g) * D + d;
      if (p.out_dtype == 0) reinterpret_cast<float*>(p.out)[oi] = v;
      else if (p.out_dtype == 1) reinterpret_cast<__half*>(p.out)[oi] = __float2half_rn(v);
      else reinterpret_cast<__nv_bfloat16*>(p.out)[oi] = __float2bfloat16_rn(v);
    }
  }
  __syncthreads();
  if (tid == 0) {
    ws[4 + (par ^ 1u)] = 0u;
#pragma unroll
    for (int g = 0; g < 8; ++g) ws[8 + (par ^ 1u) * 8 + g] = 0u;
    if (p.stats && !p.dense) p.stats[h] = n_act;  // only screening launches report the ratio
    ws[1] = 0u;
    ws[2] = 0u;
    ws[3] = 0u;
    __threadfence();
    ws[0] = epoch + 1u;
  }
}

}  // namespace

#define ABF_DEC_NAME2(B, D, T) abf_decode_b##B##_d##D##_t##T
#define ABF_DEC_NAME(B, D, T) ABF_DEC_NAME2(B, D, T)
#define ABF_DEC(D, T)                                                                       \
  extern "C" __global__ void __launch_bounds__(128) ABF_DEC_NAME(ABF_BITS, D, T)(const AbfDecodeParams p) { \
    decode_body<ABF_BITS, D, T>(p);                                                         \
  }
ABF_DEC(64, 1) ABF_DEC(64, 2) ABF_DEC(128, 1) ABF_DEC(128, 2)
