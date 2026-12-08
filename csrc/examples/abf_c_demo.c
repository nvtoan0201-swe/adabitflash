/* Minimal C ABI demo: Llama-3-8B attention geometry, 32K tokens, 4 decode steps on layer 0.
 * Build: cmake -S csrc -B build && cmake --build build && ./build/abf_c_demo */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "adabitflash.h"
#include "cuda_min.h"

static uint16_t f2h(float f) { /* round-to-nearest fp32 -> fp16 for |f| < 65504, normals only */
  union { float f; uint32_t u; } v = {f};
  uint32_t s = (v.u >> 16) & 0x8000u, e = (v.u >> 23) & 0xff, m = v.u & 0x7fffffu;
  if (e < 113) return (uint16_t)s;
  uint32_t h = s | ((e - 112) << 10) | (m >> 13);
  if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) h++;
  return (uint16_t)h;
}
static float h2f(uint16_t h) {
  union { float f; uint32_t u; } v;
  uint32_t e = (h >> 10) & 0x1f;
  v.u = ((uint32_t)(h & 0x8000u) << 16) | (e ? ((e + 112) << 23) | ((uint32_t)(h & 0x3ffu) << 13) : 0);
  return v.f;
}
static float randn(void) {
  float u1 = (rand() + 1.0f) / (RAND_MAX + 2.0f), u2 = (rand() + 1.0f) / (RAND_MAX + 2.0f);
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}

#define CK(x) do { CUresult r_ = (x); if (r_) { printf("CUDA error %d at %s\n", r_, #x); return 1; } } while (0)

int main(void) {
  const int L = 32, HQ = 32, H = 8, D = 128, N = 32768, G = HQ / H;
  abf_cache* c = abf_cache_create(L, HQ, H, D, N + 16, 6, -1);
  if (!c) { printf("create failed: %s\n", abf_last_error()); return 1; }

  size_t kv_elems = (size_t)H * N * D;
  uint16_t* hk = malloc(kv_elems * 2), *hv = malloc(kv_elems * 2), *hq = malloc((size_t)HQ * D * 2);
  for (size_t i = 0; i < kv_elems; ++i) { hk[i] = f2h(0.8f * randn() + (i % D == 7 ? 9.f : 0.f)); hv[i] = f2h(randn()); }
  for (int i = 0; i < HQ * D; ++i) hq[i] = f2h(randn());
  CUdeviceptr dk, dv, dq, dout;
  CK(cuMemAlloc_v2(&dk, kv_elems * 2)); CK(cuMemAlloc_v2(&dv, kv_elems * 2));
  CK(cuMemAlloc_v2(&dq, (size_t)HQ * D * 2)); CK(cuMemAlloc_v2(&dout, (size_t)HQ * D * 2));
  /* upload through a mapped host bounce buffer (cuda_min.h keeps the API surface tiny) */
  void* bounce; CUdeviceptr bd;
  CK(cuMemHostAlloc(&bounce, kv_elems * 2, CU_MEMHOSTALLOC_DEVICEMAP));
  CK(cuMemHostGetDevicePointer_v2(&bd, bounce, 0));
  memcpy(bounce, hk, kv_elems * 2); CK(cuMemcpyAsync(dk, bd, kv_elems * 2, NULL)); CK(cuCtxSynchronize());
  memcpy(bounce, hv, kv_elems * 2); CK(cuMemcpyAsync(dv, bd, kv_elems * 2, NULL)); CK(cuCtxSynchronize());
  memcpy(bounce, hq, (size_t)HQ * D * 2); CK(cuMemcpyAsync(dq, bd, (size_t)HQ * D * 2, NULL)); CK(cuCtxSynchronize());

  if (abf_append_kv(c, 0, (void*)dk, (void*)dv, N, (long long)N * D, D, NULL)) { printf("%s\n", abf_last_error()); return 1; }
  if (abf_decode_attention(c, 0, (void*)dq, (void*)dout, NULL)) { printf("%s\n", abf_last_error()); return 1; }
  CK(cuCtxSynchronize());
  uint16_t* ho = malloc((size_t)HQ * D * 2);
  CK(cuMemcpyDtoH_v2(ho, dout, (size_t)HQ * D * 2));

  /* exact reference for q head 0 (kv head 0) */
  double cos_sum = 0;
  for (int j = 0; j < HQ; j += 9) {
    const int h = j / G;
    double* s = malloc(sizeof(double) * N), mx = -1e300, l = 0, o[128] = {0}, dot = 0, na = 0, nb = 0;
    for (int t = 0; t < N; ++t) {
      double a = 0;
      for (int d = 0; d < D; ++d) a += h2f(hq[j * D + d]) * h2f(hk[((size_t)h * N + t) * D + d]);
      s[t] = a / sqrt((double)D); if (s[t] > mx) mx = s[t];
    }
    for (int t = 0; t < N; ++t) { double w = exp(s[t] - mx); l += w;
      for (int d = 0; d < D; ++d) o[d] += w * h2f(hv[((size_t)h * N + t) * D + d]); }
    for (int d = 0; d < D; ++d) { double x = o[d] / l, y = h2f(ho[j * D + d]); dot += x * y; na += x * x; nb += y * y; }
    printf("q head %2d: CosSim vs exact = %.5f\n", j, dot / sqrt(na * nb));
    cos_sum += dot / sqrt(na * nb);
    free(s);
  }
  abf_stats st; abf_cache_stats(c, 0, &st);
  printf("layer0: tokens=%lld pages=%d tail=%d ctas/head=%d vram_pages=%lld ddr5_pages=%lld\n", st.tokens,
         st.num_pages, st.tail_len, st.ctas_per_head, st.vram_pages, st.host_pages);
  abf_cache_destroy(c);
  return cos_sum / 4 > 0.99 ? 0 : 2;
}
