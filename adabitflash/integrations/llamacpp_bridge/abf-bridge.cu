// AdaBitFlash <-> ggml-cuda bridge (experimental, single-sequence).
//
// Drop-in for llama.cpp: copied into ggml/src/ggml-cuda/ by apply_patch.sh, which also inserts
//     if (ggml_cuda_abf_try_flash_attn_ext(ctx, dst)) return;
// at the top of ggml_cuda_flash_attn_ext(). Enabled only with ABF_LLAMA=1.
//
// Every GGML_OP_FLASH_ATTN_EXT call ingests the ubatch's freshly written K/V cells (F16 KV
// cache, one stream, cells filled in order) into a per-layer AdaBitFlash cache. Decode steps
// (one query token) with at least ABF_LLAMA_MIN_CTX cached tokens are answered by
// abf_decode_attention; everything else (prefill, short contexts, unsupported shapes) falls
// back to the native kernels. libadabitflash.so is dlopen()ed (ABF_LIB or default name), so
// llama.cpp has no link-time dependency on it.
//
// Environment:
//   ABF_LLAMA=1               enable
//   ABF_LIB=/path/libadabitflash.so
//   ABF_LLAMA_BITS=6|4        K/V bit-width (default 6)
//   ABF_LLAMA_MIN_CTX=2048    use the bit-plane decode from this context length on
//   ABF_LLAMA_MAX_SEQ=131072  per-layer capacity
//   ABF_LLAMA_EXACT_LAYERS=0,4  layers that always use the native (exact) kernels
// CUDA graphs are disabled automatically (the bridge does host-side bookkeeping per call).
#include "common.cuh"
#include "abf-bridge.cuh"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "adabitflash.h"

namespace {

struct AbfApi {
  void (*config_init)(abf_config*) = nullptr;
  int (*create)(const abf_config*, abf_cache**) = nullptr;
  int (*append)(abf_cache*, int, const void*, const void*, int, long long, long long, void*) = nullptr;
  int (*decode)(abf_cache*, int, const void*, long long, void*, int, void*) = nullptr;
  int (*reset)(abf_cache*) = nullptr;
  void (*destroy)(abf_cache*) = nullptr;
  const char* (*last_error)(void) = nullptr;
  int (*abi_version)(void) = nullptr;
};

struct LayerState {
  abf_cache* cache = nullptr;
  long long ingested = 0;
};

struct Bridge {
  bool enabled = false, broken = false;
  AbfApi api;
  int bits = 6, min_ctx = 2048, max_seq = 131072;
  std::set<int> exact_layers;
  std::unordered_map<const void*, int> layer_of;  // K cache base address -> layer id
  std::vector<LayerState> layers;
  half* qbuf = nullptr;
  size_t qcap = 0;
  long long decodes = 0, fallbacks = 0;

  Bridge() {
    const char* e = getenv("ABF_LLAMA");
    enabled = e && atoi(e) != 0;
    if (!enabled) return;
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    if (const char* b = getenv("ABF_LLAMA_BITS")) bits = atoi(b);
    if (const char* m = getenv("ABF_LLAMA_MIN_CTX")) min_ctx = atoi(m);
    if (const char* m = getenv("ABF_LLAMA_MAX_SEQ")) max_seq = atoi(m);
    if (const char* x = getenv("ABF_LLAMA_EXACT_LAYERS")) {
      std::string s(x);
      size_t pos = 0;
      while (pos < s.size()) {
        size_t nx = s.find(',', pos);
        exact_layers.insert(atoi(s.substr(pos, nx - pos).c_str()));
        if (nx == std::string::npos) break;
        pos = nx + 1;
      }
    }
    const char* path = getenv("ABF_LIB");
    void* h = dlopen(path ? path : "libadabitflash.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      fprintf(stderr, "[abf] dlopen failed (%s); bridge disabled\n", dlerror());
      enabled = false;
      return;
    }
    api.config_init = (decltype(api.config_init))dlsym(h, "abf_config_init");
    api.create = (decltype(api.create))dlsym(h, "abf_cache_create_ex");
    api.append = (decltype(api.append))dlsym(h, "abf_append_kv");
    api.decode = (decltype(api.decode))dlsym(h, "abf_decode_attention_ex");
    api.reset = (decltype(api.reset))dlsym(h, "abf_cache_reset");
    api.destroy = (decltype(api.destroy))dlsym(h, "abf_cache_destroy");
    api.last_error = (decltype(api.last_error))dlsym(h, "abf_last_error");
    api.abi_version = (decltype(api.abi_version))dlsym(h, "abf_abi_version");
    if (!api.abi_version || api.abi_version() != ADABITFLASH_ABI_VERSION) {
      fprintf(stderr, "[abf] libadabitflash ABI %d != bridge ABI %d (re-run apply_patch.sh and rebuild); bridge disabled\n",
              api.abi_version ? api.abi_version() : -1, ADABITFLASH_ABI_VERSION);
      enabled = false;
      return;
    }
    if (!api.config_init || !api.create || !api.append || !api.decode || !api.reset || !api.last_error) {
      fprintf(stderr, "[abf] libadabitflash.so lacks the expected C ABI; bridge disabled\n");
      enabled = false;
      return;
    }
    fprintf(stderr, "[abf] AdaBitFlash bridge on: %d-bit, decode from %d tokens, max_seq %d\n", bits, min_ctx,
            max_seq);
  }

  ~Bridge() {
    if (enabled && (decodes || fallbacks))
      fprintf(stderr, "[abf] bit-plane decodes: %lld, native fallbacks: %lld\n", decodes, fallbacks);
  }
};

Bridge& bridge() {
  static Bridge b;
  return b;
}

__global__ void abf_q_to_f16(const char* q, half* out, int D, long long nb_head) {
  const int j = blockIdx.x;
  for (int d = threadIdx.x; d < D; d += blockDim.x)
    out[(size_t)j * D + d] = __float2half(reinterpret_cast<const float*>(q + j * nb_head)[d]);
}

// The variable must be constructed at load time so GGML_CUDA_DISABLE_GRAPHS is set before
// the CUDA backend reads it.
struct EarlyInit {
  EarlyInit() { bridge(); }
} early_init;

}  // namespace

bool ggml_cuda_abf_try_flash_attn_ext(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
  Bridge& B = bridge();
  if (!B.enabled || B.broken) return false;
  const ggml_tensor* Q = dst->src[0];
  const ggml_tensor* K = dst->src[1];
  const ggml_tensor* V = dst->src[2];
  float scale, max_bias, softcap;
  memcpy(&scale, (const float*)dst->op_params + 0, sizeof(float));
  memcpy(&max_bias, (const float*)dst->op_params + 1, sizeof(float));
  memcpy(&softcap, (const float*)dst->op_params + 2, sizeof(float));
  const int D = (int)Q->ne[0], n_q = (int)Q->ne[1], Hq = (int)Q->ne[2], H = (int)K->ne[2];
  const bool ok = Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
                  dst->type == GGML_TYPE_F32 && !dst->src[4] && !dst->src[5] && max_bias == 0.0f && softcap == 0.0f &&
                  Q->ne[3] == 1 && K->ne[3] == 1 && (D == 64 || D == 128) && V->ne[0] == D && K->ne[0] == D &&
                  Hq % H == 0 && Hq / H <= 8 && K->nb[0] == 2 && V->nb[0] == 2 && K->nb[1] == V->nb[1] &&
                  K->nb[2] == V->nb[2];
  if (!ok) return false;

  // per-layer state
  auto it = B.layer_of.find(K->data);
  int layer;
  if (it == B.layer_of.end()) {
    layer = (int)B.layers.size();
    B.layer_of[K->data] = layer;
    B.layers.emplace_back();
  } else {
    layer = it->second;
  }
  if (B.exact_layers.count(layer)) return false;
  LayerState& L = B.layers[layer];
  if (!L.cache) {
    abf_config cfg;
    B.api.config_init(&cfg);
    cfg.num_layers = 1;
    cfg.num_q_heads = Hq;
    cfg.num_kv_heads = H;
    cfg.head_dim = D;
    cfg.max_seq = B.max_seq;
    cfg.default_bits = B.bits;
    cfg.act_dtype = ABF_DTYPE_F16;
    cfg.softmax_scale = scale;
    if (B.api.create(&cfg, &L.cache) != ABF_OK) {
      fprintf(stderr, "[abf] cache creation failed: %s; bridge disabled\n", B.api.last_error());
      B.broken = true;
      return false;
    }
  }
  cudaStream_t stream = ctx.stream();
  const long long n_kv = K->ne[1];
  if (L.ingested + n_q > n_kv) {  // KV cells were cleared/reused (new prompt): start over
    B.api.reset(L.cache);
    L.ingested = 0;
  }
  if (L.ingested + n_q > B.max_seq) {
    B.broken = true;
    fprintf(stderr, "[abf] context exceeds ABF_LLAMA_MAX_SEQ; bridge disabled\n");
    return false;
  }
  // ingest the ubatch's freshly written cells [ingested, ingested + n_q)
  const char* kb = (const char*)K->data + L.ingested * K->nb[1];
  const char* vb = (const char*)V->data + L.ingested * V->nb[1];
  if (B.api.append(L.cache, 0, kb, vb, n_q, (long long)(K->nb[2] / 2), (long long)(K->nb[1] / 2), stream) != ABF_OK) {
    fprintf(stderr, "[abf] append failed: %s; bridge disabled\n", B.api.last_error());
    B.broken = true;
    return false;
  }
  L.ingested += n_q;
  if (n_q != 1 || L.ingested < B.min_ctx) {
    ++B.fallbacks;
    return false;
  }
  // decode: Q (f32, [D, 1, Hq]) -> f16 scratch, result straight into dst ([D, Hq, 1] f32)
  if (B.qcap < (size_t)Hq * D) {
    if (B.qbuf) CUDA_CHECK(cudaFree(B.qbuf));
    CUDA_CHECK(cudaMalloc(&B.qbuf, (size_t)Hq * D * sizeof(half)));
    B.qcap = (size_t)Hq * D;
  }
  abf_q_to_f16<<<Hq, 128, 0, stream>>>((const char*)Q->data, B.qbuf, D, (long long)Q->nb[2]);
  if (B.api.decode(L.cache, 0, B.qbuf, D, dst->data, ABF_DTYPE_F32, stream) != ABF_OK) {
    fprintf(stderr, "[abf] decode failed: %s; bridge disabled\n", B.api.last_error());
    B.broken = true;
    return false;
  }
  ++B.decodes;
  return true;
}
