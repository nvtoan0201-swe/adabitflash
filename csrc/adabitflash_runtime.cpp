// AdaBitFlash runtime: PTX loader, 4-tier paged KV cache manager and launchers.
// Depends only on libcuda.so (Driver API); kernels are embedded PTX (JIT-cached
// by the driver), targeting compute_80+.
#include "adabitflash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "abf_params.h"
#include "cuda_min.h"

extern "C" const char* abf_ptx_encode_q_kv;
extern "C" const char* abf_ptx_decode_v4_4bit;
extern "C" const char* abf_ptx_decode_v45_6bit;
extern "C" const char* abf_ptx_prefill_b1;

namespace {

thread_local std::string g_err;

int fail(int code, const std::string& msg) {
  g_err = msg;
  return code;
}

struct CuError {
  CUresult rc;  // CUDA driver code, or one of the kErr* values below
  std::string what;
};
// Internal (non-CUDA) failure codes; negative so they never collide with CUresult values.
constexpr CUresult kErrUser = -1001;      // invalid configuration / capacity exceeded
constexpr CUresult kErrHostBudget = -1002;  // DDR5 zero-copy budget exhausted
constexpr CUresult kCudaOutOfMemory = 2;    // CUDA_ERROR_OUT_OF_MEMORY

void ck(CUresult rc, const char* what) {
  if (rc != CUDA_SUCCESS) throw CuError{rc, what};
}

std::string cu_msg(const CuError& e) {
  const char* s = nullptr;
  cuGetErrorString(e.rc, &s);
  char buf[512];
  std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) in %s", e.rc, s ? s : "?", e.what.c_str());
  return buf;
}

constexpr long long kMB = 1024LL * 1024LL;

// K planes: one 128-bit column per token (D=128) or per token pair (D=64); V planes: [B][D][128 bits]
int kp0_bytes(int D) { return D == 64 ? 1024 : 2048; }

// ---------------------------------------------------------------------------
// Page pool: fixed-size slots (one slot = one page for all KV heads of a layer),
// carved from VRAM chunks while the VRAM budget allows, else from pinned,
// device-mapped DDR5 chunks (zero-copy).
// ---------------------------------------------------------------------------
struct Pool {
  size_t slot_bytes = 0;
  size_t chunk_slots = 16;
  std::vector<CUdeviceptr> vram_chunks;
  std::vector<void*> host_chunks;
  std::vector<CUdeviceptr> free_vram, free_host;
  std::deque<std::pair<int, int>> vram_fifo;  // (layer, page) in seal order, demotion candidates
};

struct Layer {
  int bits = 6;
  CUdeviceptr kp0s = 0, kd16 = 0, vd16 = 0, rpage = 0, blk_table = 0, state = 0, kmean = 0, tail_k = 0, tail_v = 0;
  CUdeviceptr tail_k2 = 0, tail_v2 = 0;  // ping-pong buffers for sliding the exact window
  int num_pages = 0, tail_len = 0;
  bool kmean_set = false;
  std::vector<CUdeviceptr> page_ptr[2];   // [part: 0 = K planes, 1 = V planes][page]
  std::vector<uint8_t> page_host[2];
  long long decodes = 0;
  bool dense_mode = false;   // auto-fallback state
};

struct DecodeCfg {
  CUfunction fn = nullptr;
  int nc = 1;      // CTAs per head
  int heads = 1;   // heads per cooperative launch
};

}  // namespace

struct abf_cache {
  abf_config cfg{};
  std::vector<int> layer_bits;
  CUcontext ctx = nullptr;
  int sm_count = 0;
  size_t persist_l2 = 0;
  int H = 0, Hq = 0, G = 0, D = 0, T = 1, P_max = 0, tail_cap = ABF_PAGE;
  int in_bf16 = 0;
  float scale = 0.f;

  CUmodule m_enc = nullptr, m_dec4 = nullptr, m_dec6 = nullptr, m_pf = nullptr;
  CUfunction f_seal[2] = {}, f_kmean = nullptr, f_copy = nullptr, f_upd = nullptr, f_prefetch = nullptr;
  CUfunction f_rotate = nullptr, f_unrotate = nullptr, f_prefill[2] = {};
  DecodeCfg dec[2];  // [bits==6]

  std::vector<Layer> layers;
  Pool pools[2][2];  // [bits==6][part]
  long long vram_budget = 0, host_budget = 0, vram_pool_bytes = 0, host_pool_bytes = 0, fixed_bytes = 0;
  long long vram_exempt_bytes = 0;  // K planes pinned to VRAM by kv_split_tier (outside vram_budget)
  bool vram_exhausted = false;
  long long demotions = 0;

  // shared workspace (one decode/prefill in flight per cache)
  CUdeviceptr signs = 0, bmax = 0, ws = 0, act_list = 0, part_o = 0, part_m = 0, part_l = 0;
  uint32_t* stats_host = nullptr;   // [layers][H], pinned + mapped: readable without a sync
  CUdeviceptr stats_dev = 0;
  int nc_max = 1;
  CUdeviceptr pf_q = 0, pf_out = 0, pf_tk = 0, pf_tv = 0, pf_ck = 0, pf_cv = 0;
  int pf_cap = 0;
  std::vector<CUdeviceptr> allocs;  // fixed VRAM allocations
};

namespace {

void ensure_ctx(abf_cache* c) {
  CUcontext cur = nullptr;
  cuCtxGetCurrent(&cur);
  if (cur != c->ctx) ck(cuCtxSetCurrent(c->ctx), "cuCtxSetCurrent");
}

CUdeviceptr dalloc(abf_cache* c, size_t bytes) {
  CUdeviceptr p = 0;
  ck(cuMemAlloc_v2(&p, std::max<size_t>(bytes, 256)), "cuMemAlloc(fixed)");
  ck(cuMemsetD8_v2(p, 0, std::max<size_t>(bytes, 256)), "cuMemset(fixed)");
  c->allocs.push_back(p);
  c->fixed_bytes += (long long)bytes;
  return p;
}

CUmodule load_module(const char* ptx) {
  CUmodule m = nullptr;
  static char log[16384];
  log[0] = 0;
  int opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void* vals[2] = {log, (void*)(size_t)sizeof(log)};
  CUresult rc = cuModuleLoadDataEx(&m, ptx, 2, opts, vals);
  if (rc != CUDA_SUCCESS) throw CuError{rc, std::string("PTX JIT: ") + log};
  return m;
}

CUfunction get_fn(CUmodule m, const std::string& name) {
  CUfunction f = nullptr;
  ck(cuModuleGetFunction(&f, m, name.c_str()), name.c_str());
  cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
  return f;
}

void launch(CUfunction f, unsigned gx, unsigned gy, unsigned bx, void* params, CUstream s, bool coop = false) {
  void* args[1] = {params};
  if (coop)
    ck(cuLaunchCooperativeKernel(f, gx, gy, 1, bx, 1, 1, 0, s, args), "cuLaunchCooperativeKernel");
  else
    ck(cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, s, args, nullptr), "cuLaunchKernel");
}

void launch3(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void* params, CUstream s) {
  void* args[1] = {params};
  ck(cuLaunchKernel(f, gx, gy, gz, bx, 1, 1, 0, s, args, nullptr), "cuLaunchKernel");
}

// ---------------------------------------------------------------------------
// Pool management
// ---------------------------------------------------------------------------
// `exempt`: the allocation ignores vram_budget (K planes with kv_split_tier) but still keeps the headroom.
bool grow_vram(abf_cache* c, Pool& pool, bool exempt = false) {
  if (c->vram_exhausted && !exempt) return false;
  const long long bytes = (long long)(pool.slot_bytes * pool.chunk_slots);
  if (!exempt && c->vram_pool_bytes + bytes > c->vram_budget) {
    c->vram_exhausted = true;
    return false;
  }
  // Auto-tiering: re-measure free VRAM at every growth step so activations allocated after
  // cache creation (framework caching allocators, logits, ...) keep their headroom.
  size_t free_b = 0, total_b = 0;
  if (c->cfg.vram_headroom_dynamic &&
      (cuMemGetInfo_v2(&free_b, &total_b) != CUDA_SUCCESS || (long long)free_b - bytes < c->cfg.vram_headroom_mb * kMB))
    return false;  // not sticky: memory may be released later
  CUdeviceptr p = 0;
  if (cuMemAlloc_v2(&p, (size_t)bytes) != CUDA_SUCCESS) {
    if (!exempt) c->vram_exhausted = true;
    return false;
  }
  pool.vram_chunks.push_back(p);
  if (!exempt) c->vram_pool_bytes += bytes;
  else c->vram_exempt_bytes += bytes;
  for (size_t i = pool.chunk_slots; i-- > 0;) pool.free_vram.push_back(p + i * pool.slot_bytes);
  return true;
}

void grow_host(abf_cache* c, Pool& pool) {
  const long long bytes = (long long)(pool.slot_bytes * pool.chunk_slots);
  if (c->host_pool_bytes + bytes > c->host_budget) throw CuError{kErrHostBudget, "DDR5 zero-copy budget exhausted"};
  void* h = nullptr;
  ck(cuMemHostAlloc(&h, (size_t)bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE), "cuMemHostAlloc");
  CUdeviceptr d = 0;
  ck(cuMemHostGetDevicePointer_v2(&d, h, 0), "cuMemHostGetDevicePointer");
  pool.host_chunks.push_back(h);
  c->host_pool_bytes += bytes;
  for (size_t i = pool.chunk_slots; i-- > 0;) pool.free_host.push_back(d + i * pool.slot_bytes);
}

CUdeviceptr take_host(abf_cache* c, Pool& pool) {
  if (pool.free_host.empty()) grow_host(c, pool);
  CUdeviceptr p = pool.free_host.back();
  pool.free_host.pop_back();
  return p;
}

void flush_ptr_updates(abf_cache* c, int layer, std::vector<std::pair<int, CUdeviceptr>>& upd, CUstream s) {
  size_t i = 0;
  while (i < upd.size()) {
    AbfPtrUpdateParams p{};
    p.blk_table = reinterpret_cast<unsigned long long*>(c->layers[layer].blk_table);
    p.n = 0;
    for (; i < upd.size() && p.n < ABF_MAX_SEAL; ++i, ++p.n) {
      p.idx[p.n] = upd[i].first;
      p.val[p.n] = upd[i].second;
    }
    launch(c->f_upd, 1, 1, 64, &p, s);
  }
  upd.clear();
}

// Returns a slot for part (0 = K planes, 1 = V planes) of (layer, page). May demote the oldest
// hot page of the same part to DDR5.
CUdeviceptr alloc_page(abf_cache* c, int layer, int pg, int part, CUstream s, bool& on_host) {
  Layer& L = c->layers[layer];
  Pool& pool = c->pools[L.bits == 6][part];
  const bool exempt = part == 0 && c->cfg.kv_split_tier;
  if (pool.free_vram.empty()) grow_vram(c, pool, exempt);
  if (!pool.free_vram.empty()) {
    CUdeviceptr p = pool.free_vram.back();
    pool.free_vram.pop_back();
    on_host = false;
    if (pg != 0) pool.vram_fifo.emplace_back(layer, pg);
    return p;
  }
  if (c->cfg.tier_policy == ABF_TIER_RECENT_HOT) {
    while (!pool.vram_fifo.empty()) {
      auto [ol, opg] = pool.vram_fifo.front();
      pool.vram_fifo.pop_front();
      Layer& O = c->layers[ol];
      if (opg >= O.num_pages || O.page_host[part][opg]) continue;  // stale (reset/demoted)
      CUdeviceptr victim = O.page_ptr[part][opg];
      CUdeviceptr dst = take_host(c, pool);
      ck(cuMemcpyAsync(dst, victim, pool.slot_bytes, s), "demote copy");
      O.page_ptr[part][opg] = dst;
      O.page_host[part][opg] = 1;
      std::vector<std::pair<int, CUdeviceptr>> upd{{2 * opg + part, dst}};
      flush_ptr_updates(c, ol, upd, s);
      ++c->demotions;
      on_host = false;
      if (pg != 0) pool.vram_fifo.emplace_back(layer, pg);
      return victim;
    }
  }
  on_host = true;
  return take_host(c, pool);
}

// ---------------------------------------------------------------------------
// Append / seal
// ---------------------------------------------------------------------------
void compute_kmean(abf_cache* c, Layer& L, CUdeviceptr k, long long hs, long long ts, int n, CUstream s) {
  AbfKMeanParams p{};
  p.k = reinterpret_cast<const void*>(k);
  p.head_stride = hs;
  p.tok_stride = ts;
  p.kmean = reinterpret_cast<float*>(L.kmean);
  p.n = n;
  p.H = c->H;
  p.in_bf16 = c->in_bf16;
  launch(c->f_kmean, c->H, 1, 256, &p, s);
  L.kmean_set = true;
}

// Seal n_pages consecutive full pages from a strided source.
void seal(abf_cache* c, int layer, CUdeviceptr k, CUdeviceptr v, long long hs, long long ts, int n_pages,
          int tail_after, CUstream s) {
  Layer& L = c->layers[layer];
  if (L.num_pages + n_pages > c->P_max) throw CuError{kErrUser, "max_seq capacity exceeded"};
  int done = 0;
  while (done < n_pages) {
    const int np = std::min(ABF_MAX_SEAL, n_pages - done);
    AbfSealParams p{};
    for (int j = 0; j < np; ++j) {
      const int pg = L.num_pages + j;
      for (int part = 0; part < 2; ++part) {  // K planes first: they get VRAM priority
        bool host = false;
        CUdeviceptr slot = alloc_page(c, layer, pg, part, s, host);
        L.page_ptr[part][pg] = slot;
        L.page_host[part][pg] = host ? 1 : 0;
        p.blk_ptr[2 * j + part] = slot;
      }
    }
    const long long off = (long long)done * ABF_PAGE * ts * 2;  // bytes (16-bit elements)
    p.k = reinterpret_cast<const void*>(k + off);
    p.v = reinterpret_cast<const void*>(v + off);
    p.head_stride = hs;
    p.tok_stride = ts;
    p.signs = reinterpret_cast<const float*>(c->signs);
    p.kmean = reinterpret_cast<const float*>(L.kmean);
    p.kp0s = reinterpret_cast<void*>(L.kp0s);
    p.kd16 = reinterpret_cast<uint16_t*>(L.kd16);
    p.vd16 = reinterpret_cast<uint16_t*>(L.vd16);
    p.rpage = reinterpret_cast<float*>(L.rpage);
    p.blk_table = reinterpret_cast<unsigned long long*>(L.blk_table);
    p.state = reinterpret_cast<uint32_t*>(L.state);
    p.n_pages = np;
    p.page0 = L.num_pages;
    p.H = c->H;
    p.P_max = c->P_max;
    p.in_bf16 = c->in_bf16;
    p.set_state = 1;
    p.tail_after = tail_after;
    launch3(c->f_seal[L.bits == 6], np, c->H, 2 * (c->D == 64 ? 2 : 4), 256, &p, s);
    L.num_pages += np;
    done += np;
  }
}

void copy_tail(abf_cache* c, Layer& L, CUdeviceptr k, CUdeviceptr v, long long hs, long long ts, int n,
               CUstream s) {
  AbfCopyParams p{};
  p.k = reinterpret_cast<const void*>(k);
  p.v = reinterpret_cast<const void*>(v);
  p.head_stride = hs;
  p.tok_stride = ts;
  p.tail_k = reinterpret_cast<void*>(L.tail_k);
  p.tail_v = reinterpret_cast<void*>(L.tail_v);
  p.state = reinterpret_cast<uint32_t*>(L.state);
  p.n = n;
  p.H = c->H;
  p.pos = L.tail_len;
  p.D = c->D;
  p.new_tail_len = L.tail_len + n;
  p.tail_cap = c->tail_cap;
  launch(c->f_copy, n, c->H, 64, &p, s);
  L.tail_len += n;
}

int check_layer(abf_cache* c, int layer) {
  if (!c) return fail(ABF_ERR_ARG, "null cache");
  if (layer < 0 || layer >= (int)c->layers.size()) return fail(ABF_ERR_ARG, "layer out of range");
  return ABF_OK;
}

}  // namespace

// ===========================================================================
// C ABI
// ===========================================================================
extern "C" {

const char* abf_last_error(void) { return g_err.c_str(); }

size_t abf_param_struct_size(int which) {
  switch (which) {
    case 0: return sizeof(AbfDecodeParams);
    case 1: return sizeof(AbfSealParams);
    case 2: return sizeof(AbfPrefillParams);
    case 3: return sizeof(abf_config);
    case 4: return sizeof(abf_stats);
    default: return 0;
  }
}

int abf_abi_version(void) { return ADABITFLASH_ABI_VERSION; }

void abf_config_init(abf_config* cfg) {
  std::memset(cfg, 0, sizeof(*cfg));
  cfg->default_bits = 6;
  cfg->act_dtype = ABF_DTYPE_F16;
  cfg->vram_budget_mb = -1;
  cfg->vram_headroom_mb = 512;
  cfg->host_budget_mb = 12288;
  cfg->tau = 8.0f;
  cfg->z_sigma = 4.0f;
  cfg->tier_policy = ABF_TIER_RECENT_HOT;
  cfg->pin_l2 = 1;
  cfg->tail_pages = 1;
  cfg->auto_dense_ratio = 0.9f;
  cfg->vram_headroom_dynamic = 1;
  cfg->kv_split_tier = 0;
}

int abf_cache_create_ex(const abf_config* cfg, abf_cache** out) {
  if (!cfg || !out) return fail(ABF_ERR_ARG, "null argument");
  const int D = cfg->head_dim;
  if (D != 64 && D != 128) return fail(ABF_ERR_ARG, "head_dim must be 64 or 128");
  if (cfg->num_kv_heads <= 0 || cfg->num_q_heads <= 0 || cfg->num_q_heads % cfg->num_kv_heads)
    return fail(ABF_ERR_ARG, "num_q_heads must be a positive multiple of num_kv_heads");
  const int G = cfg->num_q_heads / cfg->num_kv_heads;
  if (G > ABF_MAX_G) return fail(ABF_ERR_ARG, "GQA group size > 8 not supported");
  if (cfg->num_layers <= 0 || cfg->max_seq <= 0) return fail(ABF_ERR_ARG, "bad num_layers/max_seq");
  if (cfg->act_dtype != ABF_DTYPE_F16 && cfg->act_dtype != ABF_DTYPE_BF16)
    return fail(ABF_ERR_ARG, "act_dtype must be f16 or bf16");

  abf_cache* c = new abf_cache();
  try {
    c->cfg = *cfg;
    c->H = cfg->num_kv_heads;
    c->Hq = cfg->num_q_heads;
    c->G = G;
    c->D = D;
    c->T = G <= 4 ? 1 : 2;
    c->P_max = (cfg->max_seq + ABF_PAGE - 1) / ABF_PAGE + 1;
    c->in_bf16 = cfg->act_dtype == ABF_DTYPE_BF16;
    c->scale = cfg->softmax_scale > 0.f ? cfg->softmax_scale : 1.0f / std::sqrt((float)D);
    if (cfg->tail_pages < 1 || cfg->tail_pages > 64) throw CuError{kErrUser, "tail_pages must be in [1, 64]"};
    c->tail_cap = cfg->tail_pages * ABF_PAGE;
    c->layer_bits.resize(cfg->num_layers);
    for (int l = 0; l < cfg->num_layers; ++l) {
      const int b = cfg->layer_bits ? cfg->layer_bits[l] : cfg->default_bits;
      if (b != 4 && b != 6) throw CuError{kErrUser, "bits must be 4 or 6"};
      c->layer_bits[l] = b;
    }
    c->cfg.layer_bits = nullptr;

    ck(cuInit(0), "cuInit");
    ck(cuCtxGetCurrent(&c->ctx), "cuCtxGetCurrent");
    if (!c->ctx) {
      CUdevice dev0 = 0;
      ck(cuDeviceGet(&dev0, 0), "cuDeviceGet");
      ck(cuDevicePrimaryCtxRetain(&c->ctx, dev0), "cuDevicePrimaryCtxRetain");
      ck(cuCtxSetCurrent(c->ctx), "cuCtxSetCurrent");
    }
    CUdevice dev = 0;
    ck(cuCtxGetDevice(&dev), "cuCtxGetDevice");
    int major = 0, minor = 0, coop = 0, persist = 0;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&coop, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev);
    cuDeviceGetAttribute(&c->sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cuDeviceGetAttribute(&persist, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev);
    if (major < 8) throw CuError{kErrUser, "compute capability >= 8.0 required"};
    if (!coop) throw CuError{kErrUser, "device lacks cooperative launch"};
    c->persist_l2 = (size_t)persist;
    if (persist > 0) cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, (size_t)persist);

    // kernels
    c->m_enc = load_module(abf_ptx_encode_q_kv);
    c->m_pf = load_module(abf_ptx_prefill_b1);
    const std::string ds = std::to_string(D);
    c->f_seal[0] = get_fn(c->m_enc, "abf_seal_b4_d" + ds);
    c->f_seal[1] = get_fn(c->m_enc, "abf_seal_b6_d" + ds);
    c->f_kmean = get_fn(c->m_enc, "abf_kmean_d" + ds);
    c->f_copy = get_fn(c->m_enc, "abf_copy_tokens");
    c->f_upd = get_fn(c->m_enc, "abf_update_ptrs");
    c->f_prefetch = get_fn(c->m_enc, "abf_l2_prefetch");
    c->f_rotate = get_fn(c->m_enc, "abf_rotate_d" + ds);
    c->f_unrotate = get_fn(c->m_enc, "abf_unrotate_d" + ds);
    c->f_prefill[0] = get_fn(c->m_pf, "abf_prefill_b4_d" + ds);
    c->f_prefill[1] = get_fn(c->m_pf, "abf_prefill_b6_d" + ds);
    bool need[2] = {false, false};
    for (int b : c->layer_bits) need[b == 6] = true;
    for (int i = 0; i < 2; ++i) {
      if (!need[i]) continue;
      CUmodule& m = i ? c->m_dec6 : c->m_dec4;
      m = load_module(i ? abf_ptx_decode_v45_6bit : abf_ptx_decode_v4_4bit);
      DecodeCfg& d = c->dec[i];
      d.fn = get_fn(m, std::string("abf_decode_b") + (i ? "6" : "4") + "_d" + ds + "_t" + std::to_string(c->T));
      int occ = 0;
      ck(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, d.fn, 128, 0), "occupancy");
      const int total = std::max(1, occ * c->sm_count);
      d.nc = std::max(1, std::min(127, total / c->H));  // decode merges at most 128 splits
      d.heads = std::min(c->H, total / d.nc);
      c->nc_max = std::max(c->nc_max, d.nc);
    }

    // per-layer metadata
    const size_t H = c->H, P = c->P_max;
    c->layers.resize(cfg->num_layers);
    for (int l = 0; l < cfg->num_layers; ++l) {
      Layer& L = c->layers[l];
      L.bits = c->layer_bits[l];
      L.kp0s = dalloc(c, P * H * kp0_bytes(D));
      L.kd16 = dalloc(c, H * P * ABF_PAGE * 2);
      L.vd16 = dalloc(c, H * P * ABF_PAGE * 2);
      L.rpage = dalloc(c, H * P * 4);
      L.blk_table = dalloc(c, P * 16);
      L.state = dalloc(c, 16);
      L.kmean = dalloc(c, H * D * 4);
      L.tail_k = dalloc(c, H * c->tail_cap * D * 2);
      L.tail_v = dalloc(c, H * c->tail_cap * D * 2);
      if (c->tail_cap > ABF_PAGE) {
        L.tail_k2 = dalloc(c, H * c->tail_cap * D * 2);
        L.tail_v2 = dalloc(c, H * c->tail_cap * D * 2);
      }
      for (int part = 0; part < 2; ++part) {
        L.page_ptr[part].assign(P, 0);
        L.page_host[part].assign(P, 0);
      }
    }
    // signs (+-1), deterministic, shared by all layers
    {
      std::vector<float> sg(D);
      unsigned long long x = 0x9E3779B97F4A7C15ull;
      for (int d = 0; d < D; ++d) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        sg[d] = (x >> 11) & 1 ? 1.f : -1.f;
      }
      c->signs = dalloc(c, D * 4);
      // upload via a mapped host bounce (avoid pageable copies)
      void* h = nullptr;
      CUdeviceptr hd = 0;
      ck(cuMemHostAlloc(&h, D * 4, CU_MEMHOSTALLOC_DEVICEMAP), "hostAlloc(signs)");
      std::memcpy(h, sg.data(), D * 4);
      ck(cuMemHostGetDevicePointer_v2(&hd, h, 0), "hostDevPtr(signs)");
      ck(cuMemcpyAsync(c->signs, hd, D * 4, nullptr), "copy signs");
      ck(cuCtxSynchronize(), "sync");
      cuMemFreeHost(h);
    }
    // decode workspace
    c->bmax = dalloc(c, H * P * ABF_MAX_G * 4);
    c->ws = dalloc(c, H * ABF_WS_PER_HEAD * 4);
    c->act_list = dalloc(c, H * P * 4);
    c->part_o = dalloc(c, H * (c->nc_max + 1) * ABF_MAX_G * D * 4);
    c->part_m = dalloc(c, H * (c->nc_max + 1) * ABF_MAX_G * 4);
    c->part_l = dalloc(c, H * (c->nc_max + 1) * ABF_MAX_G * 4);
    {
      void* h = nullptr;
      ck(cuMemHostAlloc(&h, (size_t)cfg->num_layers * H * 4, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE),
         "hostAlloc(stats)");
      std::memset(h, 0, (size_t)cfg->num_layers * H * 4);
      c->stats_host = static_cast<uint32_t*>(h);
      ck(cuMemHostGetDevicePointer_v2(&c->stats_dev, h, 0), "hostDevPtr(stats)");
    }
    c->pf_tk = dalloc(c, H * c->tail_cap * D * 2);
    c->pf_tv = dalloc(c, H * c->tail_cap * D * 2);

    // pools + budgets
    for (int i = 0; i < 2; ++i) {
      const int b = i ? 6 : 4;
      c->pools[i][0].slot_bytes = (size_t)b * kp0_bytes(D) * H;   // K planes of one page, all heads
      c->pools[i][1].slot_bytes = (size_t)b * D * 16 * H;          // V planes of one page, all heads
      c->pools[i][0].chunk_slots = c->pools[i][1].chunk_slots = 16;
    }
    size_t free_b = 0, total_b = 0;
    ck(cuMemGetInfo_v2(&free_b, &total_b), "cuMemGetInfo");
    const long long auto_budget = (long long)free_b - cfg->vram_headroom_mb * kMB;
    c->vram_budget = cfg->vram_budget_mb < 0 ? std::max(0LL, auto_budget)
                                             : std::min(cfg->vram_budget_mb * kMB, std::max(0LL, auto_budget));
    c->host_budget = cfg->host_budget_mb * kMB;
  } catch (const CuError& e) {
    abf_cache_destroy(c);
    if (e.rc == kErrUser) return fail(ABF_ERR_ARG, e.what);
    if (e.rc == kCudaOutOfMemory || e.rc == kErrHostBudget)
      return fail(ABF_ERR_OOM, "out of memory while creating the cache: " + (e.rc == kErrHostBudget ? e.what : cu_msg(e)));
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  *out = c;
  return ABF_OK;
}

abf_cache* abf_cache_create(int num_layers, int num_q_heads, int num_kv_heads, int head_dim, int max_seq,
                            int mode_4b_or_6b, long long vram_budget_mb) {
  abf_config cfg;
  abf_config_init(&cfg);
  cfg.num_layers = num_layers;
  cfg.num_q_heads = num_q_heads;
  cfg.num_kv_heads = num_kv_heads;
  cfg.head_dim = head_dim;
  cfg.max_seq = max_seq;
  cfg.default_bits = mode_4b_or_6b;
  cfg.vram_budget_mb = vram_budget_mb;
  abf_cache* c = nullptr;
  return abf_cache_create_ex(&cfg, &c) == ABF_OK ? c : nullptr;
}

int abf_append_kv(abf_cache* c, int layer, const void* k, const void* v, int n, long long hs, long long ts,
                  void* stream) {
  if (int rc = check_layer(c, layer)) return rc;
  if (n <= 0) return ABF_OK;
  CUstream s = static_cast<CUstream>(stream);
  Layer& L = c->layers[layer];
  if ((long long)L.num_pages * ABF_PAGE + L.tail_len + n > (long long)(c->P_max - 1) * ABF_PAGE + c->tail_cap)
    return fail(ABF_ERR_CAPACITY, "append exceeds max_seq");
  try {
    ensure_ctx(c);
    CUdeviceptr kb = reinterpret_cast<CUdeviceptr>(k), vb = reinterpret_cast<CUdeviceptr>(v);
    const long long tok_bytes = ts * 2;
    const int cap = c->tail_cap;
    const long long tail_hs = (long long)cap * c->D, tail_ts = c->D;
    long long off = 0;
    int rem = n;
    while (rem > 0) {
      if (L.tail_len == cap) {
        // Lazy slide: only when a new token needs room, seal the oldest exact page and
        // move the remaining window to the front (ping-pong buffers, no overlap).
        if (!L.kmean_set) compute_kmean(c, L, L.tail_k, tail_hs, tail_ts, cap, s);
        seal(c, layer, L.tail_k, L.tail_v, tail_hs, tail_ts, 1, cap - ABF_PAGE, s);
        if (cap > ABF_PAGE) {
          AbfCopyParams p{};
          p.k = reinterpret_cast<const void*>(L.tail_k + (CUdeviceptr)ABF_PAGE * c->D * 2);
          p.v = reinterpret_cast<const void*>(L.tail_v + (CUdeviceptr)ABF_PAGE * c->D * 2);
          p.head_stride = tail_hs;
          p.tok_stride = tail_ts;
          p.tail_k = reinterpret_cast<void*>(L.tail_k2);
          p.tail_v = reinterpret_cast<void*>(L.tail_v2);
          p.state = reinterpret_cast<uint32_t*>(L.state);
          p.n = cap - ABF_PAGE;
          p.H = c->H;
          p.pos = 0;
          p.D = c->D;
          p.new_tail_len = cap - ABF_PAGE;
          p.tail_cap = cap;
          launch(c->f_copy, p.n, c->H, 64, &p, s);
          std::swap(L.tail_k, L.tail_k2);
          std::swap(L.tail_v, L.tail_v2);
        }
        L.tail_len = cap - ABF_PAGE;
      }
      if (L.tail_len == 0 && rem > cap) {
        // bulk prefill: seal straight from the source, leaving (cap-127 .. cap) tokens for the window
        const int full = (rem - cap + ABF_PAGE - 1) / ABF_PAGE;
        if (!L.kmean_set) compute_kmean(c, L, kb + off * tok_bytes, hs, ts, rem, s);
        seal(c, layer, kb + off * tok_bytes, vb + off * tok_bytes, hs, ts, full, 0, s);
        off += (long long)full * ABF_PAGE;
        rem -= full * ABF_PAGE;
      }
      const int take = std::min(cap - L.tail_len, rem);
      copy_tail(c, L, kb + off * tok_bytes, vb + off * tok_bytes, hs, ts, take, s);
      off += take;
      rem -= take;
    }
  } catch (const CuError& e) {
    if (e.rc == kErrUser) return fail(ABF_ERR_CAPACITY, e.what);
    if (e.rc == kErrHostBudget) return fail(ABF_ERR_OOM, e.what);
    if (e.rc == kCudaOutOfMemory) return fail(ABF_ERR_OOM, cu_msg(e));
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  return ABF_OK;
}

int abf_decode_attention_ex(abf_cache* c, int layer, const void* q, long long q_head_stride, void* out,
                            int out_dtype, void* stream) {
  if (int rc = check_layer(c, layer)) return rc;
  CUstream s = static_cast<CUstream>(stream);
  Layer& L = c->layers[layer];
  const DecodeCfg& d = c->dec[L.bits == 6];
  try {
    ensure_ctx(c);
    if (c->cfg.pin_l2 && c->persist_l2 && L.num_pages > 0) {
      const size_t bytes = (size_t)L.num_pages * c->H * kp0_bytes(c->D);
      CUstreamAttrValue_min a;
      std::memset(&a, 0, sizeof(a));
      a.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(L.kp0s);
      a.accessPolicyWindow.num_bytes = std::min(bytes, c->persist_l2);
      a.accessPolicyWindow.hitRatio = std::min(1.0f, (float)c->persist_l2 / (float)bytes);
      a.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
      a.accessPolicyWindow.missProp = CU_ACCESS_PROPERTY_STREAMING;
      cuStreamSetAttribute(s, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &a);
    }
    AbfDecodeParams p{};
    p.q = q;
    p.q_head_stride = q_head_stride;
    p.signs = reinterpret_cast<const float*>(c->signs);
    p.kmean = reinterpret_cast<const float*>(L.kmean);
    p.kp0s = reinterpret_cast<const void*>(L.kp0s);
    p.blk_table = reinterpret_cast<const unsigned long long*>(L.blk_table);
    p.kd16 = reinterpret_cast<const uint16_t*>(L.kd16);
    p.vd16 = reinterpret_cast<const uint16_t*>(L.vd16);
    p.rpage = reinterpret_cast<const float*>(L.rpage);
    p.tail_k = reinterpret_cast<const void*>(L.tail_k);
    p.tail_v = reinterpret_cast<const void*>(L.tail_v);
    p.state = reinterpret_cast<const uint32_t*>(L.state);
    p.bmax = reinterpret_cast<float*>(c->bmax);
    p.ws = reinterpret_cast<uint32_t*>(c->ws);
    p.act_list = reinterpret_cast<uint32_t*>(c->act_list);
    p.part_o = reinterpret_cast<float*>(c->part_o);
    p.part_m = reinterpret_cast<float*>(c->part_m);
    p.part_l = reinterpret_cast<float*>(c->part_l);
    p.out = out;
    p.stats = reinterpret_cast<uint32_t*>(c->stats_dev) + (size_t)layer * c->H;
    p.H = c->H;
    p.G = c->G;
    p.P_max = c->P_max;
    p.in_bf16 = c->in_bf16;
    // Auto-fallback: decide dense vs screening from the last probe of this layer (the mapped
    // stats may lag a step or two behind; that is fine for a heuristic).
    bool dense = c->cfg.dense != 0;
    if (!dense && c->cfg.auto_dense_ratio > 0.f && L.num_pages > 0) {
      if (L.decodes % 32 != 0) {  // every 32nd decode is a screening probe
        const volatile uint32_t* st = c->stats_host + (size_t)layer * c->H;
        long long act = 0;
        for (int h = 0; h < c->H; ++h) act += st[h];
        L.dense_mode = (double)act > (double)c->cfg.auto_dense_ratio * L.num_pages * c->H;
        dense = L.dense_mode;
      }
    }
    ++L.decodes;
    p.dense = dense ? 1 : 0;
    p.out_dtype = out_dtype;
    p.tail_cap = c->tail_cap;
    p.scale = c->scale;
    p.tau = c->cfg.tau;
    p.z_sigma = c->cfg.z_sigma;
    for (int h0 = 0; h0 < c->H; h0 += d.heads) {
      p.head0 = h0;
      launch(d.fn, d.nc, std::min(d.heads, c->H - h0), 128, &p, s, true);
    }
  } catch (const CuError& e) {
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  return ABF_OK;
}

int abf_decode_attention(abf_cache* c, int layer, const void* q, void* out, void* stream) {
  if (!c) return fail(ABF_ERR_ARG, "null cache");
  return abf_decode_attention_ex(c, layer, q, c->D, out, c->in_bf16 ? ABF_DTYPE_BF16 : ABF_DTYPE_F16, stream);
}

int abf_prefill_attention(abf_cache* c, int layer, const void* q, long long q_hs, long long q_ts, int n_q,
                          void* out, long long o_hs, long long o_ts, int out_dtype, void* stream) {
  return abf_prefill_attention_kv(c, layer, q, q_hs, q_ts, n_q, nullptr, nullptr, 0, 0, out, o_hs, o_ts, out_dtype,
                                  stream);
}

int abf_prefill_attention_kv(abf_cache* c, int layer, const void* q, long long q_hs, long long q_ts, int n_q,
                             const void* k, const void* v, long long kv_hs, long long kv_ts, void* out,
                             long long o_hs, long long o_ts, int out_dtype, void* stream) {
  if (int rc = check_layer(c, layer)) return rc;
  Layer& L = c->layers[layer];
  const int total = L.num_pages * ABF_PAGE + L.tail_len;
  if (n_q <= 0 || n_q > total) return fail(ABF_ERR_ARG, "n_q must be in [1, tokens in cache]");
  CUstream s = static_cast<CUstream>(stream);
  try {
    ensure_ctx(c);
    if (n_q > c->pf_cap) {
      if (c->pf_q) {
        cuCtxSynchronize();
        cuMemFree_v2(c->pf_q); cuMemFree_v2(c->pf_out); cuMemFree_v2(c->pf_ck); cuMemFree_v2(c->pf_cv);
      }
      const int cap = std::max(n_q, 512);
      ck(cuMemAlloc_v2(&c->pf_q, (size_t)c->Hq * cap * c->D * 2), "alloc prefill q");
      ck(cuMemAlloc_v2(&c->pf_out, (size_t)c->Hq * cap * c->D * 4), "alloc prefill out");
      ck(cuMemAlloc_v2(&c->pf_ck, (size_t)c->H * cap * c->D * 2), "alloc prefill chunk k");
      ck(cuMemAlloc_v2(&c->pf_cv, (size_t)c->H * cap * c->D * 2), "alloc prefill chunk v");
      c->pf_cap = cap;
    }
    // 1) rotate queries, tail K (centered) and tail V
    AbfRotateParams r{};
    r.x = q; r.head_stride = q_hs; r.tok_stride = q_ts; r.signs = reinterpret_cast<const float*>(c->signs);
    r.kmean = nullptr; r.out = reinterpret_cast<uint16_t*>(c->pf_q); r.n_heads = c->Hq; r.n_tok = n_q;
    r.kv_div = 1; r.in_bf16 = c->in_bf16;
    launch(c->f_rotate, (unsigned)((c->Hq * (long long)n_q + 3) / 4), 1, 128, &r, s);
    if (L.tail_len > 0) {
      r.x = reinterpret_cast<const void*>(L.tail_k); r.head_stride = (long long)c->tail_cap * c->D; r.tok_stride = c->D;
      r.kmean = reinterpret_cast<const float*>(L.kmean); r.out = reinterpret_cast<uint16_t*>(c->pf_tk);
      r.n_heads = c->H; r.n_tok = c->tail_cap;  // keep the [H][tail_cap][D] layout the prefill kernel indexes
      launch(c->f_rotate, (unsigned)(c->H * c->tail_cap / 4), 1, 128, &r, s);
      r.x = reinterpret_cast<const void*>(L.tail_v); r.kmean = nullptr; r.out = reinterpret_cast<uint16_t*>(c->pf_tv);
      launch(c->f_rotate, (unsigned)(c->H * c->tail_cap / 4), 1, 128, &r, s);
    }
    if (k && v) {  // exact rotated K/V of the chunk itself
      r.x = k; r.head_stride = kv_hs; r.tok_stride = kv_ts; r.kmean = reinterpret_cast<const float*>(L.kmean);
      r.out = reinterpret_cast<uint16_t*>(c->pf_ck); r.n_heads = c->H; r.n_tok = n_q; r.kv_div = 1;
      launch(c->f_rotate, (unsigned)((c->H * (long long)n_q + 3) / 4), 1, 128, &r, s);
      r.x = v; r.kmean = nullptr; r.out = reinterpret_cast<uint16_t*>(c->pf_cv);
      launch(c->f_rotate, (unsigned)((c->H * (long long)n_q + 3) / 4), 1, 128, &r, s);
    }
    // 2) attention in the rotated domain
    AbfPrefillParams p{};
    p.qrot = reinterpret_cast<const uint16_t*>(c->pf_q);
    p.blk_table = reinterpret_cast<const unsigned long long*>(L.blk_table);
    p.kd16 = reinterpret_cast<const uint16_t*>(L.kd16);
    p.vd16 = reinterpret_cast<const uint16_t*>(L.vd16);
    p.tail_krot = reinterpret_cast<const uint16_t*>(c->pf_tk);
    p.tail_vrot = reinterpret_cast<const uint16_t*>(c->pf_tv);
    p.state = reinterpret_cast<const uint32_t*>(L.state);
    p.out_rot = reinterpret_cast<float*>(c->pf_out);
    p.chunk_krot = (k && v) ? reinterpret_cast<const uint16_t*>(c->pf_ck) : nullptr;
    p.chunk_vrot = (k && v) ? reinterpret_cast<const uint16_t*>(c->pf_cv) : nullptr;
    p.Hq = c->Hq; p.G = c->G; p.C = n_q; p.P_max = c->P_max; p.pos0 = total - n_q; p.scale = c->scale;
    p.tail_cap = c->tail_cap;
    const int mt = 64 / c->G;  // query tokens per block (all G heads of a KV group share the tile)
    launch(c->f_prefill[L.bits == 6], (unsigned)((n_q + mt - 1) / mt), c->H, 128, &p, s);
    // 3) back to the model basis
    AbfUnrotateParams u{};
    u.x = reinterpret_cast<const float*>(c->pf_out); u.signs = reinterpret_cast<const float*>(c->signs);
    u.out = out; u.head_stride = o_hs; u.tok_stride = o_ts; u.n_heads = c->Hq; u.n_tok = n_q; u.out_dtype = out_dtype;
    launch(c->f_unrotate, (unsigned)((c->Hq * (long long)n_q + 3) / 4), 1, 128, &u, s);
  } catch (const CuError& e) {
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  return ABF_OK;
}

int abf_prefetch_layer(abf_cache* c, int layer, void* stream) {
  if (int rc = check_layer(c, layer)) return rc;
  Layer& L = c->layers[layer];
  if (L.num_pages == 0) return ABF_OK;
  try {
    ensure_ctx(c);
    AbfPrefetchParams p{};
    p.ptr = reinterpret_cast<const void*>(L.kp0s);
    p.bytes = (unsigned long long)L.num_pages * c->H * kp0_bytes(c->D);
    launch(c->f_prefetch, (unsigned)std::max(1, c->sm_count), 1, 256, &p, static_cast<CUstream>(stream));
  } catch (const CuError& e) {
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  return ABF_OK;
}

int abf_last_active_pages(abf_cache* c, int layer, int* out_per_head) {
  if (int rc = check_layer(c, layer)) return rc;
  (void)layer;
  try {
    ensure_ctx(c);
    ck(cuCtxSynchronize(), "sync");
    for (int h = 0; h < c->H; ++h) out_per_head[h] = (int)c->stats_host[(size_t)layer * c->H + h];
  } catch (const CuError& e) {
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  return ABF_OK;
}

int abf_cache_stats(abf_cache* c, int layer, abf_stats* o) {
  if (int rc = check_layer(c, layer)) return rc;
  const Layer& L = c->layers[layer];
  std::memset(o, 0, sizeof(*o));
  o->tokens = (long long)L.num_pages * ABF_PAGE + L.tail_len;
  o->num_pages = L.num_pages;
  o->tail_len = L.tail_len;
  o->bits = L.bits;
  o->ctas_per_head = c->dec[L.bits == 6].nc;
  for (const Layer& X : c->layers)
    for (int pg = 0; pg < X.num_pages; ++pg) {
      (X.page_host[1][pg] ? o->host_pages : o->vram_pages)++;
      if (X.page_host[0][pg]) o->k_host_pages++;
    }
  o->vram_pool_bytes = c->vram_pool_bytes + c->vram_exempt_bytes;
  o->host_pool_bytes = c->host_pool_bytes;
  o->fixed_vram_bytes = c->fixed_bytes;
  o->demotions = c->demotions;
  return ABF_OK;
}

int abf_cache_reset(abf_cache* c) {
  if (!c) return fail(ABF_ERR_ARG, "null cache");
  try {
    ensure_ctx(c);
    ck(cuCtxSynchronize(), "sync");
    for (int l = 0; l < (int)c->layers.size(); ++l) {
      Layer& L = c->layers[l];
      for (int part = 0; part < 2; ++part) {
        Pool& pool = c->pools[L.bits == 6][part];
        for (int pg = 0; pg < L.num_pages; ++pg)
          (L.page_host[part][pg] ? pool.free_host : pool.free_vram).push_back(L.page_ptr[part][pg]);
        std::fill(L.page_ptr[part].begin(), L.page_ptr[part].end(), 0);
        std::fill(L.page_host[part].begin(), L.page_host[part].end(), 0);
      }
      L.num_pages = 0;
      L.tail_len = 0;
      L.kmean_set = false;
      L.decodes = 0;
      L.dense_mode = false;
      ck(cuMemsetD8_v2(L.state, 0, 16), "reset state");
      ck(cuMemsetD8_v2(L.kmean, 0, (size_t)c->H * c->D * 4), "reset kmean");
      ck(cuMemsetD8_v2(L.rpage, 0, (size_t)c->H * c->P_max * 4), "reset rpage");  // seal max-reduces into it
    }
    for (auto& pp : c->pools)
      for (Pool& pool : pp) pool.vram_fifo.clear();
    std::memset(c->stats_host, 0, c->layers.size() * (size_t)c->H * 4);
    ck(cuMemsetD8_v2(c->ws, 0, (size_t)c->H * ABF_WS_PER_HEAD * 4), "reset ws");
    ck(cuCtxSynchronize(), "sync");
  } catch (const CuError& e) {
    return fail(ABF_ERR_CUDA, cu_msg(e));
  }
  return ABF_OK;
}

void abf_cache_destroy(abf_cache* c) {
  if (!c) return;
  if (c->ctx) {
    cuCtxSetCurrent(c->ctx);
    cuCtxSynchronize();
  }
  for (CUdeviceptr p : c->allocs) cuMemFree_v2(p);
  if (c->stats_host) cuMemFreeHost(c->stats_host);
  if (c->pf_q) cuMemFree_v2(c->pf_q);
  if (c->pf_out) cuMemFree_v2(c->pf_out);
  if (c->pf_ck) cuMemFree_v2(c->pf_ck);
  if (c->pf_cv) cuMemFree_v2(c->pf_cv);
  for (auto& pp : c->pools)
    for (Pool& pool : pp) {
      for (CUdeviceptr p : pool.vram_chunks) cuMemFree_v2(p);
      for (void* h : pool.host_chunks) cuMemFreeHost(h);
    }
  for (CUmodule m : {c->m_enc, c->m_dec4, c->m_dec6, c->m_pf})
    if (m) cuModuleUnload(m);
  delete c;
}

}  // extern "C"
