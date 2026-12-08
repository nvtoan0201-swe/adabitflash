/*
 * AdaBitFlash C ABI (libadabitflash.so).
 *
 * A cache holds, per layer and KV head, a 4-tier paged bit-plane KV history:
 *   Tier 0  L2-persisting : 1-bit K plane-0 of every page (stage-1 screener)
 *   Tier 1  VRAM          : hot page blocks (B-bit K planes + transposed V planes)
 *   Tier 2  DDR5 pinned   : cold page blocks, read by the GPU via zero-copy PCIe
 *   Tail    VRAM / L2     : the newest 1..128 tokens in exact FP16/BF16
 *
 * All device pointers are CUDA device addresses in the current context (the
 * device primary context is retained/used if none is current). All calls are
 * stream-ordered on `stream` (a CUstream, NULL = legacy default stream) and
 * return 0 on success or a negative error code (see abf_last_error()).
 *
 * Tensor layouts (element strides are in elements, not bytes):
 *   append K/V : token i of KV head h at  base + h*head_stride + i*tok_stride, D contiguous
 *   decode Q   : q head j (kv head j / G) at q + j*q_head_stride, D contiguous
 *   decode out : [num_q_heads][head_dim] contiguous
 */
#ifndef ADABITFLASH_H
#define ADABITFLASH_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

/* Bumped whenever abf_config / abf_stats / the C functions change layout. */
#define ADABITFLASH_ABI_VERSION 3

#define ABF_OK 0
#define ABF_ERR_CUDA (-1)
#define ABF_ERR_ARG (-2)
#define ABF_ERR_OOM (-3)
#define ABF_ERR_CAPACITY (-4)

enum { ABF_DTYPE_F32 = 0, ABF_DTYPE_F16 = 1, ABF_DTYPE_BF16 = 2 };
enum { ABF_TIER_RECENT_HOT = 0, ABF_TIER_FIRST_FIT = 1 };

typedef struct abf_cache abf_cache;

typedef struct abf_config {
  int num_layers;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;            /* 64 or 128 */
  int max_seq;             /* capacity in tokens */
  int default_bits;        /* 4 ("4bit_fast") or 6 ("6bit_lossless") */
  const int* layer_bits;   /* optional [num_layers] per-layer override (copied) */
  int act_dtype;           /* ABF_DTYPE_F16 or ABF_DTYPE_BF16 for K/V/Q inputs */
  long long vram_budget_mb;   /* page-pool VRAM cap; -1 = auto (free - headroom) */
  long long vram_headroom_mb; /* kept free for activations in auto mode (default 512) */
  long long host_budget_mb;   /* pinned zero-copy DDR5 cap (default 12288) */
  float softmax_scale;     /* 0 -> 1/sqrt(head_dim) */
  float tau;               /* pruning margin in logits (default 8) */
  float z_sigma;           /* sub-Gaussian bound multiplier (default 4) */
  int dense;               /* 1 = disable pruning (every page refined) */
  int tier_policy;         /* ABF_TIER_RECENT_HOT (default) or ABF_TIER_FIRST_FIT */
  int pin_l2;              /* 1 = set an L2 persisting window per decode (default 1) */
  int tail_pages;          /* exact FP16/BF16 recent window = tail_pages*128 tokens (default 1) */
  float auto_dense_ratio;  /* auto-fallback: if a screening decode kept more than this fraction of
                              pages, the layer decodes densely (no screener) and re-probes every
                              32 steps; 0 disables (default 0.9: screening costs ~10-15%, so it only
                              pays to skip it when almost every page survives) */
  int vram_headroom_dynamic; /* 1 (default): re-check free VRAM >= headroom before every pool growth.
                                Set 0 when a framework caching allocator (PyTorch) holds reserved
                                memory and pass an explicit vram_budget_mb instead. */
  int kv_split_tier;       /* 1: K bit-planes always live in VRAM (outside vram_budget, headroom still
                              checked); only V bit-planes follow the budget / DDR5 tiering. Halves the
                              PCIe traffic of the zero-copy tier. Default 0 (K and V tiered together). */
} abf_config;

typedef struct abf_stats {
  long long tokens;         /* tokens in layer */
  int num_pages;            /* sealed 128-token pages */
  int tail_len;             /* exact tail tokens (1..tail_pages*128 once non-empty) */
  int bits;
  int ctas_per_head;
  long long vram_pages;     /* page groups resident in VRAM (all layers) */
  long long host_pages;     /* page groups resident in DDR5 (all layers) */
  long long vram_pool_bytes;
  long long host_pool_bytes;
  long long fixed_vram_bytes; /* per-layer metadata + workspace */
  long long demotions;      /* VRAM -> DDR5 migrations so far */
  long long k_host_pages;   /* pages whose K planes are in DDR5 (vram_pages/host_pages count V planes) */
} abf_stats;

void abf_config_init(abf_config* cfg);
int abf_cache_create_ex(const abf_config* cfg, abf_cache** out);

/* Convenience constructor following the production plan's signature (+ num_q_heads). */
abf_cache* abf_cache_create(int num_layers, int num_q_heads, int num_kv_heads, int head_dim, int max_seq,
                            int mode_4b_or_6b, long long vram_budget_mb);

int abf_append_kv(abf_cache* c, int layer, const void* k, const void* v, int n_tokens, long long head_stride,
                  long long tok_stride, void* stream);

/* Attention of one new query token per q head over everything appended so far. */
int abf_decode_attention(abf_cache* c, int layer, const void* q, void* out, void* stream);
int abf_decode_attention_ex(abf_cache* c, int layer, const void* q, long long q_head_stride, void* out,
                            int out_dtype, void* stream);

/* Causal attention for the last n_q appended tokens (chunked prefill). Query token i of
 * q head j at q + j*q_head_stride + i*q_tok_stride; output likewise with out strides. */
int abf_prefill_attention(abf_cache* c, int layer, const void* q, long long q_head_stride,
                          long long q_tok_stride, int n_q, void* out, long long out_head_stride,
                          long long out_tok_stride, int out_dtype, void* stream);

/* Same, but keys/values of the chunk itself (positions >= total - n_q) are taken exactly from
 * k/v (the tensors that were just appended, layout as in abf_append_kv) instead of the sealed
 * bit-plane pages: earlier context is bit-plane, the chunk's own causal window is exact. */
int abf_prefill_attention_kv(abf_cache* c, int layer, const void* q, long long q_head_stride,
                             long long q_tok_stride, int n_q, const void* k, const void* v,
                             long long kv_head_stride, long long kv_tok_stride, void* out,
                             long long out_head_stride, long long out_tok_stride, int out_dtype, void* stream);

/* Warm L2 with layer's 1-bit plane (issue on a side stream while the previous layer computes). */
int abf_prefetch_layer(abf_cache* c, int layer, void* stream);

/* Per-head active page counts of the last *screening* decode of `layer` (synchronizes). */
int abf_last_active_pages(abf_cache* c, int layer, int* out_per_head);

int abf_cache_stats(abf_cache* c, int layer, abf_stats* out);
int abf_cache_reset(abf_cache* c);   /* drop all tokens, keep allocations */
void abf_cache_destroy(abf_cache* c);
const char* abf_last_error(void);
size_t abf_param_struct_size(int which); /* 0=decode 1=seal 2=prefill 3=abf_config 4=abf_stats */
int abf_abi_version(void);               /* == ADABITFLASH_ABI_VERSION of the header the library was built with */

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif
#endif
