// Kernel parameter structs shared by the CUDA kernels (csrc/kernels/*.cu),
// the C++ runtime (csrc/adabitflash_runtime.cpp) and the Python ctypes mirror
// (adabitflash/driver.py). Every kernel takes exactly one of these structs by
// value, so the ABI is "one 8-byte-aligned blob". Keep field order in sync with
// driver.py; tests/test_bit_exact.py checks sizeof() of each struct.
#ifndef ABF_PARAMS_H
#define ABF_PARAMS_H

#include <stdint.h>

#define ABF_PAGE 128          // tokens per sealed page (== K of mma.m16n8k128)
#define ABF_MAX_SEAL 64       // max pages sealed per seal launch
#define ABF_WS_PER_HEAD 32    // u32 workspace words per KV head (barriers/epoch/gmax)
#define ABF_MAX_G 8           // max query heads per KV head (GQA group)

// Workspace layout per KV head (ws + 32*h):
//   [0]      epoch (launch counter, incremented by the decode kernel itself)
//   [1..3]   barrier counters (reset to 0 at the end of each decode launch)
//   [4..5]   active-page counters, double-buffered by epoch parity
//   [8..15]  stage-1 global max (ordered-int f32), parity 0
//   [16..23] stage-1 global max (ordered-int f32), parity 1

typedef struct AbfEncodeQParams {
  const void* q;              // [H*G][D] activations (fp16 or bf16)
  long long q_head_stride;    // elements between consecutive q heads
  const float* signs;         // [D] +-1
  uint32_t* qhi;              // [H][T][16][4]
  uint32_t* qlo;              // [H][T][16][4]
  float* qd;                  // [H][G] query delta (fp16-rounded)
  float* qn;                  // [H][G] reconstructed query norm
  int H, G, in_bf16, _pad;
} AbfEncodeQParams;

typedef struct AbfSealParams {
  const void* k;              // source K (fp16/bf16), already offset to first token
  const void* v;
  long long head_stride;      // elements between KV heads in source
  long long tok_stride;       // elements between tokens in source
  const float* signs;         // [D]
  const float* kmean;         // [H][D]
  void* kp0s;                 // [P_max][H][NCOL] uint4 (page-major), swizzled K plane 0; NCOL = 128,
                              // or 64 for head_dim 64 (two tokens per column)
  uint16_t* kd16;             // [H][P_max*128] fp16 K delta
  uint16_t* vd16;             // [H][P_max*128] fp16 V delta
  float* rpage;               // [H][P_max] max ||k_rot - k_p0|| per page
  unsigned long long* blk_table;  // [P_max][2]: K-plane group base, V-plane group base of each page
  uint32_t* state;            // device layer state: [0]=num_pages [1]=tail_len
  int n_pages, page0, H, P_max;
  int in_bf16, set_state, tail_after, _pad;
  unsigned long long blk_ptr[2 * ABF_MAX_SEAL];  // destination (K group, V group) bases per page
} AbfSealParams;

typedef struct AbfKMeanParams {
  const void* k;
  long long head_stride, tok_stride;
  float* kmean;               // [H][D]
  int n, H, in_bf16, _pad;
} AbfKMeanParams;

typedef struct AbfCopyParams {
  const void* k;
  const void* v;
  long long head_stride, tok_stride;
  void* tail_k;               // [H][128][D]
  void* tail_v;
  uint32_t* state;
  int n, H, pos, D;
  int new_tail_len, tail_cap;  // tail buffers are [H][tail_cap][D]
} AbfCopyParams;

typedef struct AbfPtrUpdateParams {
  unsigned long long* blk_table;    // idx addresses the [P_max][2] table flattened (2*page + part)
  int n, _pad;
  int idx[ABF_MAX_SEAL];
  unsigned long long val[ABF_MAX_SEAL];
} AbfPtrUpdateParams;

typedef struct AbfDecodeParams {
  const void* q;              // [H*G][D] (q head j -> kv head j / G)
  long long q_head_stride;
  const float* signs;         // [D]
  const float* kmean;         // [H][D]
  const void* kp0s;           // [P_max][H][128] uint4 (page-major -> contiguous L2 window)
  const unsigned long long* blk_table;  // [P_max][2] (K group, V group); head h at + h*KBYTES / + h*VBYTES
  const uint16_t* kd16;       // [H][P_max*128]
  const uint16_t* vd16;
  const float* rpage;         // [H][P_max]
  const void* tail_k;         // [H][tail_cap][D]
  const void* tail_v;
  const uint32_t* state;      // [0]=num_pages [1]=tail_len
  float* bmax;                // [H][P_max][G]
  uint32_t* ws;               // [H][ABF_WS_PER_HEAD]
  uint32_t* act_list;         // [H][P_max]
  float* part_o;              // [H][NC+1][G][D]
  float* part_m;              // [H][NC+1][G]
  float* part_l;
  void* out;                  // [H*G][D] in out_dtype
  uint32_t* stats;            // [H] active pages of the last screening launch (nullable)
  int H, G, P_max, head0;
  int in_bf16, dense, out_dtype, tail_cap;  // out_dtype: 0=f32 1=f16 2=bf16
  float scale, tau, z_sigma, _padf;
} AbfDecodeParams;

typedef struct AbfRotateParams {
  const void* x;              // source rows
  long long head_stride, tok_stride;  // row r=(j,i): x + j*head_stride + i*tok_stride
  const float* signs;
  const float* kmean;         // nullable; [H][D], indexed by j / kv_div
  uint16_t* out;              // [n_heads][n_tok][D] fp16 rotated
  int n_heads, n_tok, kv_div, in_bf16;
} AbfRotateParams;

typedef struct AbfPrefillParams {
  const uint16_t* qrot;       // [Hq][C][D] fp16 rotated queries
  const unsigned long long* blk_table;
  const uint16_t* kd16;
  const uint16_t* vd16;
  const uint16_t* tail_krot; // [H][tail_cap][D] fp16 rotated (centered) tail K
  const uint16_t* tail_vrot; // [H][tail_cap][D] fp16 rotated tail V
  const uint32_t* state;
  float* out_rot;             // [Hq][C][D] f32, normalized, rotated space
  const uint16_t* chunk_krot; // nullable [H][C][D] rotated exact K of the chunk (keys >= pos0)
  const uint16_t* chunk_vrot; // nullable [H][C][D] rotated exact V of the chunk
  int Hq, G, C, P_max;
  int pos0, tail_cap;
  float scale, _padf;
} AbfPrefillParams;

typedef struct AbfUnrotateParams {
  const float* x;             // [Hq][C][D] rotated
  const float* signs;
  void* out;                  // row (j,i) at out + j*head_stride + i*tok_stride
  long long head_stride, tok_stride;
  int n_heads, n_tok, out_dtype, _pad;  // out_dtype: 0=f32 1=f16 2=bf16
} AbfUnrotateParams;

typedef struct AbfPrefetchParams {
  const void* ptr;
  unsigned long long bytes;
} AbfPrefetchParams;

#endif
