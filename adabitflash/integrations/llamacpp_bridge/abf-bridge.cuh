#pragma once
#include "common.cuh"

// Returns true if AdaBitFlash computed this GGML_OP_FLASH_ATTN_EXT node (see abf-bridge.cu).
bool ggml_cuda_abf_try_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
