# AdaBitFlash

Bit-plane paged KV-cache attention for long-context LLM inference on small GPUs
(developed and validated on an RTX 4050 Laptop 6 GB, SM89, + 26 GB DDR5).

* **Decode**: one cooperative kernel per layer (all KV heads, any GQA group 1..8, head_dim 64/128):
  1-bit L2-pinned screener on tensor cores (`mma.b1.xor.popc`) -> sub-Gaussian page pruning ->
  exact B-bit refinement of surviving pages (`xor.popc` for QK, `and.popc` with 8-bit P for PV) ->
  split merge + inverse FWHT + exact attention over the FP16/BF16 recent window.
* **Prefill**: chunked causal attention; earlier context is dequantized from bit-planes into SMEM
  and fed to fp16 tensor cores, the chunk itself is attended exactly.
* **Cache**: 4 tiers per layer: L2-persisting 1-bit plane, VRAM hot pages, zero-copy pinned DDR5
  cold pages (auto-tiering + recent-hot demotion; optionally K planes pinned in VRAM and only V planes
  in DDR5), exact recent window (`tail_pages * 128` tokens).
* **Encoders run 100% on the GPU** and are bit-exact against the NumPy reference.
* **Weights (optional)**: bit-plane Linear layers (`BitPlaneLinear`, 4/6 bit) with a GEMV kernel that
  reads packed weights from VRAM or streams them from DDR5 at PCIe speed.

## Layout

```text
adabitflash/            Python package
  driver.py             ctypes Driver-API wrapper (kernels, buffers, streams, L2 window)
  cache.py              AdaBitFlashCache: front-end of libadabitflash.so
  reference.py          bit-exact NumPy encoders + float64 attention models
  ptx/*.ptx             generated kernels (compute_80 PTX, JIT-cached by the driver)
  integrations/torch_op.py         torch.library custom ops + HF `Cache` + attn_implementation + calibration
  integrations/bitplane_linear.py  weight-only bit-plane Linear / quantize_model
  integrations/llamacpp_bridge/    ggml-cuda FLASH_ATTN_EXT hook (experimental)
csrc/
  kernels/*.cu          CUDA C++ + inline PTX sources of every kernel
  abf_params.h          kernel parameter structs (shared by kernels, runtime, driver.py)
  adabitflash.h         C ABI;  adabitflash_runtime.cpp: cache manager + launchers
  cuda_min.h            minimal Driver API declarations (no CUDA toolkit needed to build the .so)
  examples/abf_c_demo.c C ABI usage
tests/                  pytest suites (bit-exactness, decode matrix, prefill, GEMV, real-model KV, soak)
benchmarks/             bench_decode_sol / bench_encoders / bench_gemv / bench_e2e_llm / bench_thermal,
                        results/ (raw outputs), archive/ (original single-file research kernels,
                        kept for reference; not used by the package)
tools/                  build_ptx.sh (nvcc, build time only), build_all.sh
```

## Build

```bash
tools/build_ptx.sh                      # only if csrc/kernels changed (needs nvcc); PTX is checked in
cmake -S csrc -B build -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$PWD/adabitflash/lib && cmake --build build -j
uv venv && uv pip install -e .[torch,test]
pytest -m "not slow"                    # ~360 tests, ~15 s  (pytest tests: + real-model and soak tests)
```

Runtime requirements: an NVIDIA driver (`libcuda.so`) and a GPU with compute capability >= 8.0.
No nvcc, NVRTC or CUDA runtime is needed at run time.

## Usage

### PyTorch / Transformers

```python
from adabitflash.integrations.torch_op import AdaBitFlashHFCache, calibrate_precision, register
register()                                              # attn_implementation="abf_bitplane"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda()
exact, layer_bits, report = calibrate_precision(model, calib_ids)   # optional, once per model
model.set_attn_implementation("abf_bitplane")
cache = AdaBitFlashHFCache.from_model(model, max_seq=131072, bits=6, exact_layers=exact)
out = model.generate(ids, past_key_values=cache, max_new_tokens=256)
```

Prefill in chunks (`model(input_ids=chunk, past_key_values=cache)`) to bound activation memory.
Batch size 1. Adaptive precision: `AdaBitFlashHFCache.from_model(model, ..., layer_bits=layer_bits,
exact_layers=exact)` with the output of `calibrate_precision`. Bit-plane weights:
`from adabitflash.integrations.bitplane_linear import quantize_model; quantize_model(model, bits=6)`.

### C ABI

```c
abf_cache* c = abf_cache_create(n_layers, n_q_heads, n_kv_heads, head_dim, max_seq, 6, -1);
abf_append_kv(c, layer, k, v, n_tokens, head_stride, tok_stride, stream);   // fp16/bf16 device ptrs
abf_decode_attention(c, layer, q, out, stream);
abf_prefill_attention_kv(c, layer, q, ..., k_chunk, v_chunk, ..., out, ..., stream);
abf_cache_destroy(c);
```

See `csrc/adabitflash.h` for configuration (`abf_config`: per-layer bits, VRAM/DDR5 budgets,
`tau`/`z_sigma` pruning, `tail_pages`, dense mode, tier policy, L2 pinning).

### llama.cpp

```bash
adabitflash/integrations/llamacpp_bridge/apply_patch.sh /path/to/llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
ABF_LLAMA=1 ABF_LIB=$PWD/adabitflash/lib/libadabitflash.so ./build/bin/llama-cli -m model.gguf -fa on ...
```

## Results (RTX 4050 Laptop 6 GB)

Highlights; [RESULTS.md](RESULTS.md) has every number and the status of each roadmap item.

* **Qwen2.5-7B-Instruct on the 6 GB GPU** (4-bit bit-plane weights, 3.6 GB resident): 6-bit KV dPPL
  +0.001 (decode, 8K), uniform 4-bit KV +0.148; needle-in-a-haystack **100% at 8K-128K**, where the
  exact bf16 KV cache already runs out of memory at 32K.

* Decode, 8 KV heads @ 128K, one layer: 426 us in VRAM (6.7x FP16 SDPA) on default synthetic data,
  400 us with K in VRAM + V in DDR5 at the plan's ~5% active-page sparsity; 240-case matrix CosSim 0.99895.
* Qwen2.5-0.5B: 6-bit KV dPPL +0.012 (8K) / +0.027 (32K); adaptive 4/6-bit +0.02..+0.09; NIAH equal to
  FP16 up to 128K; decode 1.9x faster than FP16 at 64K; 64K prefill in 585 MB (154 MB in the DDR5 tier).
* 2 h soak (Llama-8B attention geometry, up to 256K, mostly in DDR5): flat 3.0 GB, no errors.

## License

MIT, see [LICENSE](LICENSE). The llama.cpp bridge (`adabitflash/integrations/llamacpp_bridge/`) is meant
to be compiled into llama.cpp, which is itself MIT-licensed.
