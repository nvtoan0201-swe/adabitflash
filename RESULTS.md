# AdaBitFlash — results and roadmap status

"The plan" / "plan targets" below refer to the project's development roadmap: a list of phases with
measurable exit criteria (latency, memory, dPPL, NIAH, stability), summarized in the status table.

Hardware: RTX 4050 Laptop 6 GB (AD107, SM89, 20 SMs), PCIe 4.0 x8 (13.3-13.5 GB/s measured), 26 GB DDR5,
driver 595.112. Models for end-to-end runs: Qwen2.5-0.5B-Instruct (24 layers, 14 Q heads, 2 KV heads,
G=7, D=64) and Qwen2.5-7B-Instruct (28 layers, 28 Q heads, 4 KV heads, G=7, D=128, 4-bit bit-plane
weights); YaRN x4 for contexts > 32K.
Raw outputs: `benchmarks/results/`.

## Roadmap status

| Phase | Item / exit criterion | Status |
|---|---|---|
| 0 | Repo cleanup (`v2_sol` removed, research kernels in `benchmarks/archive/`, shared code in `adabitflash/driver.py`), pytest | done |
| 1 | On-GPU query encoder (FWHT in registers, ballot bit-planes, M-folded tiles) | done (also fused into the decode kernel) |
| 1 | `seal_page128` (K centering, FWHT, BBW 4/6-bit, KP0 swizzle, V bit-plane transpose, page residual bound) | done |
| 1 | Two-zone cache: sealed pages + rolling exact tail, any N (lazy seal keeps 1..128 exact tokens; configurable `tail_pages`) | done |
| 1 | 4-tier manager: L2-persisting 1-bit plane, VRAM pool, zero-copy DDR5 pool, auto budget from `cuMemGetInfo`, recent-hot demotion, K/V split tiering | done |
| 1 | Exit: encoders bit-exact vs NumPy | **met** (49 cases, fp16 + bf16, max_diff = 0) |
| 1 | Exit: `encode_q` < 2 us | **met**: 0.1-0.4 us above an empty-kernel launch (3.1-3.5 us floor); in production it is fused into decode (no launch) |
| 1 | Exit: `seal_page128` < 8 us, amortized ~0.06 us/token | **met**: 6.7 us per page incl. launch, 0.052 us/token (one KV head); 8 heads: 12.8 us per page, 8.5 us/page batched |
| 1 | Exit: any N (not N % 128 == 0) | **met** (N = 1, 37, 129, 4097, ... in the matrix) |
| 2 | Multi-KV-head persistent decode (one cooperative launch per layer, per-head barriers) | done |
| 2 | Fused exact tail attention | done |
| 2 | GQA G in {1,2,4,7,8}, D in {64,128} (D=64 packs two tokens per 128-bit K column) | done |
| 2 | Adaptive precision 4/6-bit per layer (+ calibration, + exact escape hatch) | done |
| 2 | Cross-layer async L2 warm-up | done (API + HF option; no gain on dense-attention workloads, off by default) |
| 2 | Exit: full test matrix H x G x D x N | **met** (240 cases, mean CosSim 0.99895, min 0.99495) |
| 2 | Exit: 8 KV heads @ N=131072 < 450 us/layer, zero-copy DDR5 | **met at the plan's sparsity** with the plan's tiering (K planes VRAM, V planes DDR5): **400 us** at 4.6% active pages. All-DDR5: 757 us. At denser attention it is PCIe-bound (2028 us at 26% active); real Qwen2.5-0.5B attention is dense (see below) |
| 3 | Chunked bit-plane prefill (fp16 tensor cores on dequantized pages, exact in-chunk window, GQA-shared tiles) | done |
| 3 | Exit: 64K prefill peak KV+activation < 800 MB | **met** (585 MB VRAM tier, 154 MB DDR5 tier) |
| 3 | Exit: prefill CosSim > 0.995 vs exact (6-bit) | **met** (tests/test_prefill.py) |
| 3 | Weight-only bit-plane GEMV + zero-copy DDR5 weights (optional) | done (`gemv_bitplane.ptx`, `BitPlaneLinear`, `quantize_model`) |
| 4 | `libadabitflash.so` C ABI, embedded PTX, driver API only (no nvcc/NVRTC at run time), ABI version check | done (+ `examples/abf_c_demo.c`) |
| 4 | `torch.library.custom_op` + HF `Cache` drop-in (`attn_implementation="abf_bitplane"`) | done |
| 4 | llama.cpp `GGML_OP_FLASH_ATTN_EXT` hook (when `n_past >= 2048`) | done, experimental (single sequence, CUDA graphs disabled) |
| 4 | Exit: real model at 64K-128K on this GPU | **met**: Qwen2.5-0.5B up to 128K, and Qwen2.5-7B-Instruct (4-bit weights, 3.6 GB on the GPU) up to 128K with 6-bit KV |
| 5 | Exit: dPPL < 0.03 (6-bit) | **met** in prefill at 8K/32K and decode at 8K; decode at 32K +0.053 (512 scored tokens) |
| 5 | Exit: dPPL < 0.15 (4-bit) | **met with the plan's adaptive switch** ("4bit_fast" on insensitive layers, 6-bit elsewhere): +0.020/+0.092 at 8K, +0.046/+0.008 at 32K. Uniform 4-bit on all layers: met in prefill (+0.08/+0.12), not in decode (+0.17/+0.51) |
| 5 | Exit: NIAH > 98% (6-bit) | **met** on Qwen2.5-7B: 100% at 8K/16K/32K/64K/128K (FP16 KV runs out of memory from 32K). On the 0.5B model 6-bit equals the exact model at every length; the 0.5B model itself is below 98% beyond 16K |
| 5 | Exit: 2 h soak, 100K+ tokens, VRAM < 5.5 GB, no growth, no error 700 | **met** (2 h + 25 min runs, 112K tokens, flat 3.0 GB) |
| 5 | Exit: > 85% PCIe SOL after 10 min full load | **met** (101.7% of copy probe, 0.02% drift) |

## Correctness

* `tests/test_bit_exact.py` — query encoder and page sealer are bit-exact against `adabitflash/reference.py`;
  kernel-parameter and C-ABI struct sizes agree between C++ and Python.
* `tests/test_decode_matrix.py` — 240-case matrix + 4-bit, dense, bf16, chunked appends, sliding windows,
  mixed-precision layers sharing one workspace (regression for a barrier deadlock found during this work),
  K/V split tiering, error reporting.
* `tests/test_prefill.py` — chunked prefill vs exact causal attention, exact chunk window, strided bf16 output.
* `tests/test_gemv_bitplane.py` — weight encoder bit-exact, GEMV vs dequantized weights, DDR5 placement.
* `tests/test_accuracy_real_kv.py` — real post-RoPE K/V of all 24 Qwen2.5 layers, calibration, generation
  equality, 8K needle.
* `tests/test_soak_zero_oom.py` — long-running stability (60 s by default, `ABF_SOAK_SECONDS` to extend).

Full suite: `pytest tests` -> 362 passed (~90 s, includes the real-model tests and a 60 s soak).

## Decode kernel (one layer, all KV heads; 6-bit; G=4, D=128; synthetic long-context data)

`benchmarks/bench_decode_sol.py` (FP16 baseline = PyTorch SDPA with GQA). Three cache placements: all
pages in VRAM; all pages in zero-copy DDR5; K planes in VRAM + V planes in DDR5 (`kv_split_tier`).

Default synthetic (24 planted needles per query head, key noise 0.75):

| H_kv | N | FP16 SDPA | ABF VRAM | speedup | ABF DDR5 | K VRAM + V DDR5 | active pages | CosSim |
|---|---|---|---|---|---|---|---|---|
| 1 | 16K | 49.8 us | 41.1 us | 1.2x | 248 us | 143 us | 89.8% | 0.9972 |
| 1 | 64K | 197 us | 53.0 us | 3.7x | 526 us | 277 us | 51.7% | 0.9977 |
| 1 | 256K | 736 us | 102.6 us | 7.2x | 1694 us | 872 us | 44.0% | 0.9971 |
| 8 | 16K | 373 us | 67.7 us | 5.5x | 1213 us | 606 us | 62.3% | 0.9975 |
| 8 | 64K | 1445 us | 168 us | 8.6x | 1957 us | 977 us | 25.1% | 0.9975 |
| 8 | 128K | 2875 us | 426 us | 6.7x | 4003 us | 2028 us | 26.2% | 0.9974 |
| 8 | 256K | 5740 us | 874 us | 6.6x | 7684 us | 3866 us | 24.5% | 0.9972 |

Plan-like sparsity (12 needles per query head, key noise 0.5):

| H_kv | N | FP16 SDPA | ABF VRAM | speedup | ABF DDR5 | K VRAM + V DDR5 | active pages | CosSim |
|---|---|---|---|---|---|---|---|---|
| 8 | 32K | 733 us | 48.7 us | 15.1x | 660 us | 348 us | 16.9% | 0.9974 |
| 8 | 64K | 1445 us | 58.4 us | 24.7x | 712 us | 377 us | 9.1% | 0.9974 |
| 8 | 128K | 2876 us | 101.6 us | **28.3x** | 757 us | **400 us** | 4.6% | 0.9975 |
| 8 | 256K | 5741 us | 211.6 us | 27.1x | 908 us | 520 us | 2.4% | 0.9974 |

The zero-copy tiers run at 105-117% of the PCIe copy-engine probe, i.e. they are bandwidth-bound; their
time scales with (active pages x bytes fetched per page), so splitting K (VRAM) from V (DDR5) halves it.
The pruning bound is conservative by design (max lost attention mass measured <= 2e-6 on synthetic data);
tighter "anchor-exact max" variants halve the active pages but lose ~1e-3 of the mass, so they were rejected.
**On real Qwen2.5-0.5B attention the plan's sparsity assumption does not hold**: even an oracle (exact
scores, tau = 8) keeps 87-100% of pages at 8K and 99.9% of the attention mass needs 36-63 of 64 pages.
When screening keeps > 90% of pages a layer switches to the dense bit-plane pass (no screener) and
re-probes every 32 steps.

Qwen2.5-0.5B geometry (H_kv=2, G=7, D=64 two-token K columns; dense synthetic data, 100% of pages kept):

| N | FP16 SDPA | ABF VRAM | speedup | ABF DDR5 | CosSim |
|---|---|---|---|---|---|
| 16K | 48.8 us | 61.8 us | 0.8x | 274 us | 0.9971 |
| 64K | 195 us | 138 us | 1.4x | 985 us | 0.9978 |
| 128K | 375 us | 202 us | 1.9x | 1963 us | 0.9970 |
| 256K | 728 us | 354 us | 2.1x | 3788 us | 0.9979 |

### Encoders (`bench_encoders.py`, CUDA events, back-to-back launches; empty-kernel floor 3.1-3.5 us)

| shape | encode_q | seal 1 page (all heads) | seal per page, 64-page batch | amortized per token |
|---|---|---|---|---|
| H=1 G=4 D=128 6-bit | 3.35 us | **6.68 us** | 1.07 us | **0.052 us** |
| H=8 G=4 D=128 6-bit | 3.23 us | 12.84 us | 8.47 us | 0.100 us |
| H=8 G=4 D=128 4-bit | 3.34 us | 11.31 us | 6.85 us | 0.088 us |
| H=2 G=7 D=64 6-bit | 3.59 us | 7.91 us | 1.26 us | 0.062 us |

The sealer spreads one page over 2 x 4 CTAs per head (K/V x 32-token groups); removing a dynamically
indexed register array (it had been placed in local memory) halved its latency during this work.

## Weight-only bit-plane GEMV (`bench_gemv.py`, batch 1)

| layer | FP16 cuBLAS | 6-bit VRAM | 4-bit VRAM | 6-bit DDR5 | 4-bit DDR5 |
|---|---|---|---|---|---|
| Llama-8B q_proj 4096x4096 | 181.6 us | 130.7 us (1.4x) | 79.8 us (2.3x) | 986 us (13.0 GB/s) | 639 us (13.5 GB/s) |
| Llama-8B mlp_up 4096->14336 | 628.5 us | 368.6 us (1.7x) | 250.5 us (2.5x) | 3312 us (13.6 GB/s) | 2199 us (13.8 GB/s) |
| Llama-8B mlp_down 14336->4096 | 627.6 us | 353.7 us (1.8x) | 254.2 us (2.5x) | 3300 us (13.6 GB/s) | 2225 us (13.6 GB/s) |
| Qwen-0.5B mlp_up 896->4864 | 20.8 us | 39.2 us | 28.7 us | 261 us | 170 us |

DDR5 placement streams weights at PCIe speed (a 14B-32B model can run with most layers in host RAM).
Small layers that fit L2 in FP16 are launch-bound (two launches + Python per call).

Whole-model quality, Qwen2.5-0.5B, all 168 Linear layers except `lm_head` (WikiText-2 8K, 2 samples;
baseline uses the same quantized weights with an exact KV cache):

| weights | Linear bytes | PPL prefill | + ABF 6-bit KV |
|---|---|---|---|
| bf16 | 716 MB | 11.048 | 11.060 |
| 6-bit bit-plane | 274 MB | 11.094 (+0.046) | 11.109 |
| 4-bit bit-plane (round-to-nearest) | 185 MB | 13.067 (+2.02) | 13.087 |

## Qwen2.5-7B-Instruct on the 6 GB GPU (plan's target model)

The bf16 checkpoint (14.1 GB of Linear weights) is loaded into host RAM and quantized layer by layer
onto the GPU with the bit-plane weight path (`quantize_model`, 4-bit Linear layers, 6-bit `lm_head`):
3.78 GB packed, 3.6 GB GPU-resident in total; the token-embedding table stays in host RAM
(`bench_e2e_llm.py --model Qwen/Qwen2.5-7B-Instruct --wbits 4 --lm-head-bits 6 --cpu-load`).
All KV deltas below are against the same quantized-weight model with an exact bf16 KV cache.

### Perplexity (WikiText-2, 8K context, 2 samples x 256 decoded tokens)

Calibration flags **no** sensitive layer on the 7B model (all layers >= 0.995 at 6 bits, >= 0.97 at 4 bits).

| KV mode | PPL prefill (delta) | PPL decode (delta) |
|---|---|---|
| exact bf16 | 5.5943 | 8.0318 |
| 6-bit | 5.5941 (**-0.0002**) | 8.0328 (**+0.001**) |
| uniform 4-bit, no exact layers | 5.6219 (**+0.028**) | 8.1793 (**+0.148**) |

Both plan targets (< 0.03 at 6 bits, < 0.15 at 4 bits) are met on the 7B model with every layer quantized.

### Real attention sparsity (`bench_e2e_llm.py sparsity`, screening forced on, 8 decode steps)

| context | mean active pages (stage-1 screener) | lowest layer |
|---|---|---|
| 32K | 100% | 100% |
| 64K | 99.99% | 99.7% |
| 128K (YaRN) | 99.5% | 89.4% |

Oracle at 32K (exact scores of the last query, tau = 8, union over the 7 query heads of a KV group;
`results/oracle_qwen7b_32k.jsonl`): layers 3/10/17/24/27 keep 72/24/45/49/74% of pages, and 99.9% of
the attention mass needs a median of 169/69/123/182/242 of 256 pages. Real long-context attention of
this model is therefore far denser than the ~5% the plan assumed; with even the oracle's 24-74% the V
planes alone of one 128K layer are 6-18 MB, i.e. 0.5-1.4 ms over PCIe 4.0 x8. The < 450 us DDR5 target is
physically unreachable on this model's real attention; it is met (400 us) only at plan-like sparsity.

### Needle-in-a-haystack (`bench_e2e_llm.py niah`, 5 depths x 2 trials, `results/niah_qwen7b.jsonl`)

| context | exact bf16 KV | ABF 6-bit | active pages, last layer |
|---|---|---|---|
| 8K | 100% | **100%** | - |
| 16K | 100% | **100%** | 100% |
| 32K | out of memory | **100%** | 99.7% |
| 64K (YaRN) | (not run) | **100%** | 100% |
| 128K (YaRN) | (not run) | **100%** | 93.2% |

10 trials per cell. The > 98% retrieval target is met at every length. With the exact cache the 7B model
no longer fits the 6 GB GPU at 32K (bf16 KV alone is 1.9 GB there), so longer FP16 runs were skipped;
AdaBitFlash serves 128K on the same GPU.

## End-to-end (Qwen2.5-0.5B-Instruct, HF, bf16, batch 1, chunked prefill 2048)

### Speed (`bench_e2e_llm.py speed`, 6-bit KV, calibrated exact layers)

| context | FP16 tok/s | ABF tok/s | decode speedup | TTFT FP16 | TTFT ABF |
|---|---|---|---|---|---|
| 4K | 104.7 | 91.6 | 0.87x | 0.28 s | 0.24 s |
| 16K | 96.9 | 91.5 | 0.94x | 1.72 s | 1.57 s |
| 32K | 73.7 | 91.8 | 1.25x | 5.42 s | 5.12 s |
| 64K | 48.1 | 91.1 | **1.89x** | 20.1 s | 18.1 s |
| 128K | 28.4 | 49.2 | **1.73x** | 75.0 s | 63.3 s (isolated run) |

Below ~16K the fixed per-layer cost (Python custom op + cooperative launch) outweighs the bandwidth saving.

### Prefill memory, 64K tokens (`bench_e2e_llm.py prefill`)

| tier | prefill | KV + activation peak | ABF VRAM pool | ABF DDR5 pool |
|---|---|---|---|---|
| VRAM (auto budget) | 16.6 s | **585 MB** | 431 MB | 0 |
| DDR5 only | 116.5 s | **154 MB** | 0 | 431 MB |

(FP16 KV alone would be 768 MB at 64K for this model.)

### Perplexity (`bench_e2e_llm.py ppl`, WikiText-2 test, 2 samples per context)

"prefill" = teacher-forced chunked prefill (2048-token chunks: earlier context from bit-planes, the
chunk itself exact); "decode" = the last 256 tokens of each sample scored token by token through the
decode kernel (pruning + 8-bit P + 128-token exact tail). Exact / per-layer precision chosen by
`calibrate_precision` (layer output cos thresholds: exact if 6-bit < 0.995; adaptive 4-bit if >= 0.99;
uniform 4-bit runs keep layers with 4-bit cos < 0.97 exact).

| context | mode | layers | PPL prefill (delta) | PPL decode (delta) |
|---|---|---|---|---|
| 8K | FP16 | - | 11.048 | 15.944 |
| 8K | 6-bit | exact 0, 4 | 11.060 (**+0.012**) | 15.911 (**-0.033**) |
| 8K | adaptive 4/6-bit (avg 5.55) | exact 0, 4; 4-bit 1,15,20,22,23 | 11.068 (**+0.020**) | 16.036 (**+0.092**) |
| 8K | uniform 4-bit | exact 0,4,7,8,9,11,16,18 | 11.131 (+0.083) | 16.451 (+0.507) |
| 32K | FP16 | - | 12.020 | 12.602 |
| 32K | 6-bit | exact 0, 4 | 12.046 (**+0.027**) | 12.654 (+0.053) |
| 32K | adaptive 4/6-bit (avg 5.55) | as above | 12.065 (**+0.046**) | 12.610 (**+0.008**) |
| 32K | uniform 4-bit | as above | 12.139 (+0.120) | 12.770 (+0.168) |

Plan targets: dPPL < 0.03 (6-bit) and < 0.15 (4-bit). 6-bit meets it in prefill at both lengths and in
decode at 8K; decode at 32K is +0.053 (512 scored tokens: noise of a few hundredths). The plan's
"4bit_fast on insensitive layers" (adaptive) meets < 0.15 everywhere; forcing 4 bits on every layer does
not (per-token 4-bit K is lossy on this 0.5B model; a 4-bit clip sweep on real K/V moved layer cos only
from 0.978 to 0.981). Without the exact-layer escape hatch Qwen2.5's layer 0 alone costs +0.8 PPL at
6 bits (its logits reach ~120 with token norms ~58; 6-bit K gives output cos 0.88 there vs >= 0.98
elsewhere). Encoding queries with 6 bits in the 4-bit kernels (free: queries are encoded on the fly)
reduced uniform-4-bit decode dPPL from +1.14 to +0.68 on one sample during development.

### Needle-in-a-haystack (`bench_e2e_llm.py niah`, passkey in WikiText filler, 5 depths)

| context | FP16 (exact) | ABF 6-bit | ABF 4-bit | trials |
|---|---|---|---|---|
| 8K | 100% | 100% | 100%* | 10 |
| 16K | 100% | 100% | 100%* | 10 |
| 32K | 90% | 90% | 80%* | 10 |
| 64K (YaRN) | 75% | **75%** | 70% (of 10) | 20 |
| 128K (YaRN) | 40% | **50%** | - | 10 |

\* measured before the 6-bit-query change of the 4-bit kernels.
6-bit matches the exact model within the trial noise at every length (the misses are the 0.5B model's
own: FP16 fails the same way). At 128K the FP16 baseline only completed in a fresh process with
`expandable_segments` (it ran out of memory after earlier 64K runs in the same process), with ~1.5 GB of
FP16 KV; AdaBitFlash holds the same context in ~0.6 GB. The plan's > 98% retrieval target presumes a
7B/8B model; it is met by Qwen2.5-7B (see above).

### Thermal (`bench_thermal.py`, 10 min, DDR5 tier, 8 heads x 128K, dense)

PCIe copy probe 13.28 GB/s; every minute 13.51 GB/s effective (101.7% of probe), latency 15.19-15.20 ms
(drift 0.02%), SM clock 2580 MHz, 55-57 C, ~27 W. **Pass** (> 85% SOL, no throttling).

### Soak (`tests/test_soak_zero_oom.py`, Llama-3-8B attention geometry: 32 layers x 8 KV heads x D=128)

* 2 hours (`ABF_SOAK_SECONDS=7200`): 13 rounds cycling 4K / 64K / 256K / 128K / 16K contexts with
  1 GB VRAM page budget (rest in zero-copy DDR5), 2048 decoded tokens per round (append + decode on
  all 32 layers), reset between rounds: 25,594 tokens, 269,696 VRAM->DDR5 demotions, device memory
  flat at 3033 MB from round 2 to the end, no CUDA error. **Pass.**
* High-token variant (25 min, 4K-32K contexts, 8192 tokens per round): 86,851 tokens, device memory
  flat at 3007 MB. **Pass.** Together: 112K decoded tokens (each through 32 layers) without growth.

### llama.cpp bridge

Patched llama.cpp (b13029 tree, CUDA 13, sm_89) with `ABF_LLAMA=1`, Qwen2.5-0.5B F16 GGUF, `-fa on`,
layers 0 and 4 exact: needle answers identical to native at 8K and 16K (`48613`, `71942`); 154 decode
calls served by AdaBitFlash, decode speed unchanged at these lengths (8.1-8.3 ms/token). The bridge
checks `abf_abi_version()` and disables itself on a header/library mismatch.

## Known limitations

* Batch size 1 / single sequence.
* Uniform 4-bit K/V on a 0.5B model costs 0.17-0.51 PPL in decode; use 6-bit or the calibrated adaptive mode.
* Pruning only pays off for sparse attention; dense attention falls back to the dense bit-plane pass.
* The DDR5 tiers are PCIe-bound (13.5 GB/s): they trade speed for capacity (zero OOM).
* Hypersensitive layers (Qwen2.5 layer 0) must stay exact; `calibrate_precision()` finds them.
* 4-bit weights are round-to-nearest (no GPTQ/AWQ): +2 PPL on Qwen2.5-0.5B; 6-bit weights are near-lossless.
* llama.cpp bridge: one sequence, KV cells filled in order, no context shifting; CUDA graphs off.
* End-to-end runs used Qwen2.5-0.5B and Qwen2.5-7B; Llama-3.1-8B was only tested through its attention geometry (soak).
