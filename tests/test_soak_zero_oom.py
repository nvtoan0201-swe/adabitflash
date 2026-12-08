"""Phase 5 stability soak: long-context decode loops with repeated resets on a 6 GB GPU.

Llama-3-8B attention geometry (32 layers, 8 KV heads, G=4, D=128) at up to 256K context with
the VRAM page pool capped, so most pages live in zero-copy DDR5. Each round prefills a random
context, decodes many tokens (append + decode for every layer, as a real model would), then
resets the cache. Checks: no CUDA error, finite outputs, device memory stays < 5.5 GB and does
not grow across rounds, and the total token count.

    ABF_SOAK_SECONDS=7200 pytest tests/test_soak_zero_oom.py -s     # plan: 2 hours
    ABF_SOAK_CONTEXTS=4096,16384,32768 ABF_SOAK_DECODE=8192 ...     # high token-count variant
"""
import json
import os
import time

import pytest

torch = pytest.importorskip("torch")

from adabitflash import driver  # noqa: E402
from adabitflash.cache import AdaBitFlashCache, CacheConfig, DTYPE_BF16  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

LAYERS, H, G, D = 32, 8, 4, 128
MAX_SEQ = 262144


def test_soak():
    seconds = float(os.environ.get("ABF_SOAK_SECONDS", "60"))
    decode_per_round = int(os.environ.get("ABF_SOAK_DECODE", "2048"))
    import gc
    gc.collect()                 # release models/tensors left by earlier test modules
    torch.cuda.empty_cache()
    dev = driver.device()
    free0, total = dev.mem_info()
    cfg = CacheConfig(num_layers=LAYERS, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=MAX_SEQ, bits=6,
                      dtype="bfloat16", vram_budget_mb=int(os.environ.get("ABF_SOAK_VRAM_MB", "1024")),
                      host_budget_mb=12288)
    cache = AdaBitFlashCache(cfg)
    gen = torch.Generator(device="cuda").manual_seed(0)
    chunk = 8192
    kbuf = torch.empty(H, chunk, D, device="cuda", dtype=torch.bfloat16)
    vbuf = torch.empty_like(kbuf)
    q = torch.empty(H * G, D, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(H * G, D, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream
    t_end = time.time() + seconds
    rounds, tokens, used_hist = 0, 0, []
    contexts = [int(x) for x in os.environ.get("ABF_SOAK_CONTEXTS", "").split(",") if x] or \
        [4096, 65536, 262144 - decode_per_round - 1, 131072, 16384]
    while time.time() < t_end:
        ctx = contexts[rounds % len(contexts)]
        # prefill (chunked appends; the same random chunk is reused to save time)
        for s in range(0, ctx, chunk):
            n = min(chunk, ctx - s)
            kbuf.normal_(generator=gen)
            vbuf.normal_(generator=gen)
            for layer in range(LAYERS):
                cache.append(layer, kbuf.data_ptr(), vbuf.data_ptr(), n, chunk * D, D, stream)
        # decode loop
        for step in range(decode_per_round):
            q.normal_(generator=gen)
            for layer in range(LAYERS):
                cache.append(layer, kbuf[:, step % chunk].data_ptr(), vbuf[:, step % chunk].data_ptr(), 1,
                             chunk * D, D, stream)
                cache.decode(layer, q.data_ptr(), out.data_ptr(), DTYPE_BF16, stream=stream)
            if time.time() > t_end and step > 16:
                break
            tokens += 1
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all()
        st = cache.stats(0)
        used = total - dev.mem_info()[0]
        used_hist.append(used)
        print(json.dumps({"round": rounds, "ctx": ctx, "tokens_total": tokens, "device_used_MB": used >> 20,
                          "vram_pages": st["vram_pages"], "ddr5_pages": st["host_pages"],
                          "demotions": st["demotions"]}), flush=True)
        assert used < 5.5 * 2**30, f"device memory {used >> 20} MB >= 5.5 GB"
        cache.reset()
        rounds += 1
    cache.close()
    # pools are grown once and recycled: no growth after the largest context has been seen
    if len(used_hist) > len(contexts):
        steady = used_hist[len(contexts):]
        assert max(steady) - used_hist[len(contexts) - 1] < 64 * 2**20, used_hist
    print(json.dumps({"rounds": rounds, "decoded_tokens": tokens, "seconds": seconds,
                      "peak_device_used_MB": max(used_hist) >> 20}))
