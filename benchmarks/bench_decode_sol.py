"""Decode roofline / speed-of-light suite (one full layer per launch).

For each context N and KV-head count H it reports:
  * FP16 baseline: PyTorch SDPA (flash backend) over the full fp16 K/V
  * AdaBitFlash with all pages in VRAM, and with all pages in zero-copy DDR5
  * active-page ratio after pruning, bytes moved and % of hardware SOL
    (L2 1,030 GB/s for stage 1; GDDR6 187 GB/s or PCIe 4.0 x8 ~12.2 GB/s for stage 2)

Usage: python benchmarks/bench_decode_sol.py [--heads 1 8] [--ctx 16384 ...] [--bits 6]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from adabitflash import reference as ref
from adabitflash.cache import AdaBitFlashCache, CacheConfig, DTYPE_F32

L2_BW, VRAM_BW, PCIE_BW = 1030e9, 187.4e9, 12.16e9


def synth_gpu(N, H, G, D, seed=0, dev="cuda", key_std=0.75, needles=24):
    """Fast on-GPU variant of reference.synth_kv (outlier channels, sinks, needles, local window)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(H, G, D, device=dev, generator=g)
    ch_mean = torch.zeros(H, 1, D, device=dev)
    idx = torch.randint(0, D, (H, 6), device=dev, generator=g)
    ch_mean.scatter_(2, idx[:, None, :], 12.0 * torch.sign(torch.randn(H, 1, 6, device=dev, generator=g)))
    k = ch_mean + key_std * torch.randn(H, N, D, device=dev, generator=g)
    v = torch.randn(H, N, D, device=dev, generator=g)
    k[:, :4] = ch_mean + 1.8 * q.mean(1, keepdim=True)
    if N > 4096:
        for gg in range(G):
            pos = torch.randint(64, N - 64, (needles,), device=dev, generator=g)
            k[:, pos] = ch_mean + 2.0 * q[:, gg:gg + 1] + 0.4 * torch.randn(H, needles, D, device=dev, generator=g)
    k[:, -16:] = ch_mean + 1.7 * q[:, :1] + 0.4 * torch.randn(H, 16, D, device=dev, generator=g)
    return q.half(), k.half(), v.half()


def time_it(fn, reps=50, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps * 1e3  # us


def run(N, H, G, D, bits, reps, key_std=0.75, needles=24):
    q, k, v = synth_gpu(N, H, G, D, key_std=key_std, needles=needles)
    qq = q.reshape(1, H * G, 1, D)
    t_base = time_it(lambda: F.scaled_dot_product_attention(qq, k[None], v[None], enable_gqa=True), reps)
    o_exact = torch.stack([torch.softmax(q[h].float() @ k[h].float().T / D ** 0.5, -1) @ v[h].float()
                           for h in range(H)])
    res = {"N": N, "H": H, "G": G, "base_us": t_base}
    for tier, budget, split in (("vram", -1, False), ("ddr5", 0, False), ("ddr5v", 0, True)):
        cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N + 256, bits=bits,
                          vram_budget_mb=budget, kv_split_tier=split)
        c = AdaBitFlashCache(cfg)
        c.append(0, k.data_ptr(), v.data_ptr(), N, N * D, D)
        out = torch.empty(H * G, D, device="cuda", dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        dec = lambda: c.decode(0, q.data_ptr(), out.data_ptr(), DTYPE_F32, stream=stream)  # noqa: E731
        t = time_it(dec, reps)
        st = c.stats(0)
        act = np.array(c.active_pages(0))
        cos = ref.cos_sim(out.reshape(H, G, D).cpu().numpy(), o_exact.cpu().numpy())
        pages = st["num_pages"]
        kp0 = 1024 if D == 64 else 2048                       # bytes of one K plane per page
        s1 = pages * H * (kp0 + 256)                          # KP0 + k deltas (L2)
        s2 = act.sum() * (bits * kp0 + bits * D * 16 + 512)   # K+V planes + deltas per active page
        if tier == "ddr5v":   # K planes from VRAM, V planes (+deltas) over PCIe
            kb = act.sum() * (bits * kp0 + 256)
            sol = (s1 / L2_BW + kb / VRAM_BW + (s2 - kb) / PCIE_BW) * 1e6
        else:
            sol = (s1 / L2_BW + s2 / (VRAM_BW if tier == "vram" else PCIE_BW)) * 1e6
        res[tier] = dict(us=t, cos=cos, active=float(act.mean() / max(pages, 1)), sol_pct=100 * sol / t,
                         vram_pages=st["vram_pages"], host_pages=st["host_pages"])
        c.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[16384, 32768, 65536, 131072, 262144])
    ap.add_argument("--heads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--key-std", type=float, default=0.75, help="noise of non-matching keys (lower = sparser attention)")
    ap.add_argument("--needles", type=int, default=24, help="planted matching keys per query head")
    a = ap.parse_args()
    print(f"bits={a.bits} G={a.G} D={a.D} | times are per layer (all KV heads, one launch)")
    hdr = (f"{'H':>2} {'N':>7} | {'FP16 SDPA':>10} | {'ABF VRAM':>9} {'x':>6} {'SOL%':>5} | "
           f"{'ABF DDR5':>9} {'x':>6} {'SOL%':>5} | {'K VRAM+V DDR5':>13} {'SOL%':>5} | {'active':>6} | {'CosSim':>7}")
    print(hdr)
    print("-" * len(hdr))
    for H in a.heads:
        for N in a.ctx:
            r = run(N, H, a.G, a.D, a.bits, a.reps, a.key_std, a.needles)
            vr, dr, sr = r["vram"], r["ddr5"], r["ddr5v"]
            print(f"{H:>2} {N:>7} | {r['base_us']:8.1f}us | {vr['us']:7.1f}us {r['base_us']/vr['us']:5.1f}x {vr['sol_pct']:4.0f}% | "
                  f"{dr['us']:7.1f}us {r['base_us']/dr['us']:5.1f}x {dr['sol_pct']:4.0f}% | {sr['us']:11.1f}us {sr['sol_pct']:4.0f}% | "
                  f"{100*vr['active']:5.1f}% | {vr['cos']:.5f}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
