"""Thermal / power-throttling check (plan Phase 5.4).

Runs the DDR5-tier (zero-copy) decode of one full layer (Llama-3-8B attention geometry) in a
loop for --minutes, sampling per-minute latency, effective PCIe bandwidth, SM clock, temperature
and power. Pass criteria: the last minute keeps > 85% of the PCIe bandwidth measured by a
copy-engine probe at the start, and latency drifts < 10% between the first and last minute.

    python benchmarks/bench_thermal.py --minutes 10
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from adabitflash.cache import AdaBitFlashCache, CacheConfig, DTYPE_F32


def smi():
    out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(", ")
    return {"sm_mhz": int(out[0]), "temp_c": int(out[1]), "power_w": float(out[2])}


def pcie_probe_gbps(mb=256):
    """Host(pinned)->device copy bandwidth, the ceiling for zero-copy page reads."""
    h = torch.empty(mb << 20, dtype=torch.uint8, pin_memory=True)
    d = torch.empty_like(h, device="cuda")
    d.copy_(h, non_blocking=True)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(5):
        d.copy_(h, non_blocking=True)
    torch.cuda.synchronize()
    return 5 * h.numel() / (time.perf_counter() - t) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--ctx", type=int, default=131072)
    a = ap.parse_args()
    H, G, D, N = 8, 4, 128, a.ctx
    g = torch.Generator(device="cuda").manual_seed(0)
    k = (torch.randn(H, N, D, device="cuda", generator=g) * 0.8).half()
    v = torch.randn(H, N, D, device="cuda", generator=g).half()
    q = torch.randn(H * G, D, device="cuda", generator=g).half()
    cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, bits=6,
                      vram_budget_mb=0, dense=True)   # all pages in DDR5, every page read: worst case
    c = AdaBitFlashCache(cfg)
    c.append(0, k.data_ptr(), v.data_ptr(), N, N * D, D)
    del k, v
    out = torch.empty(H * G, D, device="cuda")
    st = c.stats(0)
    page_bytes = 6 * 2048 + 6 * D * 16 + 512
    bytes_per_decode = st["num_pages"] * H * page_bytes
    peak = pcie_probe_gbps()
    print(json.dumps({"pcie_copy_probe_GBps": round(peak, 2), "pages": st["num_pages"],
                      "MB_per_decode": round(bytes_per_decode / 2**20, 1)}), flush=True)
    rows = []
    t_end = time.time() + a.minutes * 60
    while time.time() < t_end:
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 60 and time.time() < t_end:
            for _ in range(10):
                c.decode(0, q.data_ptr(), out.data_ptr(), DTYPE_F32)
            torch.cuda.synchronize()
            n += 10
        dt = (time.perf_counter() - t0) / n
        r = {"minute": len(rows) + 1, "decode_ms": round(dt * 1e3, 3),
             "GBps": round(bytes_per_decode / dt / 1e9, 2), "pct_of_probe": round(100 * bytes_per_decode / dt / 1e9 / peak, 1),
             **smi()}
        rows.append(r)
        print(json.dumps(r), flush=True)
    first, last = rows[0], rows[-1]
    drift = 100 * (last["decode_ms"] - first["decode_ms"]) / first["decode_ms"]
    ok = last["pct_of_probe"] > 85 and abs(drift) < 10
    print(json.dumps({"latency_drift_pct": round(drift, 2), "last_minute_pct_of_probe": last["pct_of_probe"],
                      "pass": ok}))
    c.close()


if __name__ == "__main__":
    main()
