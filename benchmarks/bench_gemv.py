"""Weight-only bit-plane GEMV vs FP16 cuBLAS (batch-1 decode shapes).

    python benchmarks/bench_gemv.py
"""
from __future__ import annotations

import json

import torch

from adabitflash.integrations.bitplane_linear import BitPlaneLinear


def t_us(fn, reps=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps * 1e3


def main():
    shapes = {"qwen0.5b.mlp_up (896->4864)": (896, 4864), "qwen0.5b.mlp_down (4864->896)": (4864, 896),
              "llama8b.q_proj (4096->4096)": (4096, 4096), "llama8b.mlp_up (4096->14336)": (4096, 14336),
              "llama8b.mlp_down (14336->4096)": (14336, 4096)}
    for name, (inn, out) in shapes.items():
        lin = torch.nn.Linear(inn, out, bias=False, device="cuda", dtype=torch.float16)
        x = torch.randn(1, inn, device="cuda", dtype=torch.float16)
        r = {"layer": name, "fp16_us": round(t_us(lambda: lin(x)), 1),
             "fp16_GBps": round(inn * out * 2 / t_us(lambda: lin(x)) / 1e3, 1)}
        for bits in (6, 4):
            for place in ("vram", "ddr5"):
                q = BitPlaneLinear(lin, bits=bits, placement=place)
                us = t_us(lambda: q(x), reps=50 if place == "ddr5" else 200)
                r[f"b{bits}_{place}_us"] = round(us, 1)
                r[f"b{bits}_{place}_GBps"] = round(q.packed_bytes() / us / 1e3, 1)
                del q
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
