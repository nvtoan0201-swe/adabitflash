"""Phase 1 latency: query encoder and page sealer (CUDA-event timing, back-to-back launches)."""
from __future__ import annotations

import json

import numpy as np

from adabitflash import driver as drv
from adabitflash import reference as ref


def time_launches(fn, grid, block, params, reps=200):
    s = drv.Stream()
    for _ in range(10):
        drv.launch(fn, grid, block, params, s)
    e0, e1 = drv.Event(), drv.Event()
    e0.record(s)
    for _ in range(reps):
        drv.launch(fn, grid, block, params, s)
    e1.record(s)
    return e0.elapsed_ms(e1) / reps * 1e3  # us


def main():
    mod = drv.module("encode_q_kv.ptx")
    # launch floor: an empty kernel launched back-to-back the same way
    upd = drv.DeviceBuffer.zeros(64)

    class _Upd(drv.ctypes.Structure):
        _fields_ = [("blk_table", drv.ctypes.c_uint64), ("n", drv.ctypes.c_int32), ("_pad", drv.ctypes.c_int32),
                    ("idx", drv.ctypes.c_int32 * 64), ("val", drv.ctypes.c_uint64 * 64)]
    floor = time_launches(mod.fn("abf_update_ptrs"), (1,), (64,), _Upd(blk_table=upd.ptr, n=0))
    print(json.dumps({"empty_kernel_launch_floor_us": round(floor, 2)}), flush=True)
    for (H, G, D, B) in [(1, 4, 128, 6), (8, 4, 128, 6), (8, 4, 128, 4), (2, 7, 64, 6), (8, 8, 128, 6)]:
        T = (G + 3) // 4
        q = np.random.default_rng(0).standard_normal((H * G, D)).astype(np.float16)
        dq = drv.DeviceBuffer.from_array(q)
        ds = drv.DeviceBuffer.from_array(ref.signs_for(D))
        outs = [drv.DeviceBuffer.zeros(H * T * 256) for _ in range(2)] + [drv.DeviceBuffer.zeros(H * G * 4) for _ in range(2)]
        p = drv.EncodeQParams(q=dq.ptr, q_head_stride=D, signs=ds.ptr, qhi=outs[0].ptr, qlo=outs[1].ptr,
                              qd=outs[2].ptr, qn=outs[3].ptr, H=H, G=G, in_bf16=0)
        t_q = time_launches(mod.fn(f"abf_encode_q_b{B}_d{D}_t{T}"), (H,), (128,), p)

        # seal: one page (decode-time steady state) and 64 pages (prefill batch)
        res = {}
        for n_pages in (1, 64):
            N = n_pages * 128
            k = np.random.default_rng(1).standard_normal((H, N, D)).astype(np.float16)
            dk, dv = drv.DeviceBuffer.from_array(k), drv.DeviceBuffer.from_array(k)
            dkm = drv.DeviceBuffer.zeros(H * D * 4)
            ncol = ref.ncol_of(D)
            bufs = dict(kp0s=drv.DeviceBuffer.zeros(n_pages * H * ncol * 16), kd16=drv.DeviceBuffer.zeros(H * N * 2),
                        vd16=drv.DeviceBuffer.zeros(H * N * 2), rpage=drv.DeviceBuffer.zeros(H * n_pages * 4),
                        blk_table=drv.DeviceBuffer.zeros(n_pages * 16), state=drv.DeviceBuffer.zeros(16))
            pool = drv.DeviceBuffer.zeros(n_pages * H * drv.block_bytes(B, D))
            sp = drv.SealParams(k=dk.ptr, v=dv.ptr, head_stride=N * D, tok_stride=D, signs=ds.ptr, kmean=dkm.ptr,
                                **{k_: b.ptr for k_, b in bufs.items()}, n_pages=n_pages, page0=0, H=H,
                                P_max=n_pages, in_bf16=0, set_state=1, tail_after=0)
            for j in range(n_pages):
                sp.blk_ptr[2 * j] = pool.ptr + j * H * drv.block_bytes(B, D)
                sp.blk_ptr[2 * j + 1] = sp.blk_ptr[2 * j] + H * B * ncol * 16
            res[n_pages] = time_launches(mod.fn(f"abf_seal_b{B}_d{D}"), (n_pages, H, 2 * (2 if D == 64 else 4)), (256,), sp, reps=50)
        print(json.dumps({"H": H, "G": G, "D": D, "bits": B, "encode_q_us": round(t_q, 2),
                          "seal_1page_all_heads_us": round(res[1], 2),
                          "seal_64pages_us_per_page": round(res[64] / 64, 2),
                          "seal_amortized_us_per_token": round(res[1] / 128, 3)}), flush=True)


if __name__ == "__main__":
    main()
