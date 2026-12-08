"""Phase 1 exit criteria: on-GPU encoders are bit-exact (max_diff == 0) vs NumPy."""
import ctypes

import numpy as np
import pytest

from adabitflash import driver as drv
from adabitflash import reference as ref

pytestmark = pytest.mark.gpu


def _act(x: np.ndarray, bf16: bool):
    """Returns (uint16 storage, float32 values the GPU will see)."""
    x = x.astype(np.float32)
    if bf16:
        bits = (x.view(np.uint32) >> 16).astype(np.uint16)
        return bits, (bits.astype(np.uint32) << 16).view(np.float32)
    h = x.astype(np.float16)
    return h.view(np.uint16), h.astype(np.float32)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("G", [1, 2, 4, 7, 8])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("B", [4, 6])
def test_encode_q_bit_exact(B, D, G, bf16):
    H = 3
    T = (G + 3) // 4
    rng = np.random.default_rng(B * 1000 + D + G)
    q = rng.standard_normal((H, G, D)).astype(np.float32) * 2.0
    q[0, 0, :5] = 40.0  # outliers
    if G > 1:
        q[1, 1] = 0.0   # zero vector -> delta clamp path
    store, vals = _act(q, bf16)
    signs = ref.signs_for(D)
    exp = ref.encode_q(vals.reshape(H, G, D), signs, B)

    dq = drv.DeviceBuffer.from_array(store)
    ds = drv.DeviceBuffer.from_array(signs)
    dhi, dlo = drv.DeviceBuffer.zeros(H * T * 256), drv.DeviceBuffer.zeros(H * T * 256)
    dqd, dqn = drv.DeviceBuffer.zeros(H * G * 4), drv.DeviceBuffer.zeros(H * G * 4)
    p = drv.EncodeQParams(q=dq.ptr, q_head_stride=D, signs=ds.ptr, qhi=dhi.ptr, qlo=dlo.ptr, qd=dqd.ptr,
                          qn=dqn.ptr, H=H, G=G, in_bf16=int(bf16))
    fn = drv.module("encode_q_kv.ptx").fn(f"abf_encode_q_b{B}_d{D}_t{T}")
    drv.launch(fn, (H,), (128,), p)
    drv.device().synchronize()

    np.testing.assert_array_equal(dhi.download(np.uint32, (H, T, 16, 4)), exp["qhi"])
    if B == 6:
        np.testing.assert_array_equal(dlo.download(np.uint32, (H, T, 16, 4)), exp["qlo"])
    np.testing.assert_array_equal(dqd.download(np.float32, (H, G)).view(np.uint32), exp["qd"].view(np.uint32))
    np.testing.assert_array_equal(dqn.download(np.float32, (H, G)).view(np.uint32), exp["qn"].view(np.uint32))


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("B", [4, 6])
def test_seal_bit_exact(B, D, bf16):
    H, P, P_max, page0 = 2, 5, 8, 2
    N = P * 128
    q, k, v = ref.synth_kv(N, H, 4, D, seed=B + D)
    k = k.astype(np.float32); v = v.astype(np.float32)
    k[1, 7] = 0.0
    ks, kv = _act(k, bf16)
    vs, vv = _act(v, bf16)
    signs = ref.signs_for(D)
    kmean = kv.mean(1).astype(np.float32)
    exp = ref.seal_pages(kv, vv, kmean, signs, B)

    BLK = drv.block_bytes(B, D)
    # source laid out [tok][H][D] (HF-like interleave) to exercise strides
    src_k = np.ascontiguousarray(ks.transpose(1, 0, 2))
    src_v = np.ascontiguousarray(vs.transpose(1, 0, 2))
    dk, dv = drv.DeviceBuffer.from_array(src_k), drv.DeviceBuffer.from_array(src_v)
    ds, dkm = drv.DeviceBuffer.from_array(signs), drv.DeviceBuffer.from_array(kmean)
    NC = ref.ncol_of(D)
    dkp0 = drv.DeviceBuffer.zeros(H * P_max * NC * 16)
    dkd, dvd = drv.DeviceBuffer.zeros(H * P_max * 256), drv.DeviceBuffer.zeros(H * P_max * 256)
    drp = drv.DeviceBuffer.zeros(H * P_max * 4)
    dtab = drv.DeviceBuffer.zeros(P_max * 16)
    dstate = drv.DeviceBuffer.zeros(16)
    vram = drv.DeviceBuffer.zeros(P * H * BLK)
    host = drv.MappedHostBuffer(P * H * BLK)  # half the pages go to zero-copy DDR5
    ptrs = [(vram.ptr if j % 2 == 0 else host.ptr) + j * H * BLK for j in range(P)]
    kbytes_h = B * NC * 16                    # K part of the group first, then the V part
    p = drv.SealParams(k=dk.ptr, v=dv.ptr, head_stride=D, tok_stride=H * D, signs=ds.ptr, kmean=dkm.ptr,
                       kp0s=dkp0.ptr, kd16=dkd.ptr, vd16=dvd.ptr, rpage=drp.ptr, blk_table=dtab.ptr,
                       state=dstate.ptr, n_pages=P, page0=page0, H=H, P_max=P_max, in_bf16=int(bf16),
                       set_state=1, tail_after=17)
    for j, a in enumerate(ptrs):
        p.blk_ptr[2 * j] = a                     # K planes of all heads
        p.blk_ptr[2 * j + 1] = a + H * kbytes_h  # V planes of all heads
    drv.launch(drv.module("encode_q_kv.ptx").fn(f"abf_seal_b{B}_d{D}"), (P, H, 2 * (2 if D == 64 else 4)), (256,), p)
    drv.device().synchronize()

    sl = slice(page0, page0 + P)
    np.testing.assert_array_equal(dkp0.download(np.uint32, (P_max, H, NC, 4))[sl].transpose(1, 0, 2, 3), exp["kp0s"])
    np.testing.assert_array_equal(dkd.download(np.uint16, (H, P_max * 128))[:, page0 * 128:(page0 + P) * 128], exp["kd16"])
    np.testing.assert_array_equal(dvd.download(np.uint16, (H, P_max * 128))[:, page0 * 128:(page0 + P) * 128], exp["vd16"])
    np.testing.assert_array_equal(drp.download(np.float32, (H, P_max))[:, sl].view(np.uint32), exp["rpage"].view(np.uint32))
    tab = dtab.download(np.uint64, (P_max, 2))[sl]
    np.testing.assert_array_equal(tab[:, 0], np.array(ptrs, np.uint64))
    np.testing.assert_array_equal(tab[:, 1], np.array(ptrs, np.uint64) + H * kbytes_h)
    np.testing.assert_array_equal(dstate.download(np.uint32, (2,)), [page0 + P, 17])
    kbytes = B * NC * 16
    hv = host.view(np.uint8)
    for j in range(P):
        raw = vram.download(np.uint8, (H * BLK,), offset=j * H * BLK) if j % 2 == 0 else hv[j * H * BLK:(j + 1) * H * BLK]
        kpart = raw[:H * kbytes].reshape(H, kbytes)
        vpart = raw[H * kbytes:].reshape(H, BLK - kbytes)
        np.testing.assert_array_equal(kpart.view(np.uint32).reshape(H, B, NC, 4), exp["kblk"][:, j])
        np.testing.assert_array_equal(vpart.view(np.uint32).reshape(H, B, D, 4), exp["vblk"][:, j])


def test_param_struct_sizes():
    # Pointer-heavy structs: field order mismatches usually show up as size drift.
    assert ctypes.sizeof(drv.DecodeParams) == 20 * 8 + 8 * 4 + 4 * 4
    assert ctypes.sizeof(drv.SealParams) == 12 * 8 + 8 * 4 + 2 * 64 * 8


def test_runtime_struct_sizes_match():
    from adabitflash.cache import lib
    assert lib().abf_param_struct_size(0) == ctypes.sizeof(drv.DecodeParams)
    assert lib().abf_param_struct_size(1) == ctypes.sizeof(drv.SealParams)
    assert lib().abf_param_struct_size(2) == ctypes.sizeof(drv.PrefillParams)
