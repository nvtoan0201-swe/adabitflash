"""Phase 2 exit criteria: full decode test matrix through the production runtime.

H_kv in {1,4,8} x G in {1,2,4,7,8} x D in {64,128} x N in {1,37,128,129,4097,32768,131072,262144}
(6-bit, pruning enabled) against exact FP32 attention, plus 4-bit / dense / bf16 spot checks.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from adabitflash import reference as ref  # noqa: E402
from adabitflash.cache import AdaBitFlashCache, CacheConfig, DTYPE_F32, DTYPE_BF16  # noqa: E402

pytestmark = pytest.mark.gpu

NS = [1, 37, 128, 129, 4097, 32768, 131072, 262144]
_COS_6BIT: list[float] = []
_COS_4BIT: list[float] = []


def synth(N, H, G, D, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(H, G, D, device="cuda", generator=g)
    mean = torch.zeros(H, 1, D, device="cuda")
    mean[:, :, torch.randint(0, D, (6,), generator=g, device="cuda")] = 10.0
    k = mean + 0.8 * torch.randn(H, N, D, device="cuda", generator=g)
    v = torch.randn(H, N, D, device="cuda", generator=g)
    k[:, : min(4, N)] = mean + 1.5 * q.mean(1, keepdim=True)
    if N > 300:
        pos = torch.randint(0, N, (16,), device="cuda", generator=g)
        k[:, pos] = mean + 2.0 * q[:, :1] + 0.4 * torch.randn(H, 16, D, device="cuda", generator=g)
    return q.half(), k.half(), v.half()


def exact(q, k, v):
    D = q.shape[-1]
    return torch.stack([torch.softmax(q[h].float() @ k[h].float().T / D ** 0.5, -1) @ v[h].float()
                        for h in range(q.shape[0])])


def run_case(H, G, D, N, bits=6, dense=False, dtype="float16", chunks=None, seed=0):
    q, k, v = synth(N, H, G, D, seed)
    if dtype == "bfloat16":
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, bits=bits,
                      dense=dense, dtype=dtype)
    with AdaBitFlashCache(cfg) as c:
        off = 0
        for n in chunks or [N]:
            c.append(0, k.data_ptr() + off * D * 2, v.data_ptr() + off * D * 2, n, N * D, D)
            off += n
        out = torch.empty(H * G, D, device="cuda", dtype=torch.float32)
        c.decode(0, q.data_ptr(), out.data_ptr(), DTYPE_F32)
        # bf16 output path through the same kernel
        out_bf = torch.empty(H * G, D, device="cuda", dtype=torch.bfloat16)
        c.decode(0, q.data_ptr(), out_bf.data_ptr(), DTYPE_BF16)
        torch.cuda.synchronize()
        st = c.stats(0)
    assert st["tokens"] == N
    assert st["num_pages"] * 128 + st["tail_len"] == N and 1 <= st["tail_len"] <= 128
    o = out.reshape(H, G, D)
    assert torch.isfinite(o).all()
    torch.testing.assert_close(out_bf.float(), out, atol=2e-2, rtol=2e-2)
    return ref.cos_sim(o.cpu().numpy(), exact(q, k, v).cpu().numpy())


@pytest.mark.parametrize("N", NS)
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("G", [1, 2, 4, 7, 8])
@pytest.mark.parametrize("H", [1, 4, 8])
def test_matrix_6bit(H, G, D, N):
    cos = run_case(H, G, D, N, seed=H * 100 + G * 10 + D + N % 97)
    _COS_6BIT.append(cos)
    assert cos > 0.99, cos  # per-case floor; the plan's 0.997 target is checked on the mean below


def test_matrix_6bit_mean():
    if len(_COS_6BIT) < 3 * 5 * 2 * len(NS):
        pytest.skip("run together with test_matrix_6bit")
    mean = float(np.mean(_COS_6BIT))
    print(f"6-bit matrix: mean CosSim {mean:.5f}, min {min(_COS_6BIT):.5f} over {len(_COS_6BIT)} cases")
    assert mean > 0.997, mean


@pytest.mark.parametrize("N", [129, 4097, 32768])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("G", [1, 4, 7])
def test_4bit_fast(G, D, N):
    cos = run_case(2, G, D, N, bits=4)
    _COS_4BIT.append(cos)
    assert cos > 0.95, cos


def test_4bit_fast_mean():
    if len(_COS_4BIT) < 18:
        pytest.skip("run together with test_4bit_fast")
    assert float(np.mean(_COS_4BIT)) > 0.972, np.mean(_COS_4BIT)


@pytest.mark.parametrize("N", [128, 5000])
def test_dense_and_bf16(N):
    assert run_case(2, 4, 128, N, dense=True) > 0.995
    assert run_case(2, 7, 64, N, dtype="bfloat16") > 0.99


def test_incremental_append_matches_bulk():
    """Token-by-token decode-style appends vs one bulk prefill append."""
    chunks = [300, 1, 1, 127, 1, 128, 129, 1, 512] + [1] * 60
    N = sum(chunks)
    assert run_case(2, 4, 128, N, chunks=chunks) > 0.995


def test_mixed_precision_layers_share_workspace():
    """Regression: 4-bit and 6-bit layers use different CTA counts but one barrier workspace."""
    H, G, D, N = 2, 7, 64, 5000
    q, k, v = synth(N, H, G, D, 3)
    cfg = CacheConfig(num_layers=4, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N + 64,
                      layer_bits=[6, 4, 6, 4])
    ex = exact(q, k, v).cpu().numpy()
    with AdaBitFlashCache(cfg) as c:
        for layer in range(4):
            c.append(layer, k.data_ptr(), v.data_ptr(), N, N * D, D)
        out = torch.empty(H * G, D, device="cuda")
        for it in range(50):
            for layer in (it % 4, (it + 1) % 4, (it * 3) % 4):
                c.decode(layer, q.data_ptr(), out.data_ptr(), DTYPE_F32)
        torch.cuda.synchronize()
        for layer in range(4):
            c.decode(layer, q.data_ptr(), out.data_ptr(), DTYPE_F32)
            torch.cuda.synchronize()
            assert ref.cos_sim(out.reshape(H, G, D).cpu().numpy(), ex) > (0.995 if layer % 2 == 0 else 0.95)


@pytest.mark.parametrize("tail_pages", [2, 8])
def test_exact_window(tail_pages):
    """Sliding exact window of tail_pages*128 tokens: bulk + token-by-token appends."""
    H, G, D = 2, 7, 64
    chunks = [5000, 1, 1, 700, 128, 1] + [1] * 300
    N = sum(chunks)
    q, k, v = synth(N, H, G, D, 11)
    cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, bits=4,
                      tail_pages=tail_pages)
    with AdaBitFlashCache(cfg) as c:
        off = 0
        for n in chunks:
            c.append(0, k.data_ptr() + off * D * 2, v.data_ptr() + off * D * 2, n, N * D, D)
            off += n
        st = c.stats(0)
        assert st["num_pages"] * 128 + st["tail_len"] == N
        assert tail_pages * 128 - 127 <= st["tail_len"] <= tail_pages * 128
        out = torch.empty(H * G, D, device="cuda")
        c.decode(0, q.data_ptr(), out.data_ptr(), DTYPE_F32)
        torch.cuda.synchronize()
    ex = exact(q, k, v).cpu().numpy()
    assert ref.cos_sim(out.reshape(H, G, D).cpu().numpy(), ex) > 0.95


def test_errors_are_reported_cleanly():
    from adabitflash.cache import AbfError
    with pytest.raises(AbfError, match="out of memory"):      # fixed metadata cannot fit in 6 GB
        AdaBitFlashCache(CacheConfig(num_layers=64, num_q_heads=64, num_kv_heads=8, head_dim=128,
                                     max_seq=1 << 26))
    with pytest.raises(AbfError, match="head_dim"):
        AdaBitFlashCache(CacheConfig(num_layers=1, num_q_heads=4, num_kv_heads=1, head_dim=96, max_seq=128))
    with AdaBitFlashCache(CacheConfig(num_layers=1, num_q_heads=4, num_kv_heads=1, head_dim=64,
                                      max_seq=256)) as c:
        k = torch.zeros(1, 512, 64, device="cuda", dtype=torch.float16)
        with pytest.raises(AbfError, match="max_seq"):
            c.append(0, k.data_ptr(), k.data_ptr(), 512, 512 * 64, 64)


@pytest.mark.parametrize("D", [64, 128])
def test_kv_split_tier(D):
    """K planes pinned in VRAM, V planes in zero-copy DDR5 (vram_budget 0): same results."""
    H, G, N = 4, 4, 20000
    q, k, v = synth(N, H, G, D, 21)
    outs = []
    for split, budget in ((False, -1), (True, 0)):
        cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, bits=6,
                          vram_budget_mb=budget, kv_split_tier=split)
        with AdaBitFlashCache(cfg) as c:
            c.append(0, k.data_ptr(), v.data_ptr(), N, N * D, D)
            out = torch.empty(H * G, D, device="cuda")
            c.decode(0, q.data_ptr(), out.data_ptr(), DTYPE_F32)
            torch.cuda.synchronize()
            st = c.stats(0)
        if split:
            assert st["k_host_pages"] == 0 and st["host_pages"] == st["num_pages"] and st["vram_pages"] == 0
        else:
            assert st["host_pages"] == 0
        outs.append(out)
    torch.testing.assert_close(outs[0], outs[1], atol=2e-5, rtol=1e-4)
