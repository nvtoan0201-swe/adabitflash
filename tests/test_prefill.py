"""Phase 3: chunked bit-plane prefill vs exact causal FP32 attention (CosSim > 0.995 at 6-bit)."""
import pytest

torch = pytest.importorskip("torch")

from adabitflash import reference as ref  # noqa: E402
from adabitflash.cache import AdaBitFlashCache, CacheConfig, DTYPE_F32  # noqa: E402

pytestmark = pytest.mark.gpu


def causal_exact(q, k, v, pos0):
    """q [Hq,C,D], k/v [H,N,D]; query i sits at absolute position pos0+i."""
    Hq, C, D = q.shape
    G = Hq // k.shape[0]
    N = k.shape[1]
    out = []
    mask = torch.arange(N, device=q.device)[None, :] > (pos0 + torch.arange(C, device=q.device))[:, None]
    for j in range(Hq):
        s = q[j].float() @ k[j // G].float().T / D ** 0.5
        out.append(torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ v[j // G].float())
    return torch.stack(out)


@pytest.mark.parametrize("bits", [6, 4])
@pytest.mark.parametrize("H,G,D", [(2, 7, 64), (8, 4, 128), (1, 1, 128), (4, 2, 64)])
@pytest.mark.parametrize("chunks", [[1000], [64, 200, 1, 777], [4096, 1024, 1024]])
def test_chunked_prefill(H, G, D, chunks, bits):
    N = sum(chunks)
    torch.manual_seed(N + D)
    q = torch.randn(H * G, N, D, device="cuda").half()
    k = (torch.randn(H, N, D, device="cuda") * 0.8 + 3.0 * (torch.rand(1, 1, D, device="cuda") > 0.95)).half()
    v = torch.randn(H, N, D, device="cuda").half()
    cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, bits=bits)
    cos_all = []
    with AdaBitFlashCache(cfg) as c:
        off = 0
        for C in chunks:
            c.append(0, k.data_ptr() + off * D * 2, v.data_ptr() + off * D * 2, C, N * D, D)
            out = torch.empty(H * G, C, D, device="cuda")
            qc = q[:, off:off + C].contiguous()
            c.prefill(0, qc.data_ptr(), C * D, D, C, out.data_ptr(), C * D, D, DTYPE_F32)
            torch.cuda.synchronize()
            ex = causal_exact(qc, k[:, :off + C], v[:, :off + C], off)
            assert torch.isfinite(out).all()
            cos_all.append(ref.cos_sim(out.cpu().numpy(), ex.cpu().numpy()))
            off += C
    assert min(cos_all) > (0.995 if bits == 6 else 0.97), cos_all


def test_prefill_output_strides_bf16():
    """Write straight into an HF-style [q_len, Hq, D] bf16 buffer."""
    H, G, D, N = 2, 7, 64, 700
    torch.manual_seed(0)
    q = torch.randn(N, H * G, D, device="cuda").bfloat16()      # [tok, head, D]
    k = torch.randn(N, H, D, device="cuda").bfloat16()
    v = torch.randn(N, H, D, device="cuda").bfloat16()
    cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, dtype="bfloat16")
    with AdaBitFlashCache(cfg) as c:
        c.append(0, k.data_ptr(), v.data_ptr(), N, D, H * D)
        out = torch.empty(N, H * G, D, device="cuda", dtype=torch.bfloat16)
        c.prefill(0, q.data_ptr(), D, H * G * D, N, out.data_ptr(), D, H * G * D, 2)
        torch.cuda.synchronize()
    ex = causal_exact(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), 0).transpose(0, 1)
    assert ref.cos_sim(out.float().cpu().numpy(), ex.cpu().numpy()) > 0.995


@pytest.mark.parametrize("tail_pages", [1, 4])
@pytest.mark.parametrize("bits", [6, 4])
@pytest.mark.parametrize("H,G,D", [(2, 7, 64), (8, 4, 128)])
def test_prefill_exact_chunk_window(H, G, D, bits, tail_pages):
    """prefill_kv: the chunk's own keys come from the exact K/V, so it is at least as accurate
    as the all-bit-plane path and exact when the whole context is one chunk."""
    chunks = [3000, 1500, 700]
    N = sum(chunks)
    torch.manual_seed(7)
    q = torch.randn(H * G, N, D, device="cuda").half()
    k = (torch.randn(H, N, D, device="cuda") * 0.8 + 3.0 * (torch.rand(1, 1, D, device="cuda") > 0.95)).half()
    v = torch.randn(H, N, D, device="cuda").half()
    cfg = CacheConfig(num_layers=1, num_q_heads=H * G, num_kv_heads=H, head_dim=D, max_seq=N, bits=bits,
                      tail_pages=tail_pages)
    with AdaBitFlashCache(cfg) as c:
        off = 0
        for i, C in enumerate(chunks):
            kp, vp = k.data_ptr() + off * D * 2, v.data_ptr() + off * D * 2
            c.append(0, kp, vp, C, N * D, D)
            qc = q[:, off:off + C].contiguous()
            o_kv = torch.empty(H * G, C, D, device="cuda")
            o_bp = torch.empty(H * G, C, D, device="cuda")
            c.prefill_kv(0, qc.data_ptr(), C * D, D, C, kp, vp, N * D, D, o_kv.data_ptr(), C * D, D, DTYPE_F32)
            c.prefill(0, qc.data_ptr(), C * D, D, C, o_bp.data_ptr(), C * D, D, DTYPE_F32)
            torch.cuda.synchronize()
            ex = causal_exact(qc, k[:, :off + C], v[:, :off + C], off).cpu().numpy()
            cos_kv = ref.cos_sim(o_kv.cpu().numpy(), ex)
            cos_bp = ref.cos_sim(o_bp.cpu().numpy(), ex)
            if i == 0:
                assert cos_kv > 0.9999, cos_kv          # nothing older than the chunk: exact
            assert cos_kv >= cos_bp - 1e-4, (cos_kv, cos_bp)
            off += C
