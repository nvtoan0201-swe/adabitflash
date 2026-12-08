"""Weight-only bit-plane GEMV (plan Phase 3 optional item)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from adabitflash import reference as ref  # noqa: E402
from adabitflash.integrations.bitplane_linear import BitPlaneLinear  # noqa: E402

pytestmark = pytest.mark.gpu


def _ref_encode(w: np.ndarray, bits: int):
    """NumPy model of abf_wq_encode: per 128-block rotation + BBW (bit-exact)."""
    out, inn = w.shape
    sg = ref.runtime_signs(128)
    blocks = w.astype(np.float32).reshape(out, inn // 128, 128)
    r = ref.rotate((blocks * sg).astype(np.float32))
    u, d16, df = ref.bbw_encode(r, bits)
    planes = ref.planes_of(u, bits)          # [out, nblk, B, 4]
    w_hat_rot = df[..., None].astype(np.float64) * (2 * u - ((1 << bits) - 1))
    w_hat = (ref.fwht(w_hat_rot) / np.sqrt(128) * sg).reshape(out, inn)
    return planes, d16, w_hat


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_encode_bit_exact_and_gemv(bits, dtype):
    torch.manual_seed(bits)
    lin = torch.nn.Linear(896, 4864, bias=True, device="cuda", dtype=dtype)
    w = lin.weight.detach().float().cpu().numpy()
    w_act = lin.weight.detach().cpu().float().numpy()   # values exactly as stored in dtype
    q = BitPlaneLinear(lin, bits=bits)
    planes, d16, w_hat = _ref_encode(w_act, bits)
    np.testing.assert_array_equal(q.planes.cpu().numpy().view(np.uint32).reshape(planes.shape), planes)
    np.testing.assert_array_equal(q.delta.cpu().numpy().view(np.uint16), d16.reshape(-1))

    x = torch.randn(3, 896, device="cuda", dtype=dtype)
    y = q(x)                                                    # GEMV path (3 tokens)
    y_hat = x.double().cpu() @ torch.from_numpy(w_hat).T + lin.bias.double().cpu()
    torch.testing.assert_close(y.double().cpu(), y_hat, atol=0.02, rtol=0.02)
    # quantization error vs the original weights
    y_fp = lin(x).double().cpu()
    rel = ((y.double().cpu() - y_fp).norm() / y_fp.norm()).item()
    # theory (uniform BBW on Gaussian-like rows): clip*2/(2^B-1)/sqrt(12) = 3.3% (6-bit), 11.4% (4-bit)
    assert rel < (0.04 if bits == 6 else 0.13), rel
    # prefill path (dequantize + GEMM) agrees with the GEMV path
    xs = torch.randn(64, 896, device="cuda", dtype=dtype)
    torch.testing.assert_close(q(xs)[:3].float(), q(xs[:3]).float(), atol=0.05, rtol=0.05)
    np.testing.assert_allclose(q.dequantize().float().cpu().numpy(), w_hat, atol=0.01, rtol=0.01)


def test_ddr5_placement_matches_vram():
    torch.manual_seed(0)
    lin = torch.nn.Linear(1024, 2048, bias=False, device="cuda", dtype=torch.float16)
    a = BitPlaneLinear(lin, bits=6, placement="vram")
    b = BitPlaneLinear(lin, bits=6, placement="ddr5")
    x = torch.randn(1, 1024, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(a(x), b(x), atol=0, rtol=0)
