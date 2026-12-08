"""NumPy reference implementation of the AdaBitFlash encoders and attention.

The encoders mirror the GPU kernels operation-by-operation in float32
(same FWHT stage order, same reduction trees, IEEE round-to-nearest on every
op), so GPU vs. reference comparisons are expected to be *bit-exact*.
"""
from __future__ import annotations

import numpy as np

PAGE = 128
CLIP = {4: np.float32(2.95), 6: np.float32(3.60)}
GAMMA1 = {4: np.float32(0.5071), 6: np.float32(0.43634)}
WQ_HI = {4: 1, 6: 4}
F32 = np.float32


def inv_sqrt_d(D: int) -> np.float32:
    return F32(1.0 / np.sqrt(D))


def signs_for(D: int, seed: int = 12345) -> np.ndarray:
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=D).astype(np.float32)


# ---------------------------------------------------------------------------
# Bit-exact float32 encoders
# ---------------------------------------------------------------------------
def fwht(x: np.ndarray) -> np.ndarray:
    """Unnormalized Walsh-Hadamard transform over the last axis, strides 1,2,..,D/2."""
    dt = np.float64 if np.asarray(x).dtype == np.float64 else np.float32
    h = np.ascontiguousarray(x, dtype=dt)
    D = h.shape[-1]
    s = 1
    while s < D:
        v = h.reshape(*h.shape[:-1], D // (2 * s), 2, s)
        a, b = v[..., 0, :], v[..., 1, :]
        h = np.stack([a + b, a - b], axis=-2).reshape(h.shape)
        s *= 2
    return h


def rotate(x: np.ndarray) -> np.ndarray:
    return (fwht(x) * inv_sqrt_d(x.shape[-1])).astype(np.float32)


def _xor_tree(acc: np.ndarray) -> np.ndarray:
    """Butterfly all-reduce over the trailing 32-lane axis (shfl.xor 16,8,4,2,1)."""
    lanes = np.arange(32)
    for m in (16, 8, 4, 2, 1):
        acc = (acc + acc[..., lanes ^ m]).astype(np.float32)
    return acc[..., 0]


def sumsq(r: np.ndarray) -> np.ndarray:
    D = r.shape[-1]
    rl = r.reshape(*r.shape[:-1], D // 32, 32)   # [.., e, lane] : dim = e*32 + lane
    acc = np.zeros(r.shape[:-1] + (32,), dtype=np.float32)
    for e in range(D // 32):
        acc = (acc + rl[..., e, :] * rl[..., e, :]).astype(np.float32)
    return _xor_tree(acc)


def bbw_encode(r: np.ndarray, B: int):
    """Returns (u levels int32 [...,D], delta16 uint16 [...], delta f32 [...])."""
    D = r.shape[-1]
    maxl = (1 << B) - 1
    mean = (sumsq(r) * F32(1.0 / D)).astype(np.float32)
    rms = (np.sqrt(mean).astype(np.float32) + F32(1e-8)).astype(np.float32)
    delta = ((CLIP[B] * rms).astype(np.float32) / F32(maxl)).astype(np.float32)
    with np.errstate(over="ignore"):
        h = delta.astype(np.float16).view(np.uint16).copy()
    mag = h & 0x7FFF
    h = np.where(mag > 0x7BFF, np.uint16(0x7BFF), h)
    h = np.where((h & 0x7FFF) < 0x0400, np.uint16(0x0400), h).astype(np.uint16)
    df = h.view(np.float16).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        t = (r / df[..., None]).astype(np.float32)
        t = (t + F32(maxl)).astype(np.float32)
        t = (t * F32(0.5)).astype(np.float32)
        u = np.clip(np.rint(t), 0, maxl).astype(np.int32)
    return u, h, df


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """bits [..., D] (0/1) -> [..., 4] uint32, bit i of word w = dim w*32+i; zero padded to 128 dims."""
    D = bits.shape[-1]
    if D < 128:
        bits = np.concatenate([bits, np.zeros(bits.shape[:-1] + (128 - D,), dtype=bits.dtype)], axis=-1)
    packed = np.packbits(bits.astype(np.uint8), axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view(np.uint32)


def planes_of(u: np.ndarray, B: int) -> np.ndarray:
    """u [..., D] -> packed planes [..., B, 4] uint32 (plane 0 = MSB)."""
    return np.stack([pack_bits((u >> (B - 1 - p)) & 1) for p in range(B)], axis=-2)


def recon_norm(u: np.ndarray, df: np.ndarray, B: int) -> np.ndarray:
    maxl = (1 << B) - 1
    s = ((2 * u.astype(np.int64) - maxl) ** 2).sum(-1)
    return (np.sqrt(s.astype(np.float32)).astype(np.float32) * df).astype(np.float32)


def encode_q(q: np.ndarray, signs: np.ndarray, B: int):
    """q [H, G, D] float (fp16 values) -> dict(qhi [H,T,16,4], qlo, qd [H,G], qn [H,G])."""
    H, G, D = q.shape
    T = (G + 3) // 4
    x = (q.astype(np.float32) * signs).astype(np.float32)
    r = rotate(x)
    u, h16, df = bbw_encode(r, B)
    pl = planes_of(u, B)              # [H, G, B, 4]
    qhi = np.zeros((H, T, 16, 4), np.uint32)
    qlo = np.zeros((H, T, 16, 4), np.uint32)
    for g in range(G):
        tile, hg = divmod(g, 4)
        for p in range(4):
            qhi[:, tile, p * 4 + hg] = pl[:, g, p]
        if B == 6:
            qlo[:, tile, hg] = pl[:, g, 4]
            qlo[:, tile, 8 + hg] = pl[:, g, 5]
    return dict(qhi=qhi, qlo=qlo, qd=df, qn=recon_norm(u, df, B), u=u)


def ncol_of(D: int) -> int:
    """K columns per page: one per token, or one per token pair (c, c+64) when D == 64."""
    return 64 if D == 64 else 128


def pack_k_columns(kpl: np.ndarray, D: int) -> np.ndarray:
    """Per-token planes [..., P*128, B, 4] -> page columns [..., P, B, NCOL, 4]."""
    lead = kpl.shape[:-3]
    P = kpl.shape[-3] // PAGE
    B = kpl.shape[-2]
    x = kpl.reshape(*lead, P, PAGE, B, 4)
    x = np.moveaxis(x, -3, -2)                       # [..., P, B, 128, 4]
    if D == 64:                                      # token c -> words 0-1, token c+64 -> words 2-3
        x = np.concatenate([x[..., :64, :2], x[..., 64:, :2]], axis=-1)
    return np.ascontiguousarray(x)


def swizzle_kp0(cols: np.ndarray) -> np.ndarray:
    """K plane-0 columns [..., P, NCOL, 4] -> [..., P, NCOL, 4] swizzled:
    slot q*32+lane = columns q*32+j*8+gid (j=0..3), word t."""
    lead = cols.shape[:-2]
    ncol = cols.shape[-2]
    x = cols.reshape(*lead, ncol // 32, 4, 8, 4)    # (quad, sub j, gid, t)
    x = np.moveaxis(x, -3, -1)                       # (quad, gid, t, j)
    return np.ascontiguousarray(x.reshape(*lead, ncol, 4))


def seal_pages(k: np.ndarray, v: np.ndarray, kmean: np.ndarray, signs: np.ndarray, B: int):
    """k, v [H, P*128, D] (fp16 values), kmean [H, D] -> all sealed arrays.

    Returns dict with kp0s [H,P,NCOL,4] u32, kblk [H,P,B,NCOL,4] u32, vblk [H,P,B,D,4] u32,
    kd16/vd16 [H,P*128] u16, rpage [H,P] f32 plus u levels for further checks.
    """
    H, N, D = k.shape
    P = N // PAGE
    maxl = (1 << B) - 1
    xk = ((k.astype(np.float32) - kmean[:, None, :]).astype(np.float32) * signs).astype(np.float32)
    rk = rotate(xk)
    uk, kd16, kdf = bbw_encode(rk, B)
    xv = (v.astype(np.float32) * signs).astype(np.float32)
    rv = rotate(xv)
    uv, vd16, vdf = bbw_encode(rv, B)

    kpl = planes_of(uk, B)                                # [H, N, B, 4]
    kblk = pack_k_columns(kpl, D)                         # [H, P, B, NCOL, 4]
    kp0s = swizzle_kp0(kblk[:, :, 0])                     # [H, P, NCOL, 4]
    # V: [H,P,B,D,4] with bit t of word w = token w*32+t
    vbits = np.stack([(uv >> (B - 1 - p)) & 1 for p in range(B)], axis=-2)  # [H,N,B,D]
    vbits = vbits.reshape(H, P, PAGE, B, D).transpose(0, 1, 3, 4, 2)          # [H,P,B,D,128]
    vblk = np.ascontiguousarray(np.packbits(vbits.astype(np.uint8), axis=-1, bitorder="little")).view(np.uint32)

    c0 = (GAMMA1[B] * F32(1.0)).astype(np.float32) * F32(1 << (B - 1))
    cp = (F32(c0) * kdf).astype(np.float32)
    bit0 = ((uk >> (B - 1)) & 1).astype(bool)
    res = (rk - np.where(bit0, cp[..., None], -cp[..., None])).astype(np.float32)
    rn = np.sqrt(sumsq(res)).astype(np.float32)
    rpage = rn.reshape(H, P, PAGE).max(-1)
    del maxl
    return dict(kp0s=kp0s, kblk=kblk, vblk=vblk, kd16=kd16, vd16=vd16, rpage=rpage,
                uk=uk, uv=uv, kdf=kdf, vdf=vdf)


# ---------------------------------------------------------------------------
# Float64 models of what the kernels compute
# ---------------------------------------------------------------------------
def exact_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float | None = None) -> np.ndarray:
    """q [H,G,D], k/v [H,N,D] -> [H,G,D] in float64."""
    D = q.shape[-1]
    scale = 1.0 / np.sqrt(D) if scale is None else scale
    q64, k64, v64 = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    s = np.einsum("hgd,hnd->hgn", q64, k64) * scale
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hgn,hnd->hgd", p, v64)


def quantized_attention(q, k, v, kmean, signs, B, scale=None):
    """Dense attention with sealed pages quantized exactly as the kernels do and the
    trailing (N % 128, or 128 if N % 128 == 0 and N > 0... see cache policy) tail exact.

    `k`/`v` are the full [H, N, D] histories; the archive is the first n_arch tokens
    where n_arch follows the lazy-seal policy (tail keeps 1..128 tokens).
    """
    H, N, D = k.shape
    G = q.shape[1]
    scale = 1.0 / np.sqrt(D) if scale is None else scale
    maxl = (1 << B) - 1
    n_tail = 0 if N == 0 else ((N - 1) % PAGE) + 1
    n_arch = N - n_tail
    enc = encode_q(q, signs, 6)   # the decode kernel always encodes queries with 6 bits
    qhat = enc["qd"][..., None].astype(np.float64) * (2 * enc["u"] - 63)          # rotated, [H,G,D]
    parts_s, parts_v = [], []
    if n_arch:
        sp = seal_pages(k[:, :n_arch], v[:, :n_arch], kmean, signs, B)
        khat = sp["kdf"][..., None].astype(np.float64) * (2 * sp["uk"] - maxl)
        vhat = sp["vdf"][..., None].astype(np.float64) * (2 * sp["uv"] - maxl)
        parts_s.append(np.einsum("hgd,hnd->hgn", qhat, khat) * scale)
        parts_v.append(("rot", vhat))
    if n_tail:
        kt = k[:, n_arch:].astype(np.float64) - kmean[:, None, :]
        parts_s.append(np.einsum("hgd,hnd->hgn", q.astype(np.float64), kt) * scale)
        parts_v.append(("raw", v[:, n_arch:].astype(np.float64)))
    s = np.concatenate(parts_s, -1)
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    out = np.zeros((H, G, D))
    if n_arch:
        o_rot = np.einsum("hgn,hnd->hgd", p[..., :n_arch], parts_v[0][1])
        out += fwht(o_rot.astype(np.float64)) / np.sqrt(D) * signs
    if n_tail:
        out += np.einsum("hgn,hnd->hgd", p[..., n_arch:], parts_v[-1][1])
    return out


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean cosine similarity over all leading rows."""
    a = a.reshape(-1, a.shape[-1]).astype(np.float64)
    b = b.reshape(-1, b.shape[-1]).astype(np.float64)
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30
    return float((num / den).mean())


def synth_kv(N: int, H: int, G: int, D: int, seed: int = 0):
    """Realistic long-context GQA statistics: channel outliers in K, attention sinks,
    per-head sparse semantic matches and a recent local window. Returns fp16 arrays
    q [H,G,D], k [H,N,D], v [H,N,D]."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((H, G, D)).astype(np.float32)
    k = np.empty((H, N, D), np.float32)
    v = rng.standard_normal((H, N, D)).astype(np.float32)
    for h in range(H):
        ch_mean = np.zeros(D, np.float32)
        out_idx = rng.choice(D, size=6, replace=False)
        ch_mean[out_idx] = rng.choice([-12.0, 12.0], size=6)
        ch_std = np.full(D, 0.75, np.float32)
        ch_std[out_idx] = 1.6
        k[h] = ch_mean + rng.standard_normal((N, D)).astype(np.float32) * ch_std
        qa = q[h].mean(0)
        for i in range(min(4, N)):
            k[h, i] = ch_mean + 1.8 * qa + 0.3 * rng.standard_normal(D)
        if N > 256:
            pool = rng.choice(np.arange(64, N - 64), size=min(G * 24, N - 128), replace=False)
            for g in range(G):
                sel = pool[g * 24:(g + 1) * 24] if len(pool) >= (g + 1) * 24 else pool[:0]
                for j, idx in enumerate(sel):
                    a, sd = (2.2, 0.4) if j < 8 else (1.5, 0.5)
                    k[h, idx] = ch_mean + a * q[h, g] + sd * rng.standard_normal(D)
        for g in range(G):
            for idx in range(max(0, N - 16 + (g % 4) * 4), max(0, N - 16 + (g % 4 + 1) * 4)):
                k[h, idx] = ch_mean + 1.7 * q[h, g] + 0.4 * rng.standard_normal(D)
    return q.astype(np.float16), k.astype(np.float16), v.astype(np.float16)


def runtime_signs(D: int) -> np.ndarray:
    """The +-1 sign vector generated by libadabitflash (xorshift64, see runtime)."""
    x = 0x9E3779B97F4A7C15
    m = (1 << 64) - 1
    out = np.empty(D, np.float32)
    for d in range(D):
        x ^= (x << 13) & m
        x ^= x >> 7
        x ^= (x << 17) & m
        out[d] = 1.0 if (x >> 11) & 1 else -1.0
    return out
