import numpy as np

def fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along last axis (power of 2)."""
    h = x.copy().astype(np.float32)
    d = h.shape[-1]
    step = 1
    while step < d:
        h = h.reshape(*h.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = np.concatenate([a + b, a - b], axis=-1).reshape(*x.shape)
        step *= 2
    return h / np.sqrt(d)

def bbw_encode(x_rot: np.ndarray, num_planes: int = 4, clip_sigma: float = 2.95):
    """
    Bipolar Binary-Weighted Bit-Plane Quantization (BBW-BP):
      x_hat(P) = gamma_P * delta * sum_{p=0}^{P-1} 2^{total-1-p} * b^{(p)},  b^{(p)} in {-1, +1}
    Stores ONLY ONE FP16 scale (delta) per token for all 4 bit-planes!
    """
    rms = np.sqrt(np.mean(x_rot ** 2, axis=-1, keepdims=True)) + 1e-8
    clip_val = clip_sigma * rms
    max_level = (1 << num_planes) - 1  # 15 for 4-bit
    delta = clip_val / max_level

    u_float = (x_rot / delta + max_level) * 0.5
    u = np.clip(np.round(u_float), 0, max_level).astype(np.int32)

    planes = np.empty((*x_rot.shape[:-1], num_planes, x_rot.shape[-1]), dtype=np.int8)
    for p in range(num_planes):
        shift = num_planes - 1 - p
        bit = (u >> shift) & 1
        planes[..., p, :] = (2 * bit - 1).astype(np.int8)

    return planes, delta[..., 0]

# Optimal closed-form Gaussian shrinkage factors gamma_P for truncated BBW prefix (clip_sigma=2.95, total=4)
# Derived analytically: E[Z * q_P(Z)] / E[q_P(Z)^2] for Z ~ N(0, 1)
GAMMA_OPT = {1: 0.5071, 2: 0.8080, 3: 0.9490, 4: 0.9960}

def bbw_reconstruct(planes, delta, use_planes: int, total_planes: int = 4):
    weights = np.array([1 << (total_planes - 1 - p) for p in range(use_planes)], dtype=np.float32)
    rec_int = np.einsum('p,...pd->...d', weights, planes[..., :use_planes, :].astype(np.float32))
    return (GAMMA_OPT[use_planes] * delta)[..., None] * rec_int

def simulate_realistic_llm_attention(N=32768, G=4, D=128, seed=42):
    """
    Realistic Llama-3 / Qwen-2.5 GQA long-context attention distribution:
    - Massive channel-wise mean shift & outliers in K (SmoothQuant / KIVI / SageAttn)
    - Attention Sinks (tokens 0..3) shared across heads + per-head sparse semantic matches + local window
    """
    rng = np.random.default_rng(seed)
    ch_mean = np.zeros(D, dtype=np.float32)
    outlier_idx = rng.choice(D, size=6, replace=False)
    ch_mean[outlier_idx] = rng.choice([-12.0, 12.0], size=6)
    ch_std = np.ones(D, dtype=np.float32) * 0.75
    ch_std[outlier_idx] = 1.6

    K = ch_mean[None, :] + rng.standard_normal((N, D)).astype(np.float32) * ch_std[None, :]
    V = rng.standard_normal((N, D)).astype(np.float32) * 1.0
    Q = rng.standard_normal((G, D)).astype(np.float32) * 1.0

    # Shared attention sinks (tokens 0..3): aligned with average query direction
    q_avg = Q.mean(axis=0)
    for idx in range(4):
        K[idx] = ch_mean + 1.8 * q_avg + 0.3 * rng.standard_normal(D)

    # Disjoint sparse semantic matches per GQA head (realistic retrieval / needle-in-haystack)
    pool = rng.choice(np.arange(64, N - 64), size=G * 24, replace=False).reshape(G, 24)
    for g in range(G):
        for idx in pool[g, :8]:
            K[idx] = ch_mean + 2.2 * Q[g] + 0.4 * rng.standard_normal(D)
        for idx in pool[g, 8:]:
            K[idx] = ch_mean + 1.5 * Q[g] + 0.5 * rng.standard_normal(D)
        # Recent local window tokens
        for idx in range(N - 16 + g * 4, N - 16 + (g + 1) * 4):
            K[idx] = ch_mean + 1.7 * Q[g] + 0.4 * rng.standard_normal(D)
    return Q, K, V

def exact_attention(Q, K, V):
    D = Q.shape[-1]
    logits = (Q @ K.T) / np.sqrt(D)
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return probs @ V, probs, logits

def main():
    N, G, D = 32768, 4, 128
    BLOCK = 64
    Q, K, V = simulate_realistic_llm_attention(N=N, G=G, D=D)
    O_exact, P_exact, _ = exact_attention(Q, K, V)

    # 1. Exact Softmax-Invariant Channel Centering
    K_centered = K - K.mean(axis=0, keepdims=True)

    # 2. Random-Sign FWHT
    rng = np.random.default_rng(12345)
    signs = rng.choice([-1.0, 1.0], size=D).astype(np.float32)
    Q_rot = fwht_last_axis(Q * signs)
    K_rot = fwht_last_axis(K_centered * signs)
    V_rot = fwht_last_axis(V * signs)

    # 3. BBW Bit-Plane Encoding (4 planes, 1 FP16 delta per token)
    q_planes, q_delta = bbw_encode(Q_rot, num_planes=4)
    k_planes, k_delta = bbw_encode(K_rot, num_planes=4)
    v_planes, v_delta = bbw_encode(V_rot, num_planes=4)

    Q_4b = bbw_reconstruct(q_planes, q_delta, use_planes=4)
    V_4b = bbw_reconstruct(v_planes, v_delta, use_planes=4)

    print("=== 1. Full Dense BBW Bit-Plane Accuracy (N=32,768, GQA G=4, D=128) ===")
    for P_k in [1, 2, 3, 4]:
        K_pb = bbw_reconstruct(k_planes, k_delta, use_planes=P_k)
        logits = (Q_4b @ K_pb.T) / np.sqrt(D)
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
        O_approx = fwht_last_axis(probs @ V_4b) * signs
        cos = np.mean([np.dot(O_exact[g], O_approx[g]) / (np.linalg.norm(O_exact[g]) * np.linalg.norm(O_approx[g])) for g in range(G)])
        rel_l2 = np.linalg.norm(O_exact - O_approx) / np.linalg.norm(O_exact)
        print(f"  K={P_k}-bit BBW + V=4-bit BBW -> Cosine Sim: {cos:.6f} | Rel L2 Err: {rel_l2:.5f}")

    # 4. AdaBitFlash Progressive 2-Stage Pruning (Stage-1 L2 Screener -> Stage-2 Exact 4-bit Refinement)
    K_4b = bbw_reconstruct(k_planes, k_delta, use_planes=4)
    S_4b = (Q_4b @ K_4b.T) / np.sqrt(D)
    q_norms = np.linalg.norm(Q_4b, axis=-1, keepdims=True)
    num_blocks = N // BLOCK

    for P_screen in [1, 2]:
        K_scr = bbw_reconstruct(k_planes, k_delta, use_planes=P_screen)
        res_norms = np.linalg.norm(K_rot - K_scr, axis=-1)
        res_blk_max = res_norms.reshape(num_blocks, BLOCK).max(axis=1)
        err_std_blk = (q_norms / D) * res_blk_max[None, :]

        S_scr = (Q_4b @ K_scr.T) / np.sqrt(D)
        S_scr_blk_max = S_scr.reshape(G, num_blocks, BLOCK).max(axis=-1)

        # Anchor-Exact Max: refine top-1 block per head FIRST to get exact m_anchor!
        top1_blk = np.argmax(S_scr_blk_max, axis=-1)
        m_anchor = np.array([S_4b[g, top1_blk[g]*BLOCK:(top1_blk[g]+1)*BLOCK].max() for g in range(G)])[:, None]

        print(f"\n=== 2. AdaBitFlash Progressive Pruning (Stage-1 L2 = {P_screen}-bit, Stage-2 = 4-bit) ===")
        for z_sigma, tau in [(4.5, 9.0), (4.0, 8.0), (3.5, 7.0), (3.0, 6.0)]:
            U_blk = S_scr_blk_max + z_sigma * err_std_blk
            active = U_blk >= (m_anchor - tau)
            active[:, 0] = True
            active[:, -1] = True
            for g in range(G):
                active[g, top1_blk[g]] = True
            active_union = active.any(axis=0)
            active_ratio = active_union.mean()

            mask = np.repeat(active_union, BLOCK)
            S_s2 = S_4b[:, mask]
            S_s2 -= S_s2.max(axis=-1, keepdims=True)
            P_s2 = np.exp(S_s2)
            P_s2 /= P_s2.sum(axis=-1, keepdims=True)
            O_s2 = fwht_last_axis(P_s2 @ V_4b[mask]) * signs

            cos = np.mean([np.dot(O_exact[g], O_s2[g]) / (np.linalg.norm(O_exact[g]) * np.linalg.norm(O_s2[g])) for g in range(G)])
            rel_l2 = np.linalg.norm(O_exact - O_s2) / np.linalg.norm(O_exact)
            captured_mass = P_exact[:, mask].sum(axis=-1).mean()
            print(f"  z={z_sigma:.1f}, tau={tau:.1f} -> Active Blocks: {active_ratio*100:5.2f}% (Pruned {(1-active_ratio)*100:5.2f}%) | Mass: {captured_mass*100:6.3f}% | CosSim: {cos:.6f} | RelL2: {rel_l2:.5f}")

if __name__ == '__main__':
    main()
