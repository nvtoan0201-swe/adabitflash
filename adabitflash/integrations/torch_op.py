"""PyTorch + HuggingFace Transformers integration.

* ``torch.ops.adabitflash.decode`` / ``torch.ops.adabitflash.prefill`` / ``torch.ops.adabitflash.append``:
  ``torch.library.custom_op`` wrappers (with fake kernels, so they trace under ``torch.compile``).
* :class:`AdaBitFlashHFCache`: a ``transformers.Cache`` whose layers store K/V in the bit-plane cache.
* ``attn_implementation="abf_bitplane"``: attention function that reads the cache
  (q_len == 1 -> bit-plane decode, q_len > 1 -> chunked bit-plane prefill).

Usage::

    from adabitflash.integrations.torch_op import AdaBitFlashHFCache, register
    register()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="abf_bitplane")
    cache = AdaBitFlashHFCache.from_model(model, max_seq=131072, bits=6)
    out = model.generate(ids, past_key_values=cache, max_new_tokens=64)

Batch size 1 only (the target is long-context single-stream decoding on small GPUs).
"""
from __future__ import annotations

import itertools

import torch

from ..cache import DTYPE_BF16, DTYPE_F16, DTYPE_F32, AdaBitFlashCache, CacheConfig

_DT = {torch.float32: DTYPE_F32, torch.float16: DTYPE_F16, torch.bfloat16: DTYPE_BF16}
_REGISTRY: dict[int, AdaBitFlashCache] = {}
_ACTIVE: dict[int, "AdaBitFlashHFCache"] = {}   # layer_idx -> cache that just received this layer's K/V
_IDS = itertools.count(1)


def _register_cache(c: AdaBitFlashCache) -> int:
    hid = next(_IDS)
    _REGISTRY[hid] = c
    return hid


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


# ---------------------------------------------------------------------------
# custom ops
# ---------------------------------------------------------------------------
@torch.library.custom_op("adabitflash::append", mutates_args=())
def abf_append(handle: int, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
    """k, v: [H, n, D] views (any head/token strides, unit dim stride)."""
    assert k.stride(-1) == 1 and v.stride(-1) == 1 and v.stride(0) == k.stride(0)
    assert k.shape[1] == 1 or v.stride(1) == k.stride(1)
    _REGISTRY[handle].append(layer, k.data_ptr(), v.data_ptr(), k.shape[1], k.stride(0), k.stride(1), _stream())


@torch.library.custom_op("adabitflash::decode", mutates_args=())
def abf_decode(handle: int, layer: int, q: torch.Tensor) -> torch.Tensor:
    """q: [Hq, D] (unit dim stride) -> attention output [Hq, D] in q.dtype."""
    assert q.stride(-1) == 1
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _REGISTRY[handle].decode(layer, q.data_ptr(), out.data_ptr(), _DT[q.dtype], q.stride(0), _stream())
    return out


@abf_decode.register_fake
def _(handle, layer, q):
    return torch.empty_like(q)


@torch.library.custom_op("adabitflash::prefill", mutates_args=())
def abf_prefill(handle: int, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q: [Hq, C, D] for the last C appended tokens, k/v: [H, C, D] those tokens' keys/values
    (attended exactly; older context comes from the bit-plane pages) -> output [C, Hq, D]."""
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride() == k.stride()
    Hq, C, D = q.shape
    out = torch.empty(C, Hq, D, dtype=q.dtype, device=q.device)
    _REGISTRY[handle].prefill_kv(layer, q.data_ptr(), q.stride(0), q.stride(1), C, k.data_ptr(), v.data_ptr(),
                                 k.stride(0), k.stride(1), out.data_ptr(), D, Hq * D, _DT[q.dtype], _stream())
    return out


@abf_prefill.register_fake
def _(handle, layer, q, k, v):
    return q.new_empty(q.shape[1], q.shape[0], q.shape[2])


# ---------------------------------------------------------------------------
# HuggingFace cache
# ---------------------------------------------------------------------------
try:
    from transformers.cache_utils import Cache, CacheLayerMixin
except ImportError:  # pragma: no cover
    Cache = object
    CacheLayerMixin = object


class AdaBitFlashLayer(CacheLayerMixin):
    is_compileable = False
    is_sliding = False

    def __init__(self, owner: "AdaBitFlashHFCache", layer_idx: int):
        super().__init__()
        self.owner = owner
        self.layer_idx = layer_idx
        self.seq_len = 0
        self.is_initialized = True

    def lazy_initialization(self, key_states, value_states):
        pass

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if key_states.shape[0] != 1:
            raise ValueError("AdaBitFlashHFCache supports batch size 1")
        k, v = key_states[0], value_states[0]            # [H, n, D]
        if v.stride(0) != k.stride(0) or (k.shape[1] > 1 and v.stride(1) != k.stride(1)) or k.stride(-1) != 1:
            k, v = k.contiguous(), v.contiguous()
        abf_append(self.owner.handle, self.layer_idx, k, v)
        _ACTIVE[self.layer_idx] = self.owner
        self.seq_len += k.shape[1]
        return key_states, value_states

    def get_mask_sizes(self, query_length: int):
        return self.seq_len + query_length, 0

    def get_seq_length(self) -> int:
        return self.seq_len

    def get_max_length(self) -> int:
        return self.owner.abf.cfg.max_seq

    def reset(self):
        self.seq_len = 0

    def offload(self):
        pass

    def prefetch(self):
        pass


class ExactLayer(AdaBitFlashLayer):
    """Precision escape hatch for hypersensitive layers (e.g. Qwen2.5 layer 0): keeps raw K/V
    (amortized-growth buffers) and attends with exact SDPA."""

    def __init__(self, owner: "AdaBitFlashHFCache", layer_idx: int):
        super().__init__(owner, layer_idx)
        self.k = self.v = None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if key_states.shape[0] != 1:
            raise ValueError("AdaBitFlashHFCache supports batch size 1")
        n = key_states.shape[2]
        need = self.seq_len + n
        if self.k is None or need > self.k.shape[2]:
            cap = min(max(need, 2 * (self.k.shape[2] if self.k is not None else 1024)), self.get_max_length())
            cap = max(cap, need)
            nk = key_states.new_empty(1, key_states.shape[1], cap, key_states.shape[3])
            nv = torch.empty_like(nk)
            if self.k is not None:
                nk[:, :, :self.seq_len] = self.k[:, :, :self.seq_len]
                nv[:, :, :self.seq_len] = self.v[:, :, :self.seq_len]
            self.k, self.v = nk, nv
        self.k[:, :, self.seq_len:need] = key_states
        self.v[:, :, self.seq_len:need] = value_states
        self.seq_len = need
        _ACTIVE[self.layer_idx] = self.owner
        return self.k[:, :, :need], self.v[:, :, :need]

    def reset(self):
        self.seq_len = 0


class AdaBitFlashHFCache(Cache):
    """``transformers`` cache backed by the 4-tier bit-plane KV store.

    ``exact_layers`` keep raw K/V (see :func:`calibrate_exact_layers`); all other layers use the
    bit-plane cache at ``bits`` / ``layer_bits`` precision.
    """

    def __init__(self, cfg: CacheConfig, exact_layers=(), prefetch_next_layer: bool = False):
        self.abf = AdaBitFlashCache(cfg)
        self.handle = _register_cache(self.abf)
        self.exact_layers = frozenset(exact_layers)
        # Cross-layer L2 warm-up: while layer l decodes, a side stream prefetches layer l+1's
        # 1-bit K plane (a pure cache hint, so no synchronization with the main stream is needed).
        # Off by default: it only helps when the screener runs (sparse attention) and costs one
        # extra launch per layer (measured -1.5% tok/s on Qwen2.5-0.5B @64K, dense attention).
        self.prefetch_stream = torch.cuda.Stream() if prefetch_next_layer else None
        super().__init__(layers=[ExactLayer(self, i) if i in self.exact_layers else AdaBitFlashLayer(self, i)
                                 for i in range(cfg.num_layers)])
        self.offloading = False

    @classmethod
    def from_model(cls, model, max_seq: int, bits: int = 6, layer_bits=None, exact_layers=(),
                   prefetch_next_layer: bool = False, **kw) -> "AdaBitFlashHFCache":
        c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        dtype = {torch.float16: "float16", torch.bfloat16: "bfloat16"}[model.dtype]
        if kw.get("vram_budget_mb", -1) < 0:
            # PyTorch's caching allocator keeps freed blocks reserved, which the driver reports as
            # used; size the page pool once from what is really free and disable the dynamic check.
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            headroom = kw.get("vram_headroom_mb", 1536)
            kw["vram_budget_mb"] = max(0, free // 2**20 - headroom)
            kw.setdefault("vram_headroom_dynamic", False)
        cfg = CacheConfig(num_layers=c.num_hidden_layers, num_q_heads=c.num_attention_heads,
                          num_kv_heads=c.num_key_value_heads, head_dim=D, max_seq=max_seq, bits=bits,
                          layer_bits=layer_bits, dtype=dtype, **kw)
        return cls(cfg, exact_layers=exact_layers, prefetch_next_layer=prefetch_next_layer)

    def reset(self):
        self.abf.reset()
        for layer in self.layers:
            layer.reset()

    def close(self):
        _REGISTRY.pop(self.handle, None)
        self.abf.close()


# ---------------------------------------------------------------------------
# attention function + registration
# ---------------------------------------------------------------------------
def adabitflash_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """query [1, Hq, q_len, D] (post-RoPE). K/V were already appended by the cache layer."""
    cache = kwargs.get("past_key_values", None) or kwargs.get("cache", None) or _ACTIVE.get(module.layer_idx)
    if not isinstance(cache, AdaBitFlashHFCache):
        raise RuntimeError("attn_implementation='abf_bitplane' requires past_key_values=AdaBitFlashHFCache(...)")
    expect = 1.0 / query.shape[-1] ** 0.5 if not cache.abf.cfg.softmax_scale else cache.abf.cfg.softmax_scale
    if scaling is not None and abs(scaling - expect) > 1e-6:
        raise ValueError(f"model scaling {scaling} != cache softmax_scale {expect}; set CacheConfig.softmax_scale")
    if module.layer_idx in cache.exact_layers:
        return _exact_attention(query, key, value, scaling), None
    q = query[0]                                      # [Hq, q_len, D]
    if q.shape[1] == 1:
        nxt = module.layer_idx + 1
        if cache.prefetch_stream is not None and nxt < cache.abf.cfg.num_layers and nxt not in cache.exact_layers:
            cache.abf.prefetch(nxt, cache.prefetch_stream.cuda_stream)
        out = abf_decode(cache.handle, module.layer_idx, q[:, 0])
        return out[None, None], None                  # [1, 1, Hq, D]
    k, v = key[0], value[0]                           # this chunk's K/V (returned by the cache layer)
    if v.stride() != k.stride() or k.stride(-1) != 1:
        k, v = k.contiguous(), v.contiguous()
    return abf_prefill(cache.handle, module.layer_idx, q, k, v)[None], None   # [1, q_len, Hq, D]


def _exact_attention(query, key, value, scaling):
    """query [1,Hq,q,D], key/value [1,H,S,D] (full history, query = last q positions)."""
    ql, S = query.shape[2], key.shape[2]
    G = query.shape[1] // key.shape[1]
    if ql == 1:
        out = torch.nn.functional.scaled_dot_product_attention(query, key, value, scale=scaling, enable_gqa=True)
        return out.transpose(1, 2)
    # Explicit GQA expansion keeps SDPA on the memory-efficient backend (bool mask + enable_gqa
    # would fall back to the math path and materialize [Hq, q, S] scores).
    if G > 1:
        key, value = key.repeat_interleave(G, dim=1), value.repeat_interleave(G, dim=1)
    mask = torch.ones(ql, S, dtype=torch.bool, device=query.device).tril(diagonal=S - ql)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
                                         torch.nn.attention.SDPBackend.MATH]):
        out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling)
    return out.transpose(1, 2)


# ---------------------------------------------------------------------------
# sensitivity calibration
# ---------------------------------------------------------------------------
def _hadamard(D, device):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < D:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / D ** 0.5


def _bbw_quant(x, bits, signs, H, center=None):
    """Torch model of the bit-plane quantizer (rotation + per-token BBW), returns dequantized x."""
    clip = {4: 2.95, 6: 3.60}[bits]
    maxl = (1 << bits) - 1
    c = 0 if center is None else center
    r = ((x - c) * signs) @ H
    rms = r.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8
    delta = (clip * rms / maxl).half().float()
    u = ((r / delta + maxl) * 0.5).round().clamp(0, maxl)
    return ((delta * (2 * u - maxl)) @ H) * signs + c


@torch.no_grad()
def calibrate_exact_layers(model, input_ids, bits: int = 6, threshold: float = 0.995, n_queries: int = 64):
    """Runs one forward pass and returns (exact_layers, per_layer_cos).

    For every layer the last ``n_queries`` queries attend over all keys twice: exactly and with
    bit-plane-quantized K/V (rotation + centering as in the kernels). Layers whose mean output
    cosine similarity is below ``threshold`` should be kept exact.
    """
    import transformers
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    scores: dict[int, float] = {}

    def calib_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        D = query.shape[-1]
        G = query.shape[1] // key.shape[1]
        out = _exact_attention(query, key, value, scaling)
        Hm = _hadamard(D, query.device)
        signs = torch.where(torch.rand(D, generator=torch.Generator().manual_seed(0)) > 0.5, 1.0, -1.0).to(query.device)
        k, v = key[0].float(), value[0].float()
        kq = _bbw_quant(k, bits, signs, Hm, center=k.mean(1, keepdim=True))
        vq = _bbw_quant(v, bits, signs, Hm)
        q = query[0, :, -n_queries:].float()
        S, ql = k.shape[1], q.shape[1]
        mask = torch.ones(ql, S, dtype=torch.bool, device=q.device).tril(diagonal=S - ql)
        kk, vv = k.repeat_interleave(G, 0), v.repeat_interleave(G, 0)
        ref_o = torch.nn.functional.scaled_dot_product_attention(q, kk, vv, attn_mask=mask, scale=scaling)
        qo = torch.nn.functional.scaled_dot_product_attention(q, kq.repeat_interleave(G, 0), vq.repeat_interleave(G, 0),
                                                              attn_mask=mask, scale=scaling)
        scores[module.layer_idx] = torch.nn.functional.cosine_similarity(ref_o, qo, dim=-1).mean().item()
        return out, None

    AttentionInterface.register("abf_calibrate", calib_attn)
    AttentionMaskInterface.register("abf_calibrate", _no_mask)
    prev = model.config._attn_implementation
    model.set_attn_implementation("abf_calibrate")
    try:
        model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    finally:
        model.set_attn_implementation(prev)
    del transformers
    exact = sorted(l for l, c in scores.items() if c < threshold)
    return exact, dict(sorted(scores.items()))


@torch.no_grad()
def calibrate_precision(model, input_ids, thr6: float = 0.995, thr4: float = 0.99):
    """Adaptive per-layer precision: exact if even 6-bit is below ``thr6``, 6-bit if 4-bit is below
    ``thr4``, else 4-bit. Returns (exact_layers, layer_bits, report)."""
    ex6, cos6 = calibrate_exact_layers(model, input_ids, bits=6, threshold=thr6)
    _, cos4 = calibrate_exact_layers(model, input_ids, bits=4, threshold=thr4)
    layer_bits = [4 if cos4[l] >= thr4 else 6 for l in sorted(cos6)]
    report = {l: {"cos6": round(cos6[l], 5), "cos4": round(cos4[l], 5),
                  "mode": "exact" if l in ex6 else f"{layer_bits[l]}bit"} for l in sorted(cos6)}
    return ex6, layer_bits, report


def _no_mask(*args, **kwargs):
    return None


# NB: must not contain "flash" (transformers routes such names to FlashAttention hub kernels)
ATTN_NAME = "abf_bitplane"
_REGISTERED = False


def register():
    """Register ``attn_implementation="abf_bitplane"`` with transformers."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface
    AttentionInterface.register(ATTN_NAME, adabitflash_attention_forward)
    AttentionMaskInterface.register(ATTN_NAME, _no_mask)
    _REGISTERED = True
