"""4-tier paged bit-plane KV cache (Python front-end of libadabitflash.so).

Tiers per layer / KV head:
  * L2-pinned : 1-bit K plane-0 of every sealed 128-token page (stage-1 screener)
  * VRAM      : hot page blocks (B-bit K planes + transposed V planes)
  * DDR5      : cold page blocks in pinned, device-mapped host memory (zero-copy)
  * Tail      : the newest 1..128 tokens kept exact in FP16/BF16

Auto-tiering: the VRAM page pool is capped at ``vram_budget_mb`` (default: free VRAM
minus ``vram_headroom_mb``); beyond it the "recent-hot" policy demotes the oldest
non-sink VRAM page to DDR5 so recent pages stay in VRAM.

All tensor arguments are raw device addresses (ints) so the module has no
framework dependency; see :mod:`adabitflash.integrations.torch_op` for PyTorch.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from pathlib import Path

DTYPE_F32, DTYPE_F16, DTYPE_BF16 = 0, 1, 2
TIER_RECENT_HOT, TIER_FIRST_FIT = 0, 1
_DTYPES = {"float32": DTYPE_F32, "float16": DTYPE_F16, "bfloat16": DTYPE_BF16}


class AbfConfig(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_int), ("num_q_heads", ctypes.c_int), ("num_kv_heads", ctypes.c_int),
        ("head_dim", ctypes.c_int), ("max_seq", ctypes.c_int), ("default_bits", ctypes.c_int),
        ("layer_bits", ctypes.POINTER(ctypes.c_int)), ("act_dtype", ctypes.c_int),
        ("vram_budget_mb", ctypes.c_longlong), ("vram_headroom_mb", ctypes.c_longlong),
        ("host_budget_mb", ctypes.c_longlong), ("softmax_scale", ctypes.c_float), ("tau", ctypes.c_float),
        ("z_sigma", ctypes.c_float), ("dense", ctypes.c_int), ("tier_policy", ctypes.c_int), ("pin_l2", ctypes.c_int),
        ("tail_pages", ctypes.c_int), ("auto_dense_ratio", ctypes.c_float),
        ("vram_headroom_dynamic", ctypes.c_int), ("kv_split_tier", ctypes.c_int),
    ]


class AbfStats(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.c_longlong), ("num_pages", ctypes.c_int), ("tail_len", ctypes.c_int), ("bits", ctypes.c_int),
        ("ctas_per_head", ctypes.c_int), ("vram_pages", ctypes.c_longlong), ("host_pages", ctypes.c_longlong),
        ("vram_pool_bytes", ctypes.c_longlong), ("host_pool_bytes", ctypes.c_longlong),
        ("fixed_vram_bytes", ctypes.c_longlong), ("demotions", ctypes.c_longlong),
        ("k_host_pages", ctypes.c_longlong),
    ]

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name, _ in self._fields_}


def _find_lib() -> Path:
    cands = [os.environ.get("ABF_LIB", ""), Path(__file__).parent / "lib" / "libadabitflash.so",
             Path(__file__).parent.parent / "build" / "libadabitflash.so"]
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    raise OSError("libadabitflash.so not found: build it with `cmake -S csrc -B build && cmake --build build` "
                  "or set ABF_LIB")


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(_find_lib()))
        vp, i, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        L.abf_config_init.argtypes = [ctypes.POINTER(AbfConfig)]
        L.abf_config_init.restype = None
        L.abf_cache_create_ex.argtypes = [ctypes.POINTER(AbfConfig), ctypes.POINTER(vp)]
        L.abf_append_kv.argtypes = [vp, i, vp, vp, i, ll, ll, vp]
        L.abf_decode_attention_ex.argtypes = [vp, i, vp, ll, vp, i, vp]
        L.abf_prefill_attention.argtypes = [vp, i, vp, ll, ll, i, vp, ll, ll, i, vp]
        L.abf_prefill_attention_kv.argtypes = [vp, i, vp, ll, ll, i, vp, vp, ll, ll, vp, ll, ll, i, vp]
        L.abf_prefetch_layer.argtypes = [vp, i, vp]
        L.abf_last_active_pages.argtypes = [vp, i, ctypes.POINTER(ctypes.c_int)]
        L.abf_cache_stats.argtypes = [vp, i, ctypes.POINTER(AbfStats)]
        L.abf_cache_reset.argtypes = [vp]
        L.abf_cache_destroy.argtypes = [vp]
        L.abf_cache_destroy.restype = None
        L.abf_last_error.restype = ctypes.c_char_p
        L.abf_param_struct_size.argtypes = [i]
        L.abf_param_struct_size.restype = ctypes.c_size_t
        if L.abf_param_struct_size(3) != ctypes.sizeof(AbfConfig) or L.abf_param_struct_size(4) != ctypes.sizeof(AbfStats):
            raise OSError("libadabitflash.so ABI does not match adabitflash/cache.py (rebuild the library)")
        _LIB = L
    return _LIB


class AbfError(RuntimeError):
    pass


def _check(rc: int, what: str):
    if rc != 0:
        raise AbfError(f"{what} failed ({rc}): {lib().abf_last_error().decode(errors='replace')}")


@dataclass
class CacheConfig:
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    max_seq: int
    bits: int = 6                      # 6 = "6bit_lossless", 4 = "4bit_fast"
    layer_bits: list[int] | None = None  # adaptive precision per layer
    dtype: str = "float16"             # activation dtype of K/V/Q: float16 | bfloat16
    vram_budget_mb: int = -1
    vram_headroom_mb: int = 512
    host_budget_mb: int = 12288
    softmax_scale: float = 0.0
    tau: float = 8.0
    z_sigma: float = 4.0
    dense: bool = False
    tier_policy: int = TIER_RECENT_HOT
    pin_l2: bool = True
    tail_pages: int = 1                # exact recent window = tail_pages * 128 tokens
    auto_dense_ratio: float = 0.9      # >ratio pages kept by screening -> layer decodes densely
    vram_headroom_dynamic: bool = True  # re-check free VRAM before each pool growth
    kv_split_tier: bool = False        # K planes always in VRAM, only V planes tiered to DDR5
    extra: dict = field(default_factory=dict)

    @staticmethod
    def adaptive_bits(num_layers: int, sensitive: tuple[int, ...] = ()) -> list[int]:
        """6-bit for the first/last layer and any `sensitive` layers, 4-bit elsewhere."""
        hi = {0, num_layers - 1, *sensitive}
        return [6 if l in hi else 4 for l in range(num_layers)]


class AdaBitFlashCache:
    """Owns one libadabitflash cache. Pointers are CUDA device addresses (ints)."""

    def __init__(self, cfg: CacheConfig):
        from . import driver
        driver.device()  # make the primary context current (shared with torch)
        self.cfg = cfg
        c = AbfConfig()
        lib().abf_config_init(ctypes.byref(c))
        c.num_layers, c.num_q_heads, c.num_kv_heads = cfg.num_layers, cfg.num_q_heads, cfg.num_kv_heads
        c.head_dim, c.max_seq, c.default_bits = cfg.head_dim, cfg.max_seq, cfg.bits
        self._lb = None
        if cfg.layer_bits is not None:
            self._lb = (ctypes.c_int * cfg.num_layers)(*cfg.layer_bits)
            c.layer_bits = self._lb
        c.act_dtype = _DTYPES[cfg.dtype]
        c.vram_budget_mb, c.vram_headroom_mb, c.host_budget_mb = cfg.vram_budget_mb, cfg.vram_headroom_mb, cfg.host_budget_mb
        c.softmax_scale, c.tau, c.z_sigma = cfg.softmax_scale, cfg.tau, cfg.z_sigma
        c.dense, c.tier_policy, c.pin_l2 = int(cfg.dense), cfg.tier_policy, int(cfg.pin_l2)
        c.tail_pages = cfg.tail_pages
        c.auto_dense_ratio = cfg.auto_dense_ratio
        c.vram_headroom_dynamic = int(cfg.vram_headroom_dynamic)
        c.kv_split_tier = int(cfg.kv_split_tier)
        h = ctypes.c_void_p()
        _check(lib().abf_cache_create_ex(ctypes.byref(c), ctypes.byref(h)), "abf_cache_create_ex")
        self._h = h
        self.G = cfg.num_q_heads // cfg.num_kv_heads

    # -- data path ---------------------------------------------------------
    def append(self, layer: int, k_ptr: int, v_ptr: int, n_tokens: int, head_stride: int, tok_stride: int,
               stream: int = 0):
        _check(lib().abf_append_kv(self._h, layer, k_ptr, v_ptr, n_tokens, head_stride, tok_stride, stream),
               "abf_append_kv")

    def decode(self, layer: int, q_ptr: int, out_ptr: int, out_dtype: int = DTYPE_F32,
               q_head_stride: int | None = None, stream: int = 0):
        qs = self.cfg.head_dim if q_head_stride is None else q_head_stride
        _check(lib().abf_decode_attention_ex(self._h, layer, q_ptr, qs, out_ptr, out_dtype, stream),
               "abf_decode_attention")

    def prefill(self, layer: int, q_ptr: int, q_head_stride: int, q_tok_stride: int, n_q: int, out_ptr: int,
                out_head_stride: int, out_tok_stride: int, out_dtype: int = DTYPE_F32, stream: int = 0):
        _check(lib().abf_prefill_attention(self._h, layer, q_ptr, q_head_stride, q_tok_stride, n_q, out_ptr,
                                           out_head_stride, out_tok_stride, out_dtype, stream),
               "abf_prefill_attention")

    def prefill_kv(self, layer: int, q_ptr: int, q_head_stride: int, q_tok_stride: int, n_q: int, k_ptr: int,
                   v_ptr: int, kv_head_stride: int, kv_tok_stride: int, out_ptr: int, out_head_stride: int,
                   out_tok_stride: int, out_dtype: int = DTYPE_F32, stream: int = 0):
        """Chunked prefill where the chunk's own keys/values (just appended) are used exactly."""
        _check(lib().abf_prefill_attention_kv(self._h, layer, q_ptr, q_head_stride, q_tok_stride, n_q, k_ptr, v_ptr,
                                              kv_head_stride, kv_tok_stride, out_ptr, out_head_stride,
                                              out_tok_stride, out_dtype, stream), "abf_prefill_attention_kv")

    def prefetch(self, layer: int, stream: int = 0):
        _check(lib().abf_prefetch_layer(self._h, layer, stream), "abf_prefetch_layer")

    # -- introspection -----------------------------------------------------
    def stats(self, layer: int = 0) -> dict:
        s = AbfStats()
        _check(lib().abf_cache_stats(self._h, layer, ctypes.byref(s)), "abf_cache_stats")
        return s.as_dict()

    def active_pages(self, layer: int) -> list[int]:
        """Per-KV-head pages refined by the most recent decode (synchronizes)."""
        arr = (ctypes.c_int * self.cfg.num_kv_heads)()
        _check(lib().abf_last_active_pages(self._h, layer, arr), "abf_last_active_pages")
        return list(arr)

    def seq_len(self, layer: int = 0) -> int:
        return int(self.stats(layer)["tokens"])

    def reset(self):
        _check(lib().abf_cache_reset(self._h), "abf_cache_reset")

    def close(self):
        if getattr(self, "_h", None):
            lib().abf_cache_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


Runtime = lib
