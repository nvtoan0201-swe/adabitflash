"""Weight-only bit-plane Linear layers (plan Phase 3, optional item).

``BitPlaneLinear`` stores each weight row as Hadamard-rotated 128-blocks with B bit-planes and one
fp16 delta per block (4.125 or 6.125 bits/weight). Decode-time inputs (few tokens) run the
bit-plane GEMV kernel directly on the packed weights; longer inputs (prefill) dequantize the
weight once into a shared scratch buffer and use cuBLAS. ``placement="ddr5"`` keeps the packed
weights in pinned, device-mapped host memory (zero-copy), so models larger than VRAM can still run.

    from adabitflash.integrations.bitplane_linear import quantize_model
    quantize_model(model, bits=6)            # replaces nn.Linear layers in place (not lm_head)
"""
from __future__ import annotations

import ctypes

import torch
from torch import nn

from .. import driver as drv
from ..reference import runtime_signs

_p, _i32, _i64 = ctypes.c_uint64, ctypes.c_int32, ctypes.c_int64
_DT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


class _WqEncode(ctypes.Structure):
    _fields_ = [("w", _p), ("planes", _p), ("delta", _p), ("signs", _p), ("out", _i32), ("inn", _i32),
                ("in_bf16", _i32), ("_pad", _i32)]


class _XRotate(ctypes.Structure):
    _fields_ = [("x", _p), ("xr", _p), ("signs", _p), ("ldx", _i64), ("M", _i32), ("inn", _i32),
                ("in_bf16", _i32), ("_pad", _i32)]


class _Gemv(ctypes.Structure):
    _fields_ = [("planes", _p), ("delta", _p), ("xr", _p), ("y", _p), ("bias", _p), ("ldy", _i64), ("M", _i32),
                ("out", _i32), ("inn", _i32), ("y_dtype", _i32)]


_SIGNS: dict[int, torch.Tensor] = {}
_SCRATCH: dict[torch.dtype, torch.Tensor] = {}
SCRATCH_BYTES = 64 << 20   # shared dequantization scratch per dtype (prefill path)


def _signs(device) -> torch.Tensor:
    key = device.index or 0
    if key not in _SIGNS:
        _SIGNS[key] = torch.from_numpy(runtime_signs(128)).to(device)
    return _SIGNS[key]


def _mod():
    return drv.module("gemv_bitplane.ptx")


def _stream():
    return torch.cuda.current_stream().cuda_stream


class BitPlaneLinear(nn.Module):
    """Drop-in for nn.Linear (in_features % 128 == 0) with bit-plane weights."""

    gemv_max_tokens = 4   # inputs with <= this many rows use the GEMV kernel

    def __init__(self, linear: nn.Linear, bits: int = 6, placement: str = "vram"):
        super().__init__()
        assert bits in (4, 6) and linear.in_features % 128 == 0
        drv.device()
        self.bits, self.in_features, self.out_features = bits, linear.in_features, linear.out_features
        self.dtype = linear.weight.dtype
        dev = linear.weight.device if linear.weight.is_cuda else torch.device("cuda")
        nblk = self.in_features // 128
        w = linear.weight.detach().to(dev).contiguous()   # CPU-resident layers are encoded one at a time
        n_planes = self.out_features * nblk * bits * 4
        self.placement = placement
        if placement == "ddr5":
            self._host = drv.MappedHostBuffer(n_planes * 4)
            planes_ptr = self._host.ptr
            self.planes = None
        else:
            self.planes = torch.empty(n_planes, dtype=torch.int32, device=dev)
            planes_ptr = self.planes.data_ptr()
        self._planes_ptr = planes_ptr
        self.delta = torch.empty(self.out_features * nblk, dtype=torch.float16, device=dev)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().to(dev).clone(),
                                                                   requires_grad=False)
        p = _WqEncode(w=w.data_ptr(), planes=planes_ptr, delta=self.delta.data_ptr(), signs=_signs(dev).data_ptr(),
                      out=self.out_features, inn=self.in_features, in_bf16=int(w.dtype == torch.bfloat16))
        items = self.out_features * nblk
        drv.launch(_mod().fn(f"abf_wq_encode_b{bits}"), ((items + 7) // 8,), (256,), p, _stream())
        torch.cuda.current_stream().synchronize()
        del w

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, bits={self.bits}, placement={self.placement}"

    def packed_bytes(self) -> int:
        return self.out_features * (self.in_features // 128) * (self.bits * 16 + 2)

    def _rows_per_chunk(self) -> int:
        return max(1, min(self.out_features, SCRATCH_BYTES // (self.in_features * 2)))

    def dequantize(self, row0: int = 0, rows: int | None = None) -> torch.Tensor:
        """Rows [row0, row0+rows) of the weight reconstruction in the layer dtype. The result lives in a
        shared scratch buffer (SCRATCH_BYTES) that the next call overwrites."""
        rows = self.out_features - row0 if rows is None else rows
        buf = _SCRATCH.get(self.dtype)
        need = rows * self.in_features
        if buf is None or buf.numel() < need:
            buf = _SCRATCH[self.dtype] = torch.empty(max(need, SCRATCH_BYTES // 2), dtype=self.dtype, device="cuda")
        out = buf[:need].view(rows, self.in_features)
        nblk = self.in_features // 128
        p = _WqEncode(w=out.data_ptr(), planes=self._planes_ptr + row0 * nblk * self.bits * 16,
                      delta=self.delta.data_ptr() + row0 * nblk * 2, signs=_signs(out.device).data_ptr(),
                      out=rows, inn=self.in_features, in_bf16=int(self.dtype == torch.bfloat16))
        drv.launch(_mod().fn(f"abf_wq_dequant_b{self.bits}"), ((rows * nblk + 7) // 8,), (256,), p, _stream())
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        M = x2.shape[0]
        if M > self.gemv_max_tokens:
            # prefill: dequantize row chunks into the shared scratch and run cuBLAS per chunk
            y = torch.empty(M, self.out_features, dtype=x.dtype, device=x.device)
            step = self._rows_per_chunk()
            for r0 in range(0, self.out_features, step):
                n = min(step, self.out_features - r0)
                torch.matmul(x2, self.dequantize(r0, n).t(), out=y[:, r0:r0 + n])
            if self.bias is not None:
                y += self.bias
            return y.reshape(*lead, self.out_features)
        x2 = x2.contiguous()
        xr = torch.empty(M, self.in_features, dtype=torch.float32, device=x.device)
        nblk = self.in_features // 128
        rp = _XRotate(x=x2.data_ptr(), xr=xr.data_ptr(), signs=_signs(x.device).data_ptr(), ldx=self.in_features,
                      M=M, inn=self.in_features, in_bf16=int(x.dtype == torch.bfloat16))
        s = _stream()
        drv.launch(_mod().fn("abf_x_rotate"), ((M * nblk + 7) // 8,), (256,), rp, s)
        y = torch.empty(M, self.out_features, dtype=x.dtype, device=x.device)
        gp = _Gemv(planes=self._planes_ptr, delta=self.delta.data_ptr(), xr=xr.data_ptr(), y=y.data_ptr(),
                   bias=0 if self.bias is None else self.bias.data_ptr(), ldy=self.out_features, M=M,
                   out=self.out_features, inn=self.in_features, y_dtype=_DT[x.dtype])
        drv.launch(_mod().fn(f"abf_gemv_b{self.bits}"), ((self.out_features + 7) // 8, M), (256,), gp, s)
        return y.reshape(*lead, self.out_features)


def quantize_model(model: nn.Module, bits: int = 6, placement: str = "vram", skip=("lm_head",),
                   lm_head_bits: int | None = None) -> dict:
    """Replace every eligible nn.Linear (in_features % 128 == 0, name not in `skip`) in place.
    Works on CPU-resident models too (layers are moved to the GPU one at a time while encoding).
    ``lm_head_bits`` additionally quantizes ``lm_head`` with its own bit-width."""
    stats = {"replaced": 0, "fp16_bytes": 0, "packed_bytes": 0}
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            is_head = "lm_head" in full
            eligible = isinstance(child, nn.Linear) and child.in_features % 128 == 0
            if eligible and (not any(s in full for s in skip) or (is_head and lm_head_bits)):
                q = BitPlaneLinear(child, bits=lm_head_bits if is_head and lm_head_bits else bits,
                                   placement=placement)
                stats["replaced"] += 1
                stats["fp16_bytes"] += child.weight.numel() * child.weight.element_size()
                stats["packed_bytes"] += q.packed_bytes()
                setattr(mod, child_name, q)
                del child
    torch.cuda.empty_cache()
    return stats
