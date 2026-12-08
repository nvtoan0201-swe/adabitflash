"""Thin ctypes wrapper over the CUDA Driver API (libcuda.so only).

Used by the tests and benchmarks to drive individual kernels directly. The
production cache manager lives in the C++ runtime (libadabitflash.so) and is
wrapped by :mod:`adabitflash.cache`.

All contexts are the device *primary* context, so buffers interoperate with
PyTorch and with the C++ runtime in the same process.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

PTX_DIR = Path(__file__).resolve().parent / "ptx"

_cuda = ctypes.CDLL("libcuda.so.1")
CUresult = ctypes.c_int
CUdeviceptr = ctypes.c_uint64

_SIGS = {
    "cuInit": [ctypes.c_uint],
    "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
    "cuDeviceGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
    "cuDevicePrimaryCtxRetain": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
    "cuCtxSetCurrent": [ctypes.c_void_p],
    "cuCtxGetCurrent": [ctypes.POINTER(ctypes.c_void_p)],
    "cuCtxSetLimit": [ctypes.c_int, ctypes.c_size_t],
    "cuCtxSynchronize": [],
    "cuMemAlloc_v2": [ctypes.POINTER(CUdeviceptr), ctypes.c_size_t],
    "cuMemFree_v2": [CUdeviceptr],
    "cuMemcpyHtoD_v2": [CUdeviceptr, ctypes.c_void_p, ctypes.c_size_t],
    "cuMemcpyDtoH_v2": [ctypes.c_void_p, CUdeviceptr, ctypes.c_size_t],
    "cuMemsetD8_v2": [CUdeviceptr, ctypes.c_ubyte, ctypes.c_size_t],
    "cuMemHostAlloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint],
    "cuMemHostGetDevicePointer_v2": [ctypes.POINTER(CUdeviceptr), ctypes.c_void_p, ctypes.c_uint],
    "cuMemFreeHost": [ctypes.c_void_p],
    "cuMemGetInfo_v2": [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
    "cuModuleLoadDataEx": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_uint,
                           ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p)],
    "cuModuleGetFunction": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p],
    "cuModuleUnload": [ctypes.c_void_p],
    "cuFuncSetAttribute": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
    "cuOccupancyMaxActiveBlocksPerMultiprocessor": [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
                                                    ctypes.c_int, ctypes.c_size_t],
    "cuLaunchKernel": [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                       ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
    "cuLaunchCooperativeKernel": [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                  ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                  ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "cuStreamCreate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
    "cuStreamDestroy_v2": [ctypes.c_void_p],
    "cuStreamSynchronize": [ctypes.c_void_p],
    "cuStreamSetAttribute": [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p],
    "cuEventCreate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
    "cuEventRecord": [ctypes.c_void_p, ctypes.c_void_p],
    "cuEventSynchronize": [ctypes.c_void_p],
    "cuEventElapsedTime_v2": [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p],
    "cuEventDestroy_v2": [ctypes.c_void_p],
    "cuGetErrorString": [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
}
for _name, _args in _SIGS.items():
    _fn = getattr(_cuda, _name)
    _fn.argtypes = _args
    _fn.restype = CUresult

CU_MEMHOSTALLOC_PORTABLE = 0x01
CU_MEMHOSTALLOC_DEVICEMAP = 0x02
CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1


class CudaError(RuntimeError):
    pass


def check(err: int, what: str = "") -> None:
    if err != 0:
        s = ctypes.c_char_p()
        _cuda.cuGetErrorString(err, ctypes.byref(s))
        msg = s.value.decode() if s.value else "unknown"
        raise CudaError(f"CUDA error {err} ({msg}) in {what}")


# ---------------------------------------------------------------------------
# Context / device
# ---------------------------------------------------------------------------
_CTX = None


class Device:
    def __init__(self, ordinal: int = 0):
        check(_cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        check(_cuda.cuDeviceGet(ctypes.byref(dev), ordinal), "cuDeviceGet")
        self.dev = dev.value
        ctx = ctypes.c_void_p()
        check(_cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), self.dev), "primaryCtxRetain")
        check(_cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self.ctx = ctx
        self.sm_count = self.attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        self.cc = (self.attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
                   self.attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR))
        self.l2_bytes = self.attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
        self.max_persist_l2 = self.attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
        if self.cc < (8, 0):
            raise CudaError(f"AdaBitFlash needs compute capability >= 8.0, got {self.cc}")

    def attr(self, a: int) -> int:
        v = ctypes.c_int()
        check(_cuda.cuDeviceGetAttribute(ctypes.byref(v), a, self.dev), "attr")
        return v.value

    def make_current(self):
        check(_cuda.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def mem_info(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        check(_cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "memGetInfo")
        return free.value, total.value

    def synchronize(self):
        check(_cuda.cuCtxSynchronize(), "ctxSync")


def device() -> Device:
    global _CTX
    if _CTX is None:
        _CTX = Device(int(os.environ.get("ABF_DEVICE", "0")))
    else:
        _CTX.make_current()
    return _CTX


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class DeviceBuffer:
    """VRAM allocation. ``ptr`` is the device address (int)."""

    def __init__(self, nbytes: int):
        device()
        self.nbytes = max(int(nbytes), 1)
        p = CUdeviceptr()
        check(_cuda.cuMemAlloc_v2(ctypes.byref(p), self.nbytes), f"cuMemAlloc({self.nbytes})")
        self.ptr = p.value

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "DeviceBuffer":
        arr = np.ascontiguousarray(arr)
        b = cls(arr.nbytes)
        b.upload(arr)
        return b

    @classmethod
    def zeros(cls, nbytes: int) -> "DeviceBuffer":
        b = cls(nbytes)
        b.zero()
        return b

    def upload(self, arr: np.ndarray, offset: int = 0):
        arr = np.ascontiguousarray(arr)
        check(_cuda.cuMemcpyHtoD_v2(self.ptr + offset, arr.ctypes.data, arr.nbytes), "HtoD")

    def download(self, dtype, shape, offset: int = 0) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        check(_cuda.cuMemcpyDtoH_v2(out.ctypes.data, self.ptr + offset, out.nbytes), "DtoH")
        return out

    def zero(self):
        check(_cuda.cuMemsetD8_v2(self.ptr, 0, self.nbytes), "memset")

    def free(self):
        if self.ptr:
            _cuda.cuMemFree_v2(self.ptr)
            self.ptr = 0

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class MappedHostBuffer:
    """Pinned DDR5 allocation mapped into the GPU address space (zero-copy)."""

    def __init__(self, nbytes: int):
        device()
        self.nbytes = max(int(nbytes), 1)
        h = ctypes.c_void_p()
        check(_cuda.cuMemHostAlloc(ctypes.byref(h), self.nbytes,
                                   CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE), "hostAlloc")
        self.host = h
        d = CUdeviceptr()
        check(_cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(d), h, 0), "hostGetDevicePointer")
        self.ptr = d.value

    def view(self, dtype=np.uint8) -> np.ndarray:
        buf = (ctypes.c_ubyte * self.nbytes).from_address(self.host.value)
        return np.frombuffer(buf, dtype=np.uint8).view(dtype)

    def free(self):
        if self.host:
            _cuda.cuMemFreeHost(self.host)
            self.host = None
            self.ptr = 0

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Modules, launches, streams, events
# ---------------------------------------------------------------------------
class Module:
    def __init__(self, name_or_path: str):
        path = Path(name_or_path)
        if not path.is_absolute() and not path.exists():
            path = PTX_DIR / name_or_path
        src = path.read_bytes() + b"\0"
        mod = ctypes.c_void_p()
        log = ctypes.create_string_buffer(16384)
        opts = (ctypes.c_int * 2)(5, 6)  # ERROR_LOG_BUFFER, ERROR_LOG_BUFFER_SIZE_BYTES
        vals = (ctypes.c_void_p * 2)(ctypes.addressof(log), ctypes.c_void_p(len(log)))
        err = _cuda.cuModuleLoadDataEx(ctypes.byref(mod), src, 2, opts, vals)
        if err != 0:
            raise CudaError(f"PTX JIT of {path.name} failed ({err}):\n{log.value.decode(errors='replace')}")
        self.mod = mod
        self._fns: dict[str, ctypes.c_void_p] = {}

    def fn(self, name: str) -> ctypes.c_void_p:
        if name not in self._fns:
            f = ctypes.c_void_p()
            check(_cuda.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), name)
            _cuda.cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
            self._fns[name] = f
        return self._fns[name]


_MODULES: dict[str, Module] = {}


def module(name: str) -> Module:
    device()
    if name not in _MODULES:
        _MODULES[name] = Module(name)
    return _MODULES[name]


def occupancy(fn, block: int, smem: int = 0) -> int:
    n = ctypes.c_int()
    check(_cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), fn, block, smem), "occupancy")
    return n.value


def launch(fn, grid, block, params: ctypes.Structure, stream=None, cooperative: bool = False, smem: int = 0):
    grid = tuple(grid) + (1,) * (3 - len(grid))
    block = tuple(block) + (1,) * (3 - len(block))
    args = (ctypes.c_void_p * 1)(ctypes.addressof(params))
    s = stream.handle if isinstance(stream, Stream) else stream
    if cooperative:
        check(_cuda.cuLaunchCooperativeKernel(fn, *grid, *block, smem, s, args), "cooperative launch")
    else:
        check(_cuda.cuLaunchKernel(fn, *grid, *block, smem, s, args, None), "launch")


class Stream:
    def __init__(self):
        h = ctypes.c_void_p()
        check(_cuda.cuStreamCreate(ctypes.byref(h), 1), "streamCreate")  # non-blocking
        self.handle = h

    def synchronize(self):
        check(_cuda.cuStreamSynchronize(self.handle), "streamSync")

    def __del__(self):
        try:
            _cuda.cuStreamDestroy_v2(self.handle)
        except Exception:
            pass


class Event:
    def __init__(self):
        h = ctypes.c_void_p()
        check(_cuda.cuEventCreate(ctypes.byref(h), 0), "eventCreate")
        self.handle = h

    def record(self, stream=None):
        s = stream.handle if isinstance(stream, Stream) else stream
        check(_cuda.cuEventRecord(self.handle, s), "eventRecord")

    def elapsed_ms(self, end: "Event") -> float:
        check(_cuda.cuEventSynchronize(end.handle), "eventSync")
        ms = ctypes.c_float()
        check(_cuda.cuEventElapsedTime_v2(ctypes.byref(ms), self.handle, end.handle), "elapsed")
        return ms.value

    def __del__(self):
        try:
            _cuda.cuEventDestroy_v2(self.handle)
        except Exception:
            pass


class _AccessPolicyWindow(ctypes.Structure):
    _fields_ = [("base_ptr", ctypes.c_void_p), ("num_bytes", ctypes.c_size_t), ("hitRatio", ctypes.c_float),
                ("hitProp", ctypes.c_int), ("missProp", ctypes.c_int)]


class _StreamAttr(ctypes.Union):
    _fields_ = [("accessPolicyWindow", _AccessPolicyWindow), ("_pad", ctypes.c_uint64 * 8)]


def set_l2_persisting_window(stream: Stream, ptr: int, nbytes: int, persist_bytes: int | None = None):
    """Pin [ptr, ptr+nbytes) in the persisting L2 carve-out for kernels on ``stream``."""
    dev = device()
    limit = persist_bytes if persist_bytes is not None else dev.max_persist_l2
    check(_cuda.cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, limit), "setLimit(persisting L2)")
    attr = _StreamAttr()
    w = attr.accessPolicyWindow
    w.base_ptr = ctypes.c_void_p(ptr)
    w.num_bytes = min(nbytes, limit) if nbytes else 0
    w.hitRatio = min(1.0, limit / nbytes) if nbytes else 0.0
    w.hitProp = 2   # PERSISTING
    w.missProp = 1  # STREAMING
    check(_cuda.cuStreamSetAttribute(stream.handle, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, ctypes.byref(attr)),
          "setL2Window")


# ---------------------------------------------------------------------------
# Kernel parameter structs (mirror csrc/abf_params.h)
# ---------------------------------------------------------------------------
PAGE = 128
MAX_SEAL = 64
WS_PER_HEAD = 32
_p = ctypes.c_uint64  # every pointer travels as a 64-bit device address
_i64 = ctypes.c_int64
_i32 = ctypes.c_int32
_f32 = ctypes.c_float


class EncodeQParams(ctypes.Structure):
    _fields_ = [("q", _p), ("q_head_stride", _i64), ("signs", _p), ("qhi", _p), ("qlo", _p), ("qd", _p),
                ("qn", _p), ("H", _i32), ("G", _i32), ("in_bf16", _i32), ("_pad", _i32)]


class SealParams(ctypes.Structure):
    _fields_ = [("k", _p), ("v", _p), ("head_stride", _i64), ("tok_stride", _i64), ("signs", _p),
                ("kmean", _p), ("kp0s", _p), ("kd16", _p), ("vd16", _p), ("rpage", _p), ("blk_table", _p),
                ("state", _p), ("n_pages", _i32), ("page0", _i32), ("H", _i32), ("P_max", _i32),
                ("in_bf16", _i32), ("set_state", _i32), ("tail_after", _i32), ("_pad", _i32),
                ("blk_ptr", _p * (2 * MAX_SEAL))]


class KMeanParams(ctypes.Structure):
    _fields_ = [("k", _p), ("head_stride", _i64), ("tok_stride", _i64), ("kmean", _p), ("n", _i32),
                ("H", _i32), ("in_bf16", _i32), ("_pad", _i32)]


class CopyParams(ctypes.Structure):
    _fields_ = [("k", _p), ("v", _p), ("head_stride", _i64), ("tok_stride", _i64), ("tail_k", _p),
                ("tail_v", _p), ("state", _p), ("n", _i32), ("H", _i32), ("pos", _i32), ("D", _i32),
                ("new_tail_len", _i32), ("tail_cap", _i32)]


class DecodeParams(ctypes.Structure):
    _fields_ = [("q", _p), ("q_head_stride", _i64), ("signs", _p), ("kmean", _p), ("kp0s", _p),
                ("blk_table", _p), ("kd16", _p), ("vd16", _p), ("rpage", _p), ("tail_k", _p), ("tail_v", _p),
                ("state", _p), ("bmax", _p), ("ws", _p), ("act_list", _p), ("part_o", _p), ("part_m", _p),
                ("part_l", _p), ("out", _p), ("stats", _p), ("H", _i32), ("G", _i32), ("P_max", _i32),
                ("head0", _i32), ("in_bf16", _i32), ("dense", _i32), ("out_dtype", _i32), ("tail_cap", _i32),
                ("scale", _f32), ("tau", _f32), ("z_sigma", _f32), ("_padf", _f32)]


class RotateParams(ctypes.Structure):
    _fields_ = [("x", _p), ("head_stride", _i64), ("tok_stride", _i64), ("signs", _p), ("kmean", _p),
                ("out", _p), ("n_heads", _i32), ("n_tok", _i32), ("kv_div", _i32), ("in_bf16", _i32)]


class PrefillParams(ctypes.Structure):
    _fields_ = [("qrot", _p), ("blk_table", _p), ("kd16", _p), ("vd16", _p), ("tail_krot", _p),
                ("tail_vrot", _p), ("state", _p), ("out_rot", _p), ("chunk_krot", _p), ("chunk_vrot", _p), ("Hq", _i32), ("G", _i32), ("C", _i32),
                ("P_max", _i32), ("pos0", _i32), ("tail_cap", _i32), ("scale", _f32), ("_padf", _f32)]


class UnrotateParams(ctypes.Structure):
    _fields_ = [("x", _p), ("signs", _p), ("out", _p), ("head_stride", _i64), ("tok_stride", _i64),
                ("n_heads", _i32), ("n_tok", _i32), ("out_dtype", _i32), ("_pad", _i32)]


def kp0_bytes(head_dim: int) -> int:
    """Bytes of one K bit-plane per page: 128 columns, or 64 two-token columns for head_dim 64."""
    return 1024 if head_dim == 64 else 2048


def block_bytes(bits: int, head_dim: int) -> int:
    """Bytes of one (page, kv-head) block: K planes + transposed V planes."""
    return bits * kp0_bytes(head_dim) + bits * head_dim * 16
