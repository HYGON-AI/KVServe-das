# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Load checked gfx936 P0 Hadamard/MixHQ and P1 BitPack kernels.

The original HIP sources are kept in operators/p0_hip and operators/p1. A
build step produces binary artifacts in an untracked, shared native directory.
No fallback substitutes other algorithms when a configured backend is missing.
"""
import ctypes
from functools import lru_cache
import importlib.util
import os
from pathlib import Path


def native_root():
    return Path(os.environ.get("KVSERVE_HCU_NATIVE_DIR", "/native"))


@lru_cache(maxsize=1)
def p0_ops():
    root = native_root()
    files = list(root.glob("kvserve_hcu_p0_hip_ops*.so"))
    if len(files) != 1:
        raise RuntimeError(
            "P0 Hadamard/MixHQ binary is missing or ambiguous. "
            "Run benchmarks/prepare_native.py from the source checkout."
        )
    module_name = "kvserve_hcu_p0_hip_ops"
    spec = importlib.util.spec_from_file_location(module_name, files[0])
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load P0 native operator module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def p1_ops():
    library = native_root() / "libkvserve_hcu_p1_bitpack4.so"
    if not library.is_file():
        raise RuntimeError(
            "P1 BitPack library is missing. "
            "Run benchmarks/prepare_native.py from the source checkout."
        )
    lib = ctypes.CDLL(str(library))
    arguments = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                 ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    for name in ("p1_pack4", "p1_unpack4"):
        func = getattr(lib, name)
        func.argtypes = arguments
        func.restype = ctypes.c_int
    return lib


def run_pack(codes, frame, count, stream):
    status = p1_ops().p1_pack4(codes.data_ptr(), frame.data_ptr(), count,
                               4, 256, stream.cuda_stream)
    if status != 0:
        raise RuntimeError(f"P1 BitPack4 failed: {status}")


def run_unpack(frame, codes, count, stream):
    status = p1_ops().p1_unpack4(frame.data_ptr(), codes.data_ptr(), count,
                                 4, 128, stream.cuda_stream)
    if status != 0:
        raise RuntimeError(f"P1 BitUnpack4 failed: {status}")
