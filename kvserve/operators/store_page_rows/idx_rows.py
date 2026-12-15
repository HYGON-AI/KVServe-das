"""Use the pinned gfx936 binary only with the preallocated contiguous int64 workspaces."""
from functools import lru_cache
import ctypes as C
import os
import torch

@lru_cache(maxsize=1)
def _kernel(path):
    module=C.CDLL(path)
    func=module.kvserve_page_rows_i64
    func.restype=C.c_int
    func.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int64,C.c_void_p]
    return func

_seen=set()

def page_rows(indices, out, pages, row_count):
    lib=os.environ.get('KVSERVE_FP8_PAGE_ROWS')
    if not lib or not (0<pages<=33554431 and row_count>0 and indices.is_cuda and
                        indices.device==out.device and indices.dtype==out.dtype==torch.int64
                        and indices.is_contiguous() and out.is_contiguous()
                        and indices.numel()==64*pages and out.numel()>=1+pages):
        return False
    status=_kernel(lib)(indices.data_ptr(),out.data_ptr(),pages,row_count,
                        torch.cuda.current_stream(indices.device).cuda_stream)
    if status:raise RuntimeError(('kvserve_page_rows',status))
    key=(indices.device.index,pages)
    if key not in _seen:
        _seen.add(key)
        print('KVS_PAGE_ROWS rank_device=%d pages=%d stride=64'%key,flush=True)
    return True
