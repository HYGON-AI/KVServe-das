"""Optional byte-preserving KV handoff to native chunk-prefill attention."""
import ctypes as ct
import functools
import os
import torch
_seen=set()
@functools.lru_cache(None)
def _load(path):
    lib=ct.CDLL(path)
    f=lib.kvserve_cache_nd
    f.restype=ct.c_int
    f.argtypes=[ct.c_void_p]*8+[ct.c_int,ct.c_int,ct.c_int64]+[ct.c_int]*4+[ct.c_void_p]
    return f

def read_history(k,v,table,ids,lengths):
    path=os.environ.get('KVSERVE_FP8_CACHE_ND')
    n=len(lengths)
    if not path or n<2 or n>128 or min(lengths)!=max(lengths):return
    length=lengths[0]
    if not (k.is_cuda and k.dtype==v.dtype==torch.float8_e5m2 and k.ndim==v.ndim==4
        and tuple(k.shape[1:])==(1,64,256) and tuple(v.shape)==(k.size(0),1,256,64)
        and k.is_contiguous() and v.is_contiguous() and k.data_ptr()%16==v.data_ptr()%16==0
        and k.device==v.device==table.device==ids.device and table.ndim==2 and table.stride(1)==1
        and table.dtype in (torch.int32,torch.int64) and ids.dtype in (torch.int32,torch.int64)
        and ids.is_contiguous() and ids.numel()>=n and 0<length<=table.shape[1]):return
    # The caller supplies an initialized req_to_token table for all live rows.
    # Output lengths match torch.int32 tensors and torch.cumsum's int64 result.
    ko=k.new_empty((n*length,1,256))
    vo=torch.empty_like(ko)
    seq=torch.empty(n,device=k.device,dtype=torch.int32)
    cu=torch.empty(n+1,device=k.device,dtype=torch.int64)
    rc=_load(path)(k.data_ptr(),v.data_ptr(),table.data_ptr(),ids.data_ptr(),
        ko.data_ptr(),vo.data_ptr(),seq.data_ptr(),cu.data_ptr(),n,length,table.stride(0),
        table.size(0),k.size(0),ids.element_size(),table.element_size(),
        torch.cuda.current_stream(k.device).cuda_stream)
    if rc:raise RuntimeError(('kvserve_cache_nd launch',rc))
    family=(k.device.index, length.bit_length(), n)
    if family not in _seen:
        _seen.add(family)
        print('STORE_KV_GATHER rank_device=%d batch=%d length=%d dtype=e5m2 head=1'%(
              k.device.index,n,length),flush=True)
    return ko,vo,seq,cu
