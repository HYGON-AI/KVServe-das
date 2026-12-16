# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Versioned FP8 pair-index tables. Only station zero owns this wire format."""
import ctypes as C
import os
from pathlib import Path
import torch
from fp8_headmix_base127 import bind,call,P,I
from meta45 import table,signature
SIG='faac2a6b19af0dabb8482c30956c96c684ff97e26eec052c0a10436ba96ffaa5'
META='selected153-dense-pd-v49'
ENCODE=DECODE=(4,252,256)

class Lookup:
    def __init__(self,codec,send,heads=2):
        from fp8_headmix_base127 import QuantPart
        if signature()!=SIG:
            raise RuntimeError('Rank 0 E5M2 dictionary signature mismatch')
        root=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
        self.send=send
        lower,index,decode=table()
        buf=lower+index+decode if send else decode+bytes(len(decode))
        if heads not in (1,2):raise ValueError('Expected one or two main heads')
        if not send and heads!=2:raise ValueError('Only dual head direct receiver is qualified here')
        target='r64m49h2.so'
        self.lib=C.CDLL(str(root/('p65m49.so' if send else target)))
        with torch.cuda.stream(codec.stream):
            self.gpu=torch.frombuffer(bytearray(buf),dtype=torch.uint8).to(codec.device)
            self.addr=self.gpu.data_ptr()
            if send:
                self.slab=torch.empty(256*12*1060,dtype=torch.uint8,device=codec.device)
                self.fun=bind(self.lib,'pd_meta_rank0',[P]*10+[I,I,P,P,I,P,I,P])
                self.mixlib=C.CDLL(str(root/'pkvs.so'))
                self.mix_fn=bind(self.mixlib,'lc_v10_cuts',[P,QuantPart,P,I,I,P,P,P,I,P])
                self.key_impl=bind(self.mixlib,'pd_key_cuts',[QuantPart,P,P,I,I,P,P])
                self.cut_storage=torch.empty(65536,dtype=torch.int32,device=codec.device)
                self.cut_arg=self.cut_storage.data_ptr()
                call(bind(self.mixlib,'pd_cuts_init',[P,P]),self.cut_arg,codec.stream.cuda_stream)
            else:
                call(bind(self.lib,'pd_meta_expand',[P,P]),self.addr,codec.stream.cuda_stream)
                if heads!=2:raise ValueError('Unverified output head count')
                from r40_table import initialize40
                self.gpu=initialize40(self.gpu)
                self.addr=self.gpu.data_ptr()
                self._plan59=torch.empty(256*24*4,device=codec.device,dtype=torch.int32)
                self._ptr59=self._plan59.data_ptr()
                self.fun=bind(self.lib,'pd_restore_page59',[P]*6+[I,P,P,P,I,P])
            codec.stream.synchronize()
    def emit(self,*args):
        return self.fun(*args,self.addr,49,self.slab.data_ptr())
    def key(self,*args):
        return self.key_impl(*args[:4],128,args[5],self.cut_arg)
    def mix(self,*args):
        return self.mix_fn(*args,3,self.cut_arg)
    def read(self,*args):
        return self.fun(*args,self.addr,1,self._ptr59)
