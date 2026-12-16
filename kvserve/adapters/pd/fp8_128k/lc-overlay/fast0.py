# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Private opt-in, rank 0, non-elided QSA, grouped FP8 packet producer only."""
import os,ctypes as C
from pathlib import Path
from fp8_headmix_base127 import bind,call,P,I,QuantPart,CAPACITY,OPTIONS

class Producer:
    def __init__(self,bulk,mode):
        self.bulk=bulk
        self.mode=mode
        self.codec=bulk.codec
        width,kind,output=mode.split(':')
        self.width=int(width)
        if kind not in ('0_2','0_3') or self.width not in (64,128):
            raise ValueError('Unknown block geometry')
        self.output=output
        self.mixed=bind(self.codec._expanded[1],'headmix_mixed_'+kind,[P,QuantPart,P,I,I,P,P,P])
        if output in ('flat4','flat8','flat16'):
            self.vec=int(output[4:])
            self.lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'flat.so'))
            self.native=bind(self.lib,'pd_flat_rank0',[P]*10+[I,I,P,P,I])
        elif output not in ('alias','copy'):
            raise ValueError('Unknown packet path')
    def emit(self,frame,count,meta=None):
        c=self.codec
        st=c.stream.cuda_stream
        b=self.bulk
        src=b.row_pointer
        assert count in (4,252,256)
        parts=[QuantPart(c.side_bases[i].data_ptr(),c.precision[i].data_ptr(),c.codes[i].data_ptr(),c.minimum[i].data_ptr(),c.scale[i].data_ptr()) for i in (0,1)]
        call(meta.key if meta is not None and hasattr(meta,"key") else c.key,parts[0],src,c.signs.data_ptr(),count//4,self.width,st)
        call(meta.mix if meta is not None else self.mixed,c.codes[0].data_ptr(),parts[1],src,count//4,count,c.slots.data_ptr(),c.sizes.data_ptr(),st)
        args=(c.minimum[0].data_ptr(),c.scale[0].data_ptr(),c.minimum[1].data_ptr(),c.scale[1].data_ptr(),c.qsa.data_ptr(),src,count,count,st)
        if self.output.startswith('flat'):
            call(meta.emit if meta is not None else self.native,c.slots.data_ptr(),c.sizes.data_ptr(),frame.data_ptr(),b.used.data_ptr(),*args,b.offsets.data_ptr(),self.vec)
        else:
            lengths=c.used if self.output=='copy' else b.used
            call(c.finish_packet,c.slots.data_ptr(),c.sizes.data_ptr(),b.wire.data_ptr(),lengths.data_ptr(),*args)
            if self.output=='copy':
                call(b.copy,b.used.data_ptr(),c.used.data_ptr(),count,st)
            call(b.compact,b.wire.data_ptr(),frame.data_ptr(),b.used.data_ptr(),b.offsets.data_ptr(),count,CAPACITY,st)

def install(packet,tp_size,mode):
    b=packet.bulk
    if not mode or mode=='off' or packet.source_rank!=0 or tp_size not in (2,4,8) or not b or b.elide_qsa:return False
    c=b.codec
    if not (b.chunk==b.limit==256 and c.encoder_pages==256 and CAPACITY==421760
            and getattr(c,'backend','')=='selected153_FP8_MixHQ_levels23_LC_QSA_INT4_noHad_group4'
            and c.transport_requires_stream_fence and 'kvencode' in OPTIONS and 'keytile' in OPTIONS
            and not OPTIONS.intersection({'jointquant','metamixed','metafront'})
            and len(c.tensors)==24 and len(c.qsa_tensors)==12):
        raise RuntimeError('Unqualified encoder settings')
    if b.controls:raise RuntimeError('Producer selection must precede first capture')
    old=b._kernels
    bind_fast(b,old,mode)
    return True

def bind_fast(b,old,mode):
    op=Producer(b,mode)
    def submit(frame,n):
        if n in (252,256) or (n==4 and getattr(b,"meta_active",False) and n in b.meta_sizes):
            op.emit(frame,n,(b.meta_small if n==4 else b.meta_lookup) if getattr(b,"meta_active",False) and n in b.meta_sizes else None)
        else:old(frame,n)
    b._kernels=submit
    return op
