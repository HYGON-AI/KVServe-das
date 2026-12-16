# Modified by Hygon Information Technology Co., Ltd., 2026.

"""P/D framing for the verified 12-layer FP8 main-KV + QSA codec.

The codec math and packet contents are unchanged from v127. This adapter only
compacts valid packet bytes for RDMA and restores their four-page anchor layout.
The outer Mooncake ready/ACK protocol still owns buffer lifetime.
"""
import ctypes as C
import hashlib
import logging
import os
import time
from pathlib import Path
import torch
from qwen_mixhq_profile import kv_head_for_rank, levels_for_head
from storage_selected153 import StorageCodec
from fp8_headmix_codec_v127 import CAPACITY
from fp8_headmix_base127 import mapped_pointer, bind, call, P, I

log=logging.getLogger(__name__)
FORMAT='selected153-full-pd-v2'

class PacketFrames:
    mixhq=True
    def __init__(self,runtime,layout,views,rank,max_pages,cache_dtype,*,tp_size,pool):
        self.runtime=runtime
        self.source_rank=rank
        self.meta_read=None
        self.max_pages=int(os.environ.get("KVSERVE_PD_FRAME_PAGES","128"))
        if self.max_pages not in (128,256,512):raise ValueError("Unsupported packet frame pages")
        if not self.max_pages:raise ValueError('Packet framing requires four pages')
        sides={'k':{},'v':{}}
        for (_,part,layer,dtype,shape,page_bytes),view in zip(layout,views,strict=True):
            wanted=(1,64,256) if part=='k' else (1,256,64)
            allowed=(wanted,(1,256)) if part=='k' else (wanted,)
            if tuple(shape) not in allowed or page_bytes!=16384:raise ValueError(('FP8 P/D layout',part,shape))
            sides[part][int(layer)]=view.view(torch.uint8).reshape(-1,*wanted)
        layers=sorted(sides['k'])
        if layers!=sorted(sides['v']) or len(layers)!=12:raise ValueError('P/D requires all 12 attention layers')
        full=[sides[p][l] for l in layers for p in ('k','v')]
        qsa=list(pool.qsa_compressed_k_buffer_pool)
        if len(qsa)!=12 or pool.qsa_compressed_fp8_k_buffer_pool:raise ValueError('Expected BF16 QSA index pages')
        rows=full[0].shape[0]
        qsa=[t.reshape(rows,-1) for t in qsa]
        if any(t.dtype!=torch.bfloat16 or t.shape[1]!=2048 for t in qsa):raise ValueError('QSA page geometry')
        levels=levels_for_head(layers,kv_head_for_rank(rank,tp_size))
        self.codec=StorageCodec([(torch.uint8,full,True),(torch.bfloat16,qsa,False)],runtime.stream,rank,tp_size)
        levels=self.codec.levels
        self.codec_wire=torch.empty((32,CAPACITY),device=runtime.device,dtype=torch.uint8)
        self.codec.bind(self.codec_wire)
        self.restore_wire=torch.empty((self.max_pages,CAPACITY),device=runtime.device,dtype=torch.uint8)
        runtime.wire=torch.empty(self.max_pages*CAPACITY,device=runtime.device,dtype=torch.uint8)
        self.host=torch.empty((self.max_pages,2),dtype=torch.int64,pin_memory=True)
        self.desc=mapped_pointer(self.host)
        self.desc_numpy=self.host.numpy()
        self.values=(C.c_int64*(self.max_pages*2)).from_address(self.host.data_ptr())
        self.lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/('libpd-packet-copy-bulk.so' if os.environ.get('KVSERVE_PD_BULK_ENCODE')=='1' or self.max_pages==512 else 'libpd-packet-copy.so')))
        self.copy=bind(self.lib,'pd_copy_packets',[P,P,P,I,I,I,I,P])
        self.profile=[FORMAT,layers,levels,self.max_pages,CAPACITY]
        self.rows=rows
        self.elide_qsa=os.environ.get('KVSERVE_HETERO_QSA_ELIDE')=='1' and rank==4
        if self.elide_qsa:
            self.qsa_elide_lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'libpd-qsa-elide.so'))
            self.qsa_copy=bind(self.qsa_elide_lib,'pd_copy_without_qsa',[P,P,P,I,I,I,I,P])
            self.qsa_elide_wire=torch.empty_like(runtime.wire)
        self.unpack_t16_enabled=os.getenv('KVSERVE_PD_UNPACK_T16')=='1'
        self.unpack_large=None
        if self.unpack_t16_enabled:
            self.unpack_lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'libpd-unpack-tiles.so'))
            self.unpack_t16=bind(self.unpack_lib,'pd_unpack_t16',[P,P,P,I,I,I,I,I,P])
            if os.getenv('KVSERVE_PD_UNPACK_STRIDE')=='1':
                self.unpack_large_lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'libpd-unpack-flow.so'))
                self.unpack_large=bind(self.unpack_large_lib,'pd_unpack_stride',[P,P,P,I,I,I,I,I,P])
        self.frameprep = None
        if self.unpack_t16_enabled and os.getenv('KVSERVE_PD_FRAMEPREP') == '1':
            self.frameprep_lib = C.PyDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'libpd-frameprep.so'))
            self.frameprep = bind(self.frameprep_lib, 'kvserve_prepare_frame', [C.py_object,P,I,I,I,C.c_int64])
        self.serial_restore_slots=os.getenv('KVSERVE_PD_RESTORE_SERIAL_SLOT')=='1'
        self.pairprep=None
        from fp8_headmix_base127 import OPTIONS
        if (os.getenv('KVSERVE_PD_PAIRPREP')=='1' and self.serial_restore_slots
                and {'mapped','restore_async','hostfast'}.issubset(OPTIONS) and 'graph' not in OPTIONS):
            self.pairprep_lib=C.PyDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'libpd-pairprep.so'))
            self.pairprep=bind(self.pairprep_lib,'kvserve_prepare_pairs',[C.py_object,P,I,C.c_int64,C.c_int64])
        self.bulk=None
        if os.environ.get('KVSERVE_PD_BULK_ENCODE')=='1':
            from pd_bulk_encoder import BulkEncoder
            self.bulk=BulkEncoder(self.codec,self.max_pages,elide_qsa=self.elide_qsa,source_rank=rank)
        dense=(rank in (0,1) and tp_size==2 and os.getenv('KVSERVE_PD_R0_DENSE')=='1')
        if dense:
            if str(cache_dtype).lower() not in ('fp8_e5m2','float8_e5m2','torch.float8_e5m2'):
                raise RuntimeError('TP2 dictionary requires E5M2 KV')
            owners=os.getenv('KVSERVE_HETERO_OWNERS')=='1'
            if owners and (tp_size!=8 or os.getenv('KVSERVE_HETERO_DIRECT')!='1'):
                raise RuntimeError('Two-head restore requires direct owner TP8')
            if not owners and os.getenv('KVSERVE_HETERO_DIRECT')=='1':
                raise RuntimeError('Direct owner mapping must be explicitly paired with replica ownership')
            self.target_heads=2 if owners else 1
            if self.target_heads==1 and tp_size==8:
                raise RuntimeError('Unqualified symmetric TP8 layout')
            self.target_tp=tp_size
            if any(t.stride(0)!=16384 or not t.is_contiguous() for t in full):
                raise RuntimeError('Unsupported main page layout')
            if any(t.stride(0)!=2048 or not t.is_contiguous() for t in qsa):
                raise RuntimeError('Unsupported QSA page layout')
        if rank in (0,1) and tp_size==2 and dense and os.getenv('KVSERVE_PD_R0_FLAT')=='1':
            from fast0 import install
            if not install(self,tp_size,'128:0_2:flat8'):
                raise RuntimeError('Requested TP2 flat encoder incompatible with this layout')
            log.info('KVS_TP2_FLAT armed=1 rank=%d k_columns=128 v_lc=0_2 vector=8 pages=4,252,256',rank)
        if dense:
            from meta_runtime import Lookup,SIG,ENCODE,DECODE,META
            if (self.elide_qsa or self.max_pages!=256 or os.getenv('KVSERVE_PD_R0_WINDOW')!='15'
                    or os.getenv('KVSERVE_PD_R0_CHUNK_PAGES','0')!='0'
                    or os.getenv('KVSERVE_PD_R0_DUAL_BANK')!='1'):
                raise RuntimeError('META16 requires TP2 full groups')
            if os.getenv('KVSERVE_PD_R0_FLAT')=='1':
                if self.bulk is None or self.bulk.controls:
                    raise RuntimeError('META16 requires the flat producer before graph capture')
                self.bulk.meta_lookup=Lookup(self.codec,True)
                self.bulk.meta_small=self.bulk.meta_lookup
                self.bulk.meta_sizes=ENCODE
                self.bulk.meta_active=True
            if os.getenv('KVSERVE_PD_R0_PACKED')=='1':
                if not self.frameprep or not self.pairprep:
                    raise RuntimeError('META16 needs the compact descriptor path')
                if os.environ.get('KVSERVE_PD_RMS40')=='1':
                    if tp_size!=2 or self.target_heads!=1 or self.source_rank not in (0,1) or os.environ.get('KVSERVE_PD_RMS39')!='1':
                        raise ValueError('Unsupported symmetric TP2 receiver')
                    from r40meta import Lookup as BigFrame
                    self.meta_read=BigFrame(self.codec,False,1)
                    self.meta_small=self.meta_read
                    log.info('KVS_TABLE40 main=%s tail=%s',self.meta_read.lib._name,self.meta_small.lib._name)
                else:
                    self.meta_read=Lookup(self.codec,False,self.target_heads)
                    from meta_tail19 import Lookup as ShortFrame
                    self.meta_small=ShortFrame(self.codec,False,self.target_heads)
                if self.target_heads==1:
                    self.capacity=rows
                    self.direct_ids=os.getenv('KVSERVE_PD_R0_DIRECT_IDS')=='1'
                    self.ordered_ids=os.getenv('KVSERVE_PD_R0_ORDERED_IDS')=='1'
                self.meta_shapes=DECODE
            if not getattr(self.bulk,'meta_active',False) and self.meta_read is None:
                raise RuntimeError('META16 must be configured for send or restore')
            self.profile=self.profile+[META,SIG+'-tp2-r40-pair',tp_size,self.target_heads]
            log.info('KVS_TP2_DENSE rank=%d fp8=E5M2 encode=%d decode=%d format=%s shape=4,252,256',
                     rank,int(getattr(self.bulk,'meta_active',False)),int(self.meta_read is not None),META)
        log.info('QWEN_PACKET127_READY layers=12 rank=%d head=%d hadamard=0 qsa=int4 capacity=%d selected153=1 full153=1 restore_graph_max=8192',rank,kv_head_for_rank(rank,tp_size),self.max_pages)
    def encode(self,indices,tokens,trace,room,wire=None):
        frame=self.runtime.wire if wire is None else wire
        rows=indices.tolist() if hasattr(indices,"tolist") else list(indices)
        if tokens!=len(rows)*64 or not 0<len(rows)<=self.max_pages:
            raise ValueError('selected153 P/D requires complete 64-token pages; partial four-page groups are encoded with codec padding')
        begin=time.perf_counter();lengths=[];at=0
        if self.bulk is not None:
            lengths=self.bulk.encode(frame,rows)
            # The codec's CPU length mailbox is not an external RDMA fence.
            # Honor the retained codec's transport_requires_stream_fence ABI.
            if self.codec.transport_requires_stream_fence:
                self.runtime.stream.synchronize()
            at=sum(lengths)-(12672*len(rows) if self.elide_qsa else 0)
            log.info('QWEN_BULK_ENCODE room=%d pages=%d graph_waits=1',room,len(rows))
        else:
            for first in range(0,len(rows),32):
                selected=rows[first:first+32]
                self.codec.encode(self.codec_wire,selected)
                sizes=list(self.codec.lengths)
                for i,n in enumerate(sizes):
                    if not 15864<=n<=CAPACITY:raise ValueError('Invalid packet length')
                    self.values[2*(first+i)]=n;self.values[2*(first+i)+1]=at
                    at+=n
                call(self.copy,self.codec_wire.data_ptr(),frame.data_ptr(),self.desc+first*16,len(sizes),CAPACITY,max(sizes),0,self.runtime.stream.cuda_stream)
                lengths.extend(sizes)
            # All packet copies complete before the external RDMA reader starts.
            self.runtime.stream.synchronize()
        if self.elide_qsa and self.bulk is None:
            original_at=0
            for i,n in enumerate(lengths):self.values[2*i]=n;self.values[2*i+1]=original_at;original_at+=n
            call(self.qsa_copy,frame.data_ptr(),self.qsa_elide_wire.data_ptr(),self.desc,len(rows),CAPACITY,max(lengths),0,self.runtime.stream.cuda_stream)
            at-=12672*len(rows)
            frame[:at].copy_(self.qsa_elide_wire[:at]);self.runtime.stream.synchronize()
        from pd_preflight_scope import PreflightScope
        if not hasattr(self,'_preflight_scope'):self._preflight_scope=PreflightScope()
        small_request=self._preflight_scope.enabled(room,len(rows))
        debug=os.environ.get('KVSERVE_SHORT_PREFLIGHT_TRACE')=='1' and small_request
        checksum=hashlib.sha256(frame[:at].cpu().numpy()).hexdigest() if trace or debug else None
        if debug:
            import struct
            blob=frame[:at].cpu().numpy().tobytes();offset=0;headers=[]
            for length in lengths:
                headers.append(struct.unpack_from('<8i',blob,offset));offset+=length-(12672 if self.elide_qsa else 0)
            log.info('PREFLIGHT_SOURCE_PACKET room=%d rank=%d checksum=%s headers=%s',room,self.codec.kv_head,checksum,headers)
        if not hasattr(self,'replica_audited'):self.replica_audited=set()
        audit_kind='long' if len(rows)>=128 else 'short'
        if os.environ.get('KVSERVE_HETERO_REPLICA_AUDIT')=='1' and audit_kind not in self.replica_audited:
            self.replica_audited.add(audit_kind)
            digest=hashlib.sha256(frame[:at].cpu().numpy().tobytes()).hexdigest()
            with torch.cuda.stream(self.runtime.stream):
                idx=torch.tensor(rows,device=self.runtime.device,dtype=torch.int64)
                qsa_digest=hashlib.sha256(torch.cat([t.index_select(0,idx).flatten() for t in self.codec.qsa_tensors]).cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
            log.info('HETERO_REPLICA_AUDIT room=%d rank=%d head=%d tokens=%d packet=%s qsa=%s',room,self.source_rank,self.codec.kv_head,tokens,digest,qsa_digest)
        version=('selected153-dense-pd-v49' if getattr(self.bulk,'meta_active',False)
                 and len(rows) in self.bulk.meta_sizes else FORMAT)
        extra=[tokens,version,lengths,checksum,int(self.elide_qsa),0,0,0]
        log.info('QWEN_PACKET127_SEND room=%d pages=%d tokens=%d main_raw=%d qsa_raw=%d wire=%d pack_ms=%.3f',room,len(rows),tokens,len(rows)*393216,len(rows)*49152,at,(time.perf_counter()-begin)*1000)
        log.info('QWEN_KV_BYTES room=%d mixhq=mixhq-head-3-2-v1 format=%s hadamard=0 qsa=int4',room,version)
        return at,True,extra
    def _restore_rows(self,rows,size,extra,room,wire):
        # Ordered rows were validated against the room by the P/D manager.
        self.restore(rows,size,extra,room,wire=wire)
    def restore(self,indices,size,extra,room,*,wire=None):
        frame=self.runtime.wire if wire is None else wire
        tokens,version,lengths,checksum,*reserved=extra
        rows=indices.tolist() if hasattr(indices,"tolist") else list(indices)
        use_meta=(version=='selected153-dense-pd-v49' and self.meta_read is not None
                  and self.source_rank in (0,1) and self.target_tp==2 and not self.elide_qsa and len(rows) in self.meta_shapes)
        if (version!=FORMAT and not use_meta) or tokens!=len(rows)*64 or len(rows)!=len(lengths) or not 0<len(rows)<=self.max_pages:
            raise ValueError('Packet127 P/D header mismatch')
        if reserved!=[int(self.elide_qsa),0,0,0]:raise ValueError('QSA ownership wire contract')
        # Only the common integer-list wire form takes the fused host path.
        # Other supported sequences use the existing validation and copy.
        native_lengths = self.frameprep is not None and type(lengths) is list
        if native_lengths:
            if not 0<size<=frame.numel():
                raise ValueError('Packet127 P/D lengths')
            longest = self.frameprep(lengths,self.host.data_ptr(),len(rows),CAPACITY,12672 if self.elide_qsa else 0,size)
            if longest < 0:
                raise ValueError('Packet127 P/D lengths')
        else:
            if any(type(n)!=int or not 15864<=n<=CAPACITY for n in lengths) or sum(lengths)-(12672*len(rows) if self.elide_qsa else 0)!=size or not 0<size<=frame.numel():
                raise ValueError('Packet127 P/D lengths')
            longest = max(lengths)
        if checksum is not None:
            received=hashlib.sha256(frame[:size].cpu().numpy()).hexdigest()
            log.info('PREFLIGHT_WIRE_CHECK room=%d match=%d expected=%s received=%s',room,int(received==checksum),checksum,received)
            if received!=checksum:raise ValueError('Packet127 wire checksum')
        begin=time.perf_counter();at=0
        if native_lengths:
            pass  # The mapped length and offset descriptors are already complete.
        elif self.unpack_t16_enabled:
            import numpy as np
            view=self.desc_numpy[:len(rows)];view[:,0]=lengths;view[0,1]=0
            np.cumsum(view[:-1,0]-(12672 if self.elide_qsa else 0),out=view[1:,1])
        else:
            for i,n in enumerate(lengths):self.values[2*i]=n;self.values[2*i+1]=at;at+=n-(12672 if self.elide_qsa else 0)
        descriptor_done=time.perf_counter_ns()
        packed=use_meta
        if use_meta:
            rebound=hasattr(self.codec,'_packet_qsa_omission_safe')
            if rebound!=(self.target_heads==2):
                raise RuntimeError('Final destination stride does not match the negotiated KV layout')
            if not native_lengths or self.pairprep is None:
                raise ValueError("Compact metadata requires native frame validation")
        if self.unpack_t16_enabled and not packed:
            # Skip only the replicated QSA payload whose native destinations
            # were explicitly disabled by the final-page owner adapter.
            if self.elide_qsa and (self.source_rank!=4 or not getattr(self.codec,'_packet_qsa_omission_safe',False)):
                raise RuntimeError('QSA omission requires qualified null targets')
            unpack=self.unpack_large if self.unpack_large is not None and len(rows) in (128,252,256) else self.unpack_t16
            call(unpack,frame.data_ptr(),self.restore_wire.data_ptr(),self.desc,len(rows),CAPACITY,longest,int(self.elide_qsa),int(self.elide_qsa),self.runtime.stream.cuda_stream)
        elif not packed:
            call(self.qsa_copy if self.elide_qsa else self.copy,frame.data_ptr(),self.restore_wire.data_ptr(),self.desc,len(rows),CAPACITY,longest,1,self.runtime.stream.cuda_stream)
        unpack_submitted=time.perf_counter_ns()
        controls_before=len(self.codec._async_controls)
        if packed:
            # Frame prep validated exact compact lengths and offsets. Keep the
            # receive bank leased until the same restore ticket is complete.
            # The ring alternates between two disjoint ranges. Capture
            # the permanent receive bank and adjust validated descriptors
            # in pinned host memory; this avoids a graph per payload size.
            if frame.dtype!=torch.uint8 or not frame.is_contiguous():
                raise ValueError('Expected contiguous compact receive bank')
            offset=frame.storage_offset()
            if offset:
                self.desc_numpy[:len(rows),1]+=offset
                frame=frame.as_strided((offset+frame.numel(),),(1,),0)
            packed_args=((self.meta_small if len(rows)==4 else self.meta_read).read,self.desc,8)
            completion=self.codec.restore_fixed_packet_rows(frame,rows,self.pairprep,packed_args)
        elif self.pairprep is not None:
            completion=self.codec.restore_fixed_packet_rows(self.restore_wire,rows,self.pairprep)
        else:
            if self.serial_restore_slots:
                # PacketFrames drains every restore before returning; the outer
                # restore lock owns scratch and packet-bank lifetimes. Fixed slot
                # avoids recapturing tail shapes when frame-count parity changes.
                # Never apply this optimization to outstanding asynchronous work.
                if any(p and not getattr(e,'completed',False) for p,e in zip(self.codec.pending,self.codec.pair_events)):
                    raise RuntimeError('Serial restore slot requires completed tickets')
                self.codec.cursor=0
            completion=self.codec.restore(self.restore_wire,[(i*CAPACITY,row) for i,row in enumerate(rows)])
        restore_submitted=time.perf_counter_ns()
        try:
            completion.synchronize()
        except Exception:
            if os.environ.get('KVSERVE_SHORT_PREFLIGHT_TRACE')=='1' and len(rows)<=8:
                import struct
                self.runtime.stream.synchronize()
                blob=self.restore_wire[:len(rows)].cpu().numpy().tobytes()
                log.error('PREFLIGHT_RESTORE_HEADERS room=%d headers=%s',room,[struct.unpack_from('<8i',blob,i*CAPACITY) for i in range(len(rows))])
            raise
        if not self.codec._async_controls:raise RuntimeError('Native restore graph did not execute')
        log.info('QWEN_FULL153_RESTORE room=%d pages=%d native_graph=1 tp2_path=%s',room,len(rows),'meta49_h1' if packed else 'selected153_h1')
        finish=time.perf_counter_ns()
        log.info('QWEN_PACKET127_RESTORE room=%d pages=%d tokens=%d wire=%d unpack_ms=%.3f desc_ms=%.3f unpack_submit_ms=%.3f restore_submit_ms=%.3f completion_wait_ms=%.3f new_controls=%d',room,len(rows),tokens,size,(time.perf_counter()-begin)*1000,descriptor_done/1e6-begin*1000,(unpack_submitted-descriptor_done)/1e6,(restore_submitted-unpack_submitted)/1e6,(finish-restore_submitted)/1e6,len(self.codec._async_controls)-controls_before)


from pd_prefix_reuse import install as install_prefix_reuse
install_prefix_reuse(PacketFrames)
