# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Explicit TP8 -> attention-TP1 adapter; native selected153/130 math unchanged.

All eight source ranks remain acknowledged and all GDN shards are mandatory.
Candidate flags independently enable direct final-page restore, main-KV replica
elision (owners 0 and 4), and separate restore locks. QSA has a single writer.
The disabled-flag route retains the original staged implementation for comparison.
"""
import copy,logging,threading,time,os,ctypes
from types import SimpleNamespace
import msgspec
import torch

log=logging.getLogger(__name__)

class DirectFrames:
    """Decode the unchanged packet into the final two-head page allocation."""
    def __init__(self,original,main,qsa,head,source_rank):
        from fp8_headmix_base127 import bind,P,I
        from pathlib import Path
        self.original=original;self.main=main;self.qsa=qsa
        self.head=head;self.source_rank=source_rank
        self.direct_ids = source_rank == 0 and os.getenv("KVSERVE_PD_R0_DIRECT_IDS") == "1"
        self.ordered_ids = source_rank == 0 and os.getenv("KVSERVE_PD_R0_ORDERED_IDS") == "1"
        self.mixhq=original.mixhq;self.profile=original.profile;self.max_pages=original.max_pages
        codec=original.codec
        self.capacity=main[0][0].numel()//32768
        if any(t.numel()//32768!=self.capacity for t,_ in main):raise ValueError('Final main page geometry')
        self.library=ctypes.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'libpd-lcwrite-restore.so'))
        codec.restore_fn=bind(self.library,'lc67_restore_fused',[P]*6+[I,P])
        if codec._async_controls:raise RuntimeError('Cannot rebind a captured restore graph')
        with torch.cuda.stream(original.runtime.stream):
            pointers=[main[i+side*12][0].data_ptr()+head*16384 for i in range(12) for side in (0,1)]
            codec.bases=torch.tensor(pointers,dtype=torch.int64,device=codec.device)
            codec.qsa=torch.tensor([t.data_ptr() if source_rank==0 else 0 for t,_ in qsa],dtype=torch.int64,device=codec.device)
        codec._packet_qsa_omission_safe=(source_rank!=0)
        codec.blocks=self.capacity
        if os.getenv('KVSERVE_PD_RMS39')=='1':
            from restore39_runtime import RestoreAdjust39
            with torch.cuda.device(codec.device),torch.cuda.stream(codec.stream):
                codec._adjust39=RestoreAdjust39(codec,head,os.environ['KVSERVE_HCU_NATIVE_DIR'],True)
                codec.stream.synchronize()
            log.info('KVS_RMS39_INIT rank=%d head=%d mapped=1',self.source_rank,self.head)
        log.info('HETERO_DIRECT_BIND source=%d head=%d pages=%d qsa_owner=%d',source_rank,head,self.capacity,int(source_rank==0))
    def restore(self,indices,size,extra,room,*,wire=None):
        rows=list(map(int,indices))
        if not rows or len(set(rows))!=len(rows) or min(rows)<0 or max(rows)>=self.capacity:raise ValueError('Final destination page range')
        self._restore_rows(rows,size,extra,room,wire)
    def _restore_rows(self,rows,size,extra,room,wire):
        self.original.restore(rows,size,extra,room,wire=wire)
        if os.getenv('KVSERVE_PD_RMS39')=='1':
            if not hasattr(self.original.codec,'_adjust39'):raise RuntimeError('Missing restoration attachment')
            log.info("KVS_RMS38 room=%d source=%d head=%d pages=%d",room,self.source_rank,self.head,len(rows))
        log.info('HETERO_MAIN_RESTORE room=%d source=%d head=%d pages=%d qsa_owner=%d direct=1',room,self.source_rank,self.head,len(rows),int(self.source_rank==0))

class StagedFrames:
    def __init__(self,original,main,qsa,head,source_rank):
        self.original=original;self.main=main;self.qsa=qsa
        self.head=head;self.source_rank=source_rank
        self.mixhq=original.mixhq;self.profile=original.profile
        self.max_pages=original.max_pages
    def restore(self,indices,size,extra,room,*,wire=None):
        rows=list(map(int,indices));n=len(rows)
        if len(set(rows))!=n:raise ValueError('Duplicate destination pages')
        self.original.restore(list(range(n)),size,extra,room,wire=wire)
        stream=self.original.runtime.stream
        with torch.cuda.stream(stream):
            dst=torch.tensor(rows,device=stream.device,dtype=torch.int64)
            for real,stage in self.main:
                target=real.view(torch.uint8).reshape(-1,2,16384)
                if max(rows)>=target.shape[0]:raise ValueError('Main destination capacity')
                target.reshape(-1,16384).index_copy_(0,dst*2+self.head,stage.view(torch.uint8).reshape(-1,16384)[:n])
            if self.source_rank==0:
                for real,stage in self.qsa:
                    target=real.view(torch.uint8).reshape(-1,4096)
                    target.index_copy_(0,dst,stage.view(torch.uint8).reshape(-1,4096)[:n])
            stream.synchronize()
        log.info('HETERO_MAIN_RESTORE room=%d source=%d head=%d pages=%d qsa_owner=%d',room,self.source_rank,self.head,n,int(self.source_rank==0))

class MultiPeerLC:
    packet127=True
    qsa_replica=None
    def __init__(self,manager,runtime):
        self.manager=manager;self.runtime=runtime;self.children={};self.peers={}
        self.restore_lock=threading.RLock()
        self.owners_only=os.environ.get('KVSERVE_HETERO_OWNERS')=='1'
        self.active_sources=(0,4) if self.owners_only else tuple(range(8))
        # Only main KV/QSA expectations are sparse. Registration, completion
        # notices and all eight GDN shards remain mandatory.
        self.page_sources = (self.active_sources if self.owners_only and
                             os.getenv("KVSERVE_PD_OWNER_PAGES") == "1" else tuple(range(8)))
    def bind(self,pool,draft_pool=None):
        from sglang.srt.disaggregation.mooncake.kvserve import MooncakeLC,LCBuffers
        if draft_pool is not None or self.manager.attn_tp_size!=1 or self.manager.pp_size!=1:
            raise ValueError('Qualified heterogeneous route is P8 -> D attention-TP1, PP1')
        actual=getattr(pool,'full_kv_pool',pool)
        layers=pool.get_kv_layer_ids()
        if len(actual.k_buffer)!=12 or len(actual.v_buffer)!=12:raise ValueError('All 12 layers required')
        for rank in range(8):
            rt=self.runtime if rank==0 else LCBuffers(self.manager.kv_args.gpu_id,self.runtime.raw.numel())
            rt.qsa_context_length=self.runtime.qsa_context_length
            rt.split_page_limit=getattr(self.runtime,'split_page_limit',256)
            # Frame-only one-head target; no 128K-sized transposed shadow cache.
            capacity=512
            # Match the source HCU-FA K ABI (pages, heads, tokens, dim),
            # not merely its identical flattened byte order. The shape is
            # included in the negotiated codec profile hash.
            k=[torch.empty((capacity,1,64,256),dtype=t.dtype,device=t.device) for t in actual.k_buffer]
            v=[torch.empty((capacity,1,256,64),dtype=t.dtype,device=t.device) for t in actual.v_buffer]
            q=[torch.empty((capacity,2048),dtype=t.dtype,device=t.device) for t in pool.qsa_compressed_k_buffer_pool]
            fake=SimpleNamespace(page_size=64,k_buffer=k,v_buffer=v,
                get_kv_layer_ids=lambda:layers,qsa_compressed_k_buffer_pool=q,qsa_compressed_fp8_k_buffer_pool=[])
            args=copy.copy(self.manager.kv_args)
            # Match source order, rather than assuming K/V interleaving.
            real_by_ptr={t.data_ptr():s for real,stage in ((actual.k_buffer,k),(actual.v_buffer,v)) for t,s in zip(real,stage)}
            staged=[real_by_ptr[p] for p in args.kv_data_ptrs]
            args.kv_data_ptrs=[t.data_ptr() for t in staged]
            args.kv_data_lens=[t.nbytes for t in staged]
            args.kv_item_lens=[16384]*len(staged);args.engine_rank=rank
            mgr=copy.copy(self.manager);mgr.kv_args=args;mgr.attn_tp_size=8;mgr.attn_tp_rank=rank
            child=MooncakeLC(mgr,rt);child.bind(fake)
            child.restore_lock=threading.RLock() if os.environ.get('KVSERVE_HETERO_WORKER')=='1' else self.restore_lock
            wrapper=DirectFrames if os.environ.get('KVSERVE_HETERO_DIRECT')=='1' else StagedFrames
            child.split=wrapper(child.split,list(zip(actual.k_buffer,k))+list(zip(actual.v_buffer,v)),
                                     list(zip(pool.qsa_compressed_k_buffer_pool,q)),rank//4,rank)
            self.children[rank]=child
        log.info('HETERO_LC_READY sources=8 main_layers=12 qsa_layers=12 staging_pages=512')
    def claim_prefill(self,infos):
        active=[x for x in infos if not x['is_dummy']]
        if {int(x['target_tp_rank']) for x in active}!=set(range(8)) or len(active)!=8:return False
        new={ (x['rank_ip'],int(x['rank_port'])):int(x['target_tp_rank']) for x in active}
        if len(new)!=8 or (self.peers and self.peers!=new):return False
        self.peers=new
        for peer,rank in new.items():self.children[rank].prefill_peer=peer
        return True
    def registration(self,info):
        return self.children[int(info['target_tp_rank'])].registration()
    def handle_ready(self,body):
        m=msgspec.msgpack.decode(body)
        frame=m[1][0] if m[0]=='two-slots' else (m[1] if m[0] in ('first-slot','last-slot') else m)
        peer=(frame[6],int(frame[7]))
        if peer not in self.peers:raise ValueError('Unknown heterogeneous source')
        self.children[self.peers[peer]]._handle_ready_message(m)
    def expect(self,room,pages):
        for rank in self.page_sources:self.children[rank].expect(room,pages)
    def restore(self,room):
        for rank in self.active_sources:self.children[rank].restore(room)
    def complete(self,room):return all(self.children[rank].complete(room) for rank in self.active_sources)
    def forget(self,room):
        for rank in self.page_sources:self.children[rank].forget(room)

class HeteroGDN:
    """Consume eight native INT4 packets without overwriting another landing."""
    batch_enabled=False
    def __init__(self,state,pointers,conv):
        from qwen_gdn130 import PDGDN130,PDGDNFull130
        if tuple(state.shape[2:])!=(48,128,128) or state.dtype!=torch.float32 or len(conv)!=1:
            raise ValueError('Unqualified heterogeneous GDN layout')
        self.state=state;self.conv=conv[0];self.layers,self.slots=state.shape[:2]
        if self.layers!=36 or self.conv.shape[2:]!=(10240,3):raise ValueError('GDN full-layer/conv geometry')
        self.slot_bytes=state[0,0].nbytes;self.row_bytes=8*(8+768*68)
        self.stream=torch.cuda.Stream(device=state.device);self.lock=threading.Lock();self.parts=[]
        self.use_fused = os.getenv("KVSERVE_PD_GDN_FUSED") == "1"
        self.early_fused = self.use_fused and os.getenv("KVSERVE_PD_FUSED_ON_NOTICE") == "1"
        if self.use_fused and os.getenv("KVSERVE_PD_GDN_LEAN") == "1":
            # FusedGDN owns both protective packet copies and scatters into conv
            # directly. Pin this instance to that implementation for its lifetime.
            log.info("HETERO_GDN_READY shards=8 recurrent_layers=36 conv_layers=36 legacy_buffers=0")
            return
        for rank in range(8):
            recurrent=state[:,:,rank*6:(rank+1)*6]
            staged=torch.empty((self.layers,self.slots,1280,3),device=state.device,dtype=torch.bfloat16)
            wire=torch.empty((self.layers,8+768*68),device=state.device,dtype=torch.uint8)
            convwire=torch.empty((self.layers,8+30*68),device=state.device,dtype=torch.uint8)
            r=PDGDN130(recurrent,self.stream,768,wire.shape[1]);c=PDGDN130(staged,self.stream,30,convwire.shape[1])
            self.parts.append((wire,convwire,staged,PDGDNFull130(r,c)))
        log.info('HETERO_GDN_READY shards=8 recurrent_layers=36 conv_layers=36')
    @staticmethod
    def mode(room):return (room%512)//128
    def restore(self,slot,room):
        if self.mode(room)!=2 or not 0<slot<self.slots:raise ValueError('GDN destination or mode')
        begin=time.perf_counter()
        if self.use_fused:
            with self.lock:
                if not hasattr(self,'_gain3_fused'):
                    from gdn_fused import FusedGDN
                    with torch.cuda.device(self.state.device):
                        self._gain3_fused=FusedGDN(self)
            self._gain3_fused.restore(slot,room)
            log.info('HETERO_GDN_FUSED room=%d shards=8 checked_headers=16 layers=36 direct_conv=1',room)
            log.info('HETERO_GDN_RESTORE room=%d shards=8 layers=36 conv=1 ms=%.3f',room,(time.perf_counter()-begin)*1000)
            return
        with self.lock,torch.cuda.device(self.state.device),torch.cuda.stream(self.stream):
            # Copy every compact packet before scattering any decoded conv group.
            for rank,(wire,cwire,_,_) in enumerate(self.parts):
                for target,out in ((self.state,wire),(self.conv,cwire)):
                    raw=target.view(torch.uint8);shard_bytes=target[0,0].nbytes//8
                    offset=raw.storage_offset()+slot*raw.stride(1)+rank*shard_bytes
                    landing=raw.as_strided(out.shape,(raw.stride(0),1),offset)
                    out.copy_(landing)
            for rank,(wire,cwire,staged,native) in enumerate(self.parts):
                native.run(wire,cwire,slot,room,False)
                off=0
                for base,width in ((0,256),(2048,256),(4096,768)):
                    self.conv[:,slot,base+rank*width:base+(rank+1)*width].copy_(staged[:,slot,off:off+width])
                    off+=width
            self.stream.synchronize()
        log.info('HETERO_GDN_RESTORE room=%d shards=8 layers=36 conv=1 ms=%.3f',room,(time.perf_counter()-begin)*1000)

def send_gdn_sharded(manager,req,indices,src_ptrs,src_sizes,dst_ptrs,dst_indices,dst_sizes,src_layers,dst_layers):
    from sglang.srt.disaggregation.mooncake.conn import build_transfer_entry_pairs
    if not req.int4_gdn or manager.attn_tp_size!=8 or len(indices)!=1 or len(dst_indices)!=1:
        raise ValueError('Heterogeneous INT4 state negotiation')
    pairs=build_transfer_entry_pairs(src_layers or [],dst_layers or [],len(src_ptrs),len(dst_ptrs),allow_positional_fallback=manager.pp_size==1)
    rank=manager.kv_args.engine_rank%8;slot=int(dst_indices[0]);adjusted=list(dst_ptrs)
    for i,j in pairs:
        if dst_sizes[j]!=src_sizes[i]*8:raise ValueError('GDN sharded slot byte mismatch')
        adjusted[j]+=(dst_sizes[j]-src_sizes[i])*slot+rank*src_sizes[i]
    return manager.int4_gdn.send(manager,req,pairs,src_ptrs,src_sizes,adjusted,int(indices[0]),slot)
