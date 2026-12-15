"""Real KVServe owner reservation, descriptor capture, ACK checks, handoff and retirement."""
import torch, logging, time
import bridge133
from candidate106 import Reader
from qsacache122 import _q122
log=logging.getLogger(__name__)

def bind_storage(a,z):
    # get_key/value_buffer provide the typed E5M2 view. The P/D handle can
    # hold uint8 storage. Keep the actual allocator and registered MR unchanged.
    # Only create aliases at the exact addresses seen in the captured reader.
    for source in (0,4):
        d=a.children[source].split
        if len(d.main)!=24 or len(d.qsa)!=12 or d.capacity!=z.cap:raise RuntimeError('unexpected frame layout')
        typed=[]
        for j,(t,temporary) in enumerate(d.main):
            expected=(z.cap,2,64,256) if j<12 else (z.cap,2,256,64)
            if (t.dtype not in (torch.uint8,torch.float8_e5m2)or t.numel()!=z.cap*32768 or
                not t.is_contiguous()or t.device!=z.dev or t.data_ptr()%16):
                raise RuntimeError(('KV133 physical span',j,t.shape,t.stride(),t.dtype,t.device,z.dev))
            v=t.view(torch.float8_e5m2).view(expected)
            if v.data_ptr()!=t.data_ptr():raise RuntimeError('main alias copied')
            if j<12 and (v.data_ptr()not in z.keys or d.main[j+12][0].data_ptr()!=z.keys[v.data_ptr()][1]):
                raise RuntimeError(('main alias not captured',j))
            typed.append((v,temporary))
        for t,_ in d.qsa:
            if t.data_ptr() not in z.q or not t.is_contiguous()or t.numel()*t.element_size()!=z.cap*4096:
                raise RuntimeError(('QSA alias not captured',t.shape,t.stride(),t.dtype))
        log.info('KV133_ALIAS source=%d storage=%s shape=%s view=e5m2 main=24 qsa=12 copies=0',source,d.main[0][0].dtype,tuple(d.main[0][0].shape))
        d.main=typed

def reserve(a,key,indices):
    n=len(indices)
    # Bind before any completion controls exist. Keep the preflight and seed
    # on the original writes, with no compressed pages or leases until 2048.
    if a.active_sources!=(0,4) or not a.owners_only:raise RuntimeError('need owners 0/4')
    z=bridge133._current
    if z is None or z.room is not None or len(z.keys)!=12 or len(z.q)!=12:
        raise RuntimeError(('compact graphs not ready',len(z.keys)if z else 0,len(z.q)if z else 0))
    if not hasattr(a,'compact133'):
        bind_storage(a,z)
        g=Reader(a.children[0],a.children[4],exclusive=True)
        w=g.hist.link
        if w.cap!=z.cap or w.mask.device!=z.dev:
            raise RuntimeError(('cache geometry',w.cap,z.cap))
        if {t.data_ptr()for t in w.kv[:12]}!=set(z.keys)or {t.data_ptr()for t in w.kv[12:]}!={v[1]for v in z.keys.values()}:
            raise RuntimeError('receiver and captured KV pointers differ')
        if {a0.data_ptr()for a0,_ in w.a.split.qsa}!=set(z.q):
            raise RuntimeError('receiver and captured QSA pointers differ')
        a.compact133=g
        w.m.read=g.ordinary_read
        w.a.split._restore_rows=g.ordinary_write
        g.real133=False
        log.info('KV133_OWNER_READY cap=%d main=12 qsa=12 rank0=resident87 rank4=ordinary',w.cap)
    g=a.compact133
    w=g.hist.link
    if n!=2048:
        if g.real133 or n not in (8,2046) or w.m.read!=g.ordinary_read or w.a.split._restore_rows!=g.ordinary_write:
            raise RuntimeError(('unexpected non-private reservation',n))
        log.info('KV133_PREFLIGHT room=%d pages=%d',key,n)
        return
    if not g.real133:
        if w.a.rooms or g.hist.peer.rooms or g.phase!='free':raise RuntimeError('ordinary transfer still in flight')
        w.a.split._restore_rows=g.dispatch
        g.real133=True
    if not g.reserve(key,2048,packed_blocks=True,private_history=True,slots_match=True):
        raise RuntimeError('no compact reservation')
    g.initial133=g.hist.link.captures
    log.info('KV133_RESERVE room=%d pages=2048',key)

def commit(z,receiver):
    a=receiver.kv_mgr.kvserve
    key=z.room;g=a.compact133;w=g.hist.link
    if not a.complete(key) or not all(a.children[s].complete(key)for s in (0,4)):
        raise RuntimeError('incomplete main or secondary transfer')
    if w.captures<=0 or w.which!=9 or w.n!=2048 or w.key!=key or w.state!='sealed':
        raise RuntimeError(('incomplete packed restore',w.captures-g.initial133,w.n,w.key==key,w.state))
    g.acquire(key,remaining_states_complete=True)
    if g.need_ordinary(key):raise RuntimeError('unintended expanded path')
    z.gate=g
    # Source page addresses must coincide with the live request row, including
    # the four ordinary pages and each of the 64 token locations per page.
    original=w.a.rooms[key][3]
    if len(original)!=2048 or len(set(original))!=2048 or min(original)<1 or max(original)>=z.cap:
        raise RuntimeError('invalid private row')
    with torch.cuda.device(z.dev):
        z.order.copy_(torch.tensor(original,dtype=torch.int32,device=z.dev))
        z.mask.copy_(w.mask)
        expected=(z.order[:,None]*64+torch.arange(64,dtype=torch.int32,device=z.dev)[None,:]).flatten()
        wrong=(z.table[z.row,:131072]!=expected).any()
        bad=(z.mask.index_select(0,z.order[:2044])<0).any()|(z.mask.index_select(0,z.order[2044:])>=0).any()
        # The view uses exactly the same graph-visible addresses on each request.
        for source,_ in w.a.split.qsa:
            h=source.data_ptr();u,b=z.q[h]
            src=source.view(torch.bfloat16).view(z.cap,16,1,128)
            _q122[(4096,)](src,z.order,u,b,z.fault,z.cap,8,num_warps=4,num_stages=1)
        nerr,sloterr,maskerr=torch.stack([z.fault[0],wrong.int(),bad.int()]).tolist()
    if nerr or sloterr or maskerr:raise RuntimeError(('R133 QSA roundtrip, slots, mask',nerr,sloterr,maskerr))
    log.info('KV133_COMPACT room=%d pages=2044 tail=4 qsa_exact=12 bulk_frames=8 owner4_mirror=1 slot_checked=131072 new_graph_calls=%d',key,w.captures-g.initial133)

def retire(z):
    key=z.room;g=z.gate
    if g.phase!='ready' or g.route!='selected' or g.room!=key:raise RuntimeError('wrong release')
    # Synchronize the real final reader before returning pages to the allocator.
    st=torch.cuda.current_stream(z.dev)
    if st!=g.s: g.s.wait_stream(st)
    with torch.cuda.stream(g.s):
        g.ordinary(key)
        z.mask.fill_(-1)
        g.retire(key)
    if g.phase!='free':raise RuntimeError('lease retained')
    z.gate=None
    log.info('KV133_MATERIALIZE room=%d pages=2044 released=1',key)
