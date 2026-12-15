"""LC-only, bounded ingress collection before the existing TP broadcast.

HBM KVServe only. When an idle worker has already gathered at least
half of its scheduling capacity, allow it to fill the same native batch
instead of re-entering Prefill for the short remainder. Never modify
max_running_requests, request order, model math or the broadcast.
All collection time is included in client TTFT.
"""
import functools,math,os,time

def collect(initial,*,active,is_generate,poll,receive,wait_ms,limit,clock=time.monotonic,target=None):
    if not initial or active or not all(is_generate(v) for v in initial) or wait_ms<=0:
        return initial,0.0
    started=clock()
    base=min(100.0,wait_ms)
    deadline=started+base/1000
    hard_stop=started+wait_ms/1000
    enough=max(2,(target+1)//2) if target else None
    if enough is not None and len(initial)>=enough:
        deadline=hard_stop
    while (limit<0 or len(initial)<limit) and clock()<deadline and (target is None or len(initial)<target):
        timeout=max(1,min(2,math.ceil((deadline-clock())*1000)))
        if not poll(timeout):continue
        value=receive()
        if value is None:continue
        initial.append(value)
        if not is_generate(value):break
        if enough is not None and len(initial)>=enough:
            deadline=hard_stop
    if target is not None and len(initial)>=target:
        while (limit<0 or len(initial)<limit) and clock()<deadline and poll(0):
            value=receive()
            if value is None:break
            initial.append(value)
            if not is_generate(value):break
    return initial,(clock()-started)*1000

def install(owner):
    import zmq
    from sglang.srt.managers.scheduler_components.request_receiver import SchedulerRequestReceiver
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput,sock_recv
    if getattr(SchedulerRequestReceiver,'_kvserve_lc_burst',False):return
    wait_ms=float(os.environ.get('KVSERVE_LC_INGRESS_WAIT_MS','100'))
    if not 0<=wait_ms<=220:raise ValueError('LC ingress window must be 0..220ms')
    old=SchedulerRequestReceiver._pull_raw_reqs
    @functools.wraps(old)
    def pull(receiver):
        values=old(receiver)
        # Other TP ranks return None here. All ranks still perform exactly the
        # original single broadcast; only the ingress rank polls its own socket.
        if not values or not isinstance(receiver.recv_from_tokenizer,zmq.Socket):return values
        try:last=receiver.get_last_batch()
        except AttributeError:return values
        active=bool(last is not None and any(not r.finished() for r in getattr(last,'reqs',())))
        cap=receiver.server_args.max_running_requests or 1
        if active or len(values)>=cap:return values
        before=len(values)
        def receive():
            try:return sock_recv(receiver.recv_from_tokenizer,zmq.NOBLOCK)
            except zmq.ZMQError:return None
        values,elapsed=collect(values,active=False,is_generate=lambda v:isinstance(v,TokenizedGenerateReqInput),
            poll=receiver.recv_from_tokenizer.poll,receive=receive,wait_ms=wait_ms,
            limit=receiver.max_recv_per_poll,target=cap)
        if elapsed:
            owner._event('lc_ingress_coalesced',before=before,after=len(values),wait_ms=elapsed,max_wait_ms=wait_ms,
                         placement='before existing TP broadcast',model_arithmetic_changed=False,
                         native_cap=cap,base_ms=min(wait_ms,100.0),policy='idle_half_to_cap')
        return values
    SchedulerRequestReceiver._pull_raw_reqs=pull
    SchedulerRequestReceiver._kvserve_lc_burst=True
    activate(owner)

"""KVServe-only HBM full-page recycling for the fixed CPU offload backend.

The eviction path already owns device token indices. Represent the page set
as a byte mask bounded by the actual pool. Keep the allocator's ordered,
deduplicated result, reserved page zero, pending releases and deferred groups.
No scheduler timing, memory budget, or attention computation is changed.
"""
def release_unique(torch,pool,slots):
    """Return True if handled. On a guard miss no allocator state is mutated."""
    if not pool.is_not_in_free_group or pool.debug_mode or slots.ndim!=1:
        return False
    limit=pool.num_pages
    if not (0<limit<=262144 and 0<slots.numel() and pool.page_size==64):
        return False
    free,held=pool.free_pages,pool.release_pages
    if (slots.dtype not in (torch.int32,torch.int64) or free.dtype!=torch.int64
            or held.dtype!=torch.int64 or slots.device!=free.device or slots.device!=held.device
            or free.ndim!=1 or held.ndim!=1):
        return False
    # Clamp invalid values before indexing. The extra byte distinguishes
    # an out-of-range value from valid IDs; let the native allocator handle it.
    mask=torch.zeros(limit+2,dtype=torch.uint8,device=free.device)
    ids=torch.div(slots,64,rounding_mode='floor').long()
    ids.clamp_(0,limit+1)
    mask.index_fill_(0,ids,1)
    if mask[-1].item():return False
    # Out-of-domain legacy entries cannot intersect any valid page. Never
    # address outside the mask, even if an earlier call used the fallback.
    mask.index_fill_(0,free.clamp(0,limit+1),0)
    if held.numel():mask.index_fill_(0,held.clamp(0,limit+1),0)
    mask[:1].zero_()
    valid=torch.nonzero(mask,as_tuple=True)[0]
    if valid.numel():pool._release_page_ids(valid)
    return True

def activate(owner):
    import torch,resource,functools,time
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot
    from sglang.srt.mem_cache.unified_cache.components.full_component import FullComponent
    native=FullComponent.apply_component_action

    @functools.wraps(native)
    def handle(component,action):
        cache=component.cache
        if (not isinstance(action,FreeComponentDeviceSlot)
                or getattr(getattr(cache,'linker',None),'cache_linker',None) is not owner
                or cache.is_swa_enabled):
            return native(component,action)
        pool=cache.token_to_kv_pool_allocator
        if type(pool) is not PagedTokenToKVPoolAllocator:
            return native(component,action)
        # Emit host timestamps only. Do not insert extra barriers for timing.
        start=time.monotonic_ns()
        u0=resource.getrusage(resource.RUSAGE_THREAD)
        handled=0
        fallback=0
        count=0
        for slots in action.indices:
            count+=slots.numel()
            if release_unique(torch,pool,slots):
                handled+=1
            else:
                pool.free(slots)
                fallback+=1
        stop=time.monotonic_ns()
        u1=resource.getrusage(resource.RUSAGE_THREAD)
        owner._event('kv16_page_return',start_ns=start,end_ns=stop,handled=handled,
                     fallback=fallback,indices=count,capacity=pool.num_pages,
                     minflt=u1.ru_minflt-u0.ru_minflt,majflt=u1.ru_majflt-u0.ru_majflt)
    FullComponent.apply_component_action=handle
    owner._event('kv16_page_handler',policy='bounded_full_page_mask',native_group_release=True)
