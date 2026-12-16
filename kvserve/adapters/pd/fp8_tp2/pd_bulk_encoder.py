# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Batch the existing selected153 32-page kernels without changing packet math.

One graph encodes an entire P/D frame, compacts its packet bytes, then publishes
all lengths. Pinned inputs are retained until native completion. Outer RDMA ACK
continues to own output-buffer lifetime.
"""
import ctypes as C
import os
import time,logging
log=logging.getLogger(__name__)
from pathlib import Path
import torch
from fp8_headmix_base127 import bind,call,mapped_pointer,P,I
from fp8_headmix_codec_v127 import CAPACITY

class BulkEncoder:
 def __init__(self,codec,max_pages,elide_qsa=False,source_rank=None):
  assert 1<=max_pages<=512
  self.codec=codec;self.stream=codec.stream;self.limit=max_pages;self.chunk=getattr(codec,"encoder_pages",32)
  root=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
  self.lib=C.CDLL(str(root/'libpd-bulk-control.so'))
  self.ops=C.CDLL(str(root/'libpd-bulk-packet.so'))
  self.create=self.lib.lc67_control_create;self.create.argtypes=[];self.create.restype=P
  self.begin=bind(self.lib,'lc67_capture_begin',[P,P])
  self.end=bind(self.lib,'lc67_capture_end',[P,P,P,I])
  self.abort=bind(self.lib,'lc67_capture_abort',[P,P])
  self.launch=bind(self.lib,'lc67_encode_launch_wait',[P,P,I,P,C.c_uint])
  self.destroy=bind(self.lib,'lc67_control_destroy',[P,P])
  self.copy=bind(self.ops,'pd_bulk_copy_lengths',[P,P,I,P])
  self.compact=bind(self.ops,'pd_bulk_compact',[P,P,P,P,I,I,P])
  self.elide_qsa=bool(elide_qsa)
  if self.elide_qsa:
   self.qsa_ops=C.CDLL(str(root/'libpd-qsa-elide.so'))
   self.compact=bind(self.qsa_ops,'pd_bulk_compact_without_qsa',[P,P,P,P,I,I,P])
  self.compact_large=None
  if self.elide_qsa and os.getenv('KVSERVE_PD_PACK_STRIPE')=='1':
   self.pack_ops=C.CDLL(str(root/'libpd-pack-stripe.so'))
   self.compact_large=bind(self.pack_ops,'pd_compact_v4_elide',[P,P,P,P,I,I,P])
  self.large_publish=None
  self.source_rank=source_rank
  if source_rank in (0,1) and not elide_qsa and os.getenv('KVSERVE_PD_R0_PUBLISH')=='post14v4.so':
   self.wide_lib=C.CDLL(str(root/'post14v4.so'))
   create=self.wide_lib.lc67_control_create;create.argtypes=[];create.restype=P
   self.large_publish=(create,bind(self.wide_lib,'lc67_capture_begin',[P,P]),
     bind(self.wide_lib,'lc67_capture_end',[P,P,P,I]),bind(self.wide_lib,'lc67_capture_abort',[P,P]),
     bind(self.wide_lib,'lc67_encode_launch_wait',[P,P,I,P,C.c_uint]),bind(self.wide_lib,'lc67_control_destroy',[P,P]))
  self.default_publish=(self.create,self.begin,self.end,self.abort,self.launch,self.destroy)
  self.host=torch.empty(max_pages+3,dtype=torch.int64,pin_memory=True)
  self.values=(C.c_int64*(max_pages+3)).from_address(self.host.data_ptr())
  self.row_pointer=mapped_pointer(self.host)
  with torch.cuda.stream(self.stream):
   self.wire=torch.empty((max_pages,CAPACITY),device=codec.device,dtype=torch.uint8)
   self.used=torch.empty(max_pages,device=codec.device,dtype=torch.int32)
   self.offsets=torch.empty(max_pages,device=codec.device,dtype=torch.int64)
  self.capture_only=os.getenv('KVSERVE_PD_ENCODE_WARMUP')=='capture'
  self.lengths=(I*512)();self.controls={};self.failed=False
  self.prepare_rows=None
  if os.getenv('KVSERVE_PD_SENDPREP')=='1':
   self.prep=C.PyDLL(str(root/'libpd-sendprep.so'))
   self.prepare_rows=bind(self.prep,'kvserve_bulk_rows',[C.py_object,P,I,C.c_int64])
   self.copy_sizes=bind(self.prep,'kvserve_bulk_sizes',[P,C.py_object,I,I])
   self.host_pointer=self.host.data_ptr()
   self.lengths_pointer=C.addressof(self.lengths)

 def _kernels(self,frame,count):
  c=self.codec;stream=self.stream.cuda_stream;saved=c.row_address
  try:
   for first in range(0,count,self.chunk):
    n=min(self.chunk,count-first);c.row_address=self.row_pointer+first*8
    c._launch_encode(self.wire[first:],n)
    call(self.copy,self.used.data_ptr()+first*4,c.used.data_ptr(),n,stream)
   compact=self.compact_large if count in (252,256) and self.compact_large is not None else self.compact
   call(compact,self.wire.data_ptr(),frame.data_ptr(),self.used.data_ptr(),self.offsets.data_ptr(),count,CAPACITY,stream)
  finally:c.row_address=saved

 def _publish_ops(self,count):
  if self.large_publish is not None and count in (252,256):return self.large_publish
  return self.default_publish

 def encode(self,frame,rows):
  if self.failed:raise RuntimeError('Poisoned bulk encoder')
  count=len(rows)
  if not 1<=count<=self.limit:raise ValueError('Bulk row bounds')
  prepared=self.prepare_rows(rows,self.host_pointer,self.limit,self.codec.blocks) if self.prepare_rows is not None else 0
  if prepared < 0:raise ValueError('Bulk row bounds')
  if not prepared:
   if any(not 0<=r<self.codec.blocks for r in rows):raise ValueError('Bulk row bounds')
   for i,r in enumerate(rows):self.values[i]=r
   for i in range(count,(count+3)//4*4):self.values[i]=rows[-1]
  detail_start=time.perf_counter_ns()
  self.codec._encoder()
  bind_done=time.perf_counter_ns()
  key=(frame.data_ptr(),count)
  stream=self.stream.cuda_stream
  captured=key not in self.controls
  create,begin,end,abort,launch,_destroy=self._publish_ops(count)
  try:
   if key not in self.controls:
    control=create()
    if not control:raise RuntimeError('Bulk control allocation')
    self.controls[key]=control
    if self.large_publish is not None:
     log.info("KVS_PUBLISH_CAPTURE rank=%d count=%d fast=%d",self.source_rank,count,int(launch is self.large_publish[4]))
    if not self.capture_only:
     self._kernels(frame,count);self.stream.synchronize()
    call(begin,control,stream)
    try:self._kernels(frame,count);call(end,control,stream,self.used.data_ptr(),count)
    except BaseException:abort(control,stream);raise
   capture_done=time.perf_counter_ns()
   call(launch,self.controls[key],stream,count,self.lengths,20000)
   wait_done=time.perf_counter_ns()
   if wait_done-detail_start>10000000:
    log.info("QWEN_BULK_SLOW pages=%d capture=%d bind_ms=%.3f capture_ms=%.3f wait_ms=%.3f",count,captured,(bind_done-detail_start)/1e6,(capture_done-bind_done)/1e6,(wait_done-capture_done)/1e6)
   if self.prepare_rows is not None:
    sizes=[None]*count
    if self.copy_sizes(self.lengths_pointer,sizes,count,CAPACITY)!=count:raise ValueError('Bulk packet size')
    return sizes
   sizes=list(self.lengths[:count])
   if any(not 15864<=n<=CAPACITY for n in sizes):raise ValueError('Bulk packet size')
   return sizes
  except BaseException:
   self.failed=True
   # Drain before any encoder-owned descriptor or intermediate buffer dies.
   self.stream.synchronize()
   raise

 def close(self):
  self.stream.synchronize()
  for key,control in self.controls.items():
   call(self._publish_ops(key[1])[5],control,self.stream.cuda_stream)
  self.controls.clear()
