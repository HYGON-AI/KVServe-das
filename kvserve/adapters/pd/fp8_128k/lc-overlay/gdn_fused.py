# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Fuse GDN receive/restore submission without changing packet math or layout."""
import ctypes as C
import os
from pathlib import Path

import torch

from fp8_headmix_base127 import bind, call, mapped_pointer, P
from lc67_control import LC67Control


class FusedGDN:
    def __init__(self, original):
        self.state = original.state
        self.conv = original.conv
        self.stream = original.stream
        self.lock = original.lock
        if (self.state.dtype != torch.float32 or self.conv.dtype != torch.bfloat16
                or self.state.shape[0] != 36 or self.state.shape[:2] != self.conv.shape[:2]
                or tuple(self.state.shape[2:]) != (48, 128, 128)
                or tuple(self.conv.shape[2:]) != (10240, 3)
                or self.state.stride()[2:] != (128 * 128, 128, 1)
                or self.conv.stride()[2:] != (3, 1)):
            raise ValueError('Unqualified GDN state geometry')
        root = Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
        self.library = C.CDLL(str(root / 'libpd-gdn-fused.so'))
        self.protect = bind(self.library, 'pd_gdn_protect', [P] * 5 + [C.c_int64] * 4 + [P])
        self.unpack = bind(self.library, 'pd_gdn_restore_fused', [P] * 5 + [C.c_int64] * 4 + [P, P])
        self.args = torch.empty(2, dtype=torch.int64, pin_memory=True)
        self.host_args = (C.c_int64 * 2).from_address(self.args.data_ptr())
        with torch.cuda.device(self.state.device), torch.cuda.stream(self.stream):
            self.recurrent_packet = torch.empty((8, 36, 8 + 768 * 68), dtype=torch.uint8, device=self.state.device)
            self.conv_packet = torch.empty((8, 36, 8 + 30 * 68), dtype=torch.uint8, device=self.state.device)
            self.status = torch.empty(16, dtype=torch.int32, device=self.state.device)
            self.pointers = (self.state.data_ptr(), self.conv.data_ptr(), self.recurrent_packet.data_ptr(),
                             self.conv_packet.data_ptr(), mapped_pointer(self.args))
            self.control = LC67Control(C.CDLL(str(root / 'libpage-control-batch-1.so')), self.stream)
        self.strides = (*self.state.stride()[:2], *self.conv.stride()[:2])
        self.byte_strides = tuple(stride * size for stride, size in zip(self.strides, (4, 4, 2, 2)))

    def _capture(self):
        controller = self.control
        stream = self.stream.cuda_stream
        # Capture alone records calls. A warmup would overwrite the incoming
        # packet at its in-place landing address before the first actual replay.
        controller._call('lc67_capture_begin')
        try:
            call(self.protect, *self.pointers, *self.byte_strides, stream)
            call(self.unpack, *self.pointers, *self.strides, self.status.data_ptr(), stream)
            controller._call('lc67_capture_end', self.status.data_ptr(), 16)
        except BaseException:
            controller.functions['lc67_capture_abort'](controller.handle, stream)
            raise
        controller.counts.add(16)

    def restore(self, slot, room):
        if (room % 512) // 128 != 2 or not 0 < slot < self.state.shape[1]:
            raise ValueError('GDN destination or mode')
        with self.lock, torch.cuda.device(self.state.device), torch.cuda.stream(self.stream):
            self.host_args[0] = slot
            self.host_args[1] = room
            if 16 not in self.control.counts:
                self._capture()
            try:
                status = self.control.encode(16)
            finally:
                # End the lease before changing the host arguments, reading
                # restored state on the model stream, or recycling the slot.
                self.stream.synchronize()
            if any(status):
                raise RuntimeError('Missing or stale GDN shard in fused restore')
