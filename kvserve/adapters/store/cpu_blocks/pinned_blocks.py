"""Fixed-capacity rank-local CPU LRU storage with demand-pinned backing.

The owner's arena lock serializes reservations, fills and lookups. Published
regions keep their block owners across all read streams until pool teardown.
Offsets and replacement decisions do not depend on physical allocation order.
"""
import torch


class PinnedBlocks:
    def __init__(self, capacity, block_bytes=256<<20, *, pin_memory=True, lazy=False):
        if type(capacity) is not int or type(block_bytes) is not int or min(capacity,block_bytes)<=0:
            raise ValueError('Invalid block capacity')
        self._n = capacity
        self.width = block_bytes
        self.blocks = [None] * ((capacity + block_bytes - 1) // block_bytes)
        self.pin_memory = pin_memory
        self.backed_bytes = 0
        self.backed_blocks = 0
        # Even an empty cache verifies the pinned allocator before serving.
        for i in range(1 if lazy else len(self.blocks)):
            self._materialize(i)
        if not lazy and self.backed_bytes != self._n:
            raise RuntimeError('CPU arena allocation incomplete')

    def _materialize(self, i):
        part = self.blocks[i]
        if part is None:
            size = min(self.width, self._n-i*self.width)
            part = torch.empty(size, dtype=torch.uint8, device='cpu', pin_memory=self.pin_memory)
            if self.pin_memory and not part.is_pinned():
                raise RuntimeError('Pinned buffer unavailable')
            self.blocks[i] = part
            self.backed_bytes += size
            self.backed_blocks += 1
        return part

    def numel(self):
        return self._n

    def transfer(self, off, view, write):
        n = view.numel()
        if (off < 0 or n <= 0 or off > self._n-n or view.dtype != torch.uint8
                or view.ndim != 1 or not view.is_contiguous()):
            raise ValueError('Invalid CPU KV range')
        start, last = off//self.width, (off+n-1)//self.width
        # Allocate every required block before issuing any async copy. Failed
        # reservations never publish an entry. A GET cannot create empty data.
        for i in range(start, last+1):
            if self.blocks[i] is None:
                if not write:
                    raise RuntimeError('Read of unbacked CPU KV block')
                self._materialize(i)
        j = 0
        while j < n:
            idx, k = divmod(off+j, self.width)
            take = min(n-j, self.width-k)
            cpu = self.blocks[idx][k:k+take]
            dev = view[j:j+take]
            if write:
                cpu.copy_(dev, non_blocking=True)
            else:
                dev.copy_(cpu, non_blocking=True)
            j += take
