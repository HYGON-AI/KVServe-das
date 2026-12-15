"""Bounded startup backing for the TP4, 16-session CPU cache.

16 GiB remains the logical per-rank budget. Reserving the first 3 GiB does
not insert cache entries, acquire leases, copy data or change LRU order.
The remainder uses the exact same first-touch policy as the 8-session cache.
"""
import time

from cpu_memory_io_core import CPUMemoryIO as _Base


class CPUMemoryIO(_Base):
    def __init__(self, directory, rank, sizes, leases, event, widths=None, pitched=()):
        super().__init__(directory, rank, sizes, leases, event, widths, pitched)
        begin = time.monotonic_ns()
        pool = self.arena.buffer
        prefix = min(3 << 30, pool.numel())
        count = (prefix + pool.width - 1) // pool.width
        try:
            with self.arena.lock:
                for i in range(count):
                    pool._materialize(i)
                if (pool.backed_bytes != min(pool.numel(), count * pool.width)
                        or pool.backed_blocks != count or self.arena.entries
                        or self.arena.total_free != pool.numel()):
                    raise RuntimeError("CPU backing changed cache occupancy")
            self.event("cpu_blocks_reserved", capacity_bytes=pool.numel(),
                       block_bytes=pool.width, blocks=count,
                       allocated_bytes=pool.backed_bytes, resident_bytes=0,
                       allocation_ns=time.monotonic_ns()-begin,
                       allocation_policy="startup_prefix_then_first_write", pinned=True)
        except BaseException:
            self.close()
            raise

    def _sync_index(self):
        """PUT already published each new row. Only releases need pruning.

        The pinned arena increases evictions on every published removal. Use
        the original full sweep on a counter change or a size mismatch. A
        failed reservation that evicts rows is accounted for on the next PUT.
        """
        arena = self.arena
        with arena.lock:
            count = arena.evictions
            if (count == getattr(self, '_indexed_evictions', 0)
                    and sum(len(b.index) for b in self.backends.values()) == len(arena.entries)):
                return
            super()._sync_index()
            self._indexed_evictions = count
