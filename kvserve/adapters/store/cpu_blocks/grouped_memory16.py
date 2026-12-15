"""Keep the original four-page codec and leases. Avoid scanning unchanged
physical keys twice per PUT on KVServe's bounded CPU cache.
"""
from grouped_storage_core import CAPACITY, BUNDLE, GroupLeases
from grouped_storage_core import grouped_backend as _grouped_backend


def grouped_backend(Base):
    parent = _grouped_backend(Base)

    class GroupedIO(parent):
        def _prune_cpu(self):
            if not hasattr(self.base, 'arena'):
                return super()._prune_cpu()
            pool = self.base.arena
            # The caller already holds the group lock. Use the same lock order
            # as PUT/lookup, and never infer physical hits from this shortcut.
            with pool.lock:
                n = pool.evictions
                if (n == getattr(self, '_pruned_evictions', 0)
                        and len(self.members) <= len(pool.entries)):
                    return
                super()._prune_cpu()
                self._pruned_evictions = n

    return GroupedIO
