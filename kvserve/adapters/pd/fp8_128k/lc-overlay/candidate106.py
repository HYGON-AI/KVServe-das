"""Opt-in KVServe D reader. Never enabled just by importing this module.
The caller must own the single sequence on this local attention rank. P, the
other owner, GDN, PLE, the model and all other requests are left untouched.
"""
from gate103 import SingleRoom
from short105 import Occupied

class Reader(SingleRoom):
    def __init__(self,primary,secondary,*,exclusive=False):
        super().__init__(primary,secondary,exclusive=exclusive)
        self.occupied=Occupied(self.hist.link,2)
        self.hist.mirror=self.occupied
        self.fn=self.occupied.expand
    def _restore(self):
        try:
            super()._restore()
        except BaseException:
            self.phase='failed'
            raise
    def reserve(self,key,page_count,*,packed_blocks=False,private_history=False,slots_match=False):
        # The release ABI permits ordinary preflight/warmup, including a 254-page
        # last packet. Require all route capabilities before changing the layout.
        select=(page_count==2048 and packed_blocks is True and
                private_history is True and slots_match is True)
        self.prepare(key,compact=select,consumer='selected' if select else 'ordinary')
        return select
    def consume(self,key,plan):
        self._check(key)
        if self.route!='selected':
            raise RuntimeError('ordinary KV must use the pre-existing reader')
        self.read(key,plan)
    def acquire(self,key,*,remaining_states_complete):
        try:
            super().acquire(key,remaining_states_complete=remaining_states_complete)
        except BaseException:
            if self.phase=='incoming' and self.hist.link.state in ('reading','failed'):
                self.phase='failed'
            raise
    def need_ordinary(self,key):
        # Read the flag on the host before dispatching the old reader. Any
        # surprise consumer must first request materialization via ordinary().
        self._check(key)
        return self.route in ('ordinary','restored')
