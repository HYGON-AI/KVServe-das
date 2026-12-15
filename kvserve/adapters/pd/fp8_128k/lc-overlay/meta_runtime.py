"""Sender lookup; receive must pass the same calibrated, graph-aware TP8 gate as the retained version."""
from r40meta import Lookup as _BigFrame, SIG, ENCODE, DECODE, META
class Lookup(_BigFrame):
    def __init__(self,codec,send,heads=2):
        if not send:raise RuntimeError("Candidate requires the calibrated rank-0 R40 restore branch")
        super().__init__(codec,send,heads)
