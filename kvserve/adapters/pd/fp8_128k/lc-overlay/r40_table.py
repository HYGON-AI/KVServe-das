# Modified by Hygon Information Technology Co., Ltd., 2026.

EXPECTED='45af28c7ba78072ccb9baf557517d618c8ef1b9ab6875f4737425d9cba0aa3c0'
"""Four decode tables determined by layer type and existing 2/3-level selection."""
import hashlib,torch,os
from pathlib import Path
def initialize40(gpu):
    path=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'r40table.bin'
    blob=path.read_bytes()
    if len(blob)!=1024 or hashlib.sha256(blob).hexdigest()!=EXPECTED:
        raise ValueError('Reconstruction lookup signature mismatch')
    if gpu.dtype!=torch.uint8 or gpu.numel()!=2*65536*4:
        raise ValueError('Unexpected lookup length')
    table=torch.frombuffer(bytearray(blob),dtype=torch.uint8).reshape(4,256).to(gpu.device)
    old=gpu[65536*4:].long()
    return torch.cat([gpu[:65536*4],table[:,old].reshape(-1)]).contiguous()
