import json,hashlib
from pathlib import Path
def rank_levels(rank,tp=4):
 assert tp in (2,4,8) and 0<=rank<tp
 p=Path(__file__).with_name('handoff115-head-mask.json');raw=p.read_bytes();m=json.loads(raw);head=rank//(tp//2)
 return [3 if m[str(l)]==head else 2 for l in range(3,48,4)],hashlib.sha256(raw).hexdigest(),head
