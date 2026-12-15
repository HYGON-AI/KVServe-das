"""Production binding of retained selected153. No benchmark defaults inferred."""
import os,json
from pathlib import Path
env=json.loads(Path(__file__).with_name('selected153-env.json').read_text())
for key in ('CODEC_OPT','RESTORE_VARIANT','RESTORE_OCC','VALUE_EXTREMA','KV_ENCODE',
            'RESTORE_PORT_LIB','TRANSFER_PACKET_LIB','KEY_PORT_LIB','MIXED_PORT_LIB'):
    os.environ[key]=str(env[key])
from fp8_headmix_codec_v127 import LC67Codec as Selected
from headmix_config115 import rank_levels

class StorageCodec(Selected):
    backend='selected153_FP8_MixHQ_levels23_LC_QSA_INT4_noHad_group4'
    def __init__(self,groups,stream,rank,tp_size):
        levels,mask,head=rank_levels(rank,tp_size)
        super().__init__(groups,stream,levels)
        self.mask_sha256=mask;self.unique_head=head
        self.kv_head=head;self.levels=levels
        self.stats['selected153_storage_binding']=1
        self.stats['hadamard']=0
        self.stats['full_layers']=12
        if len(levels)!=12 or set(levels)!={2,3} or tp_size!=4 or self._restore_opt.kvserve_store_r40_version()!=40:
            raise RuntimeError('Unexpected Store FP8 restore layout or library')
        print(f'STORE_R40_BIND rank={rank} head={head} levels=2,3 layers=12 grouped=4 table=45af28c7ba78',flush=True)
    def restore(self,wire,pairs):
        result=super().restore(wire,pairs)
        if pairs and not self.stats.get('store_r40_exercised'):
            self.stats['store_r40_exercised']=1
            print(f'STORE_R40_WRITE head={self.unique_head} pages={len(pairs)}',flush=True)
        return result

def create_main(groups,stream,rank,tp_size):
    return StorageCodec(groups,stream,rank,tp_size)
