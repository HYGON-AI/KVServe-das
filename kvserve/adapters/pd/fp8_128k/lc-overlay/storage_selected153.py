# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Production binding of retained selected153. No benchmark defaults inferred."""
import os,json
from pathlib import Path
env=json.loads(Path(__file__).with_name('selected153-env.json').read_text())
for key in ('CODEC_OPT','RESTORE_VARIANT','RESTORE_OCC','VALUE_EXTREMA','KV_ENCODE',
            'RESTORE_PORT_LIB','TRANSFER_PACKET_LIB','KEY_PORT_LIB','MIXED_PORT_LIB'):
    os.environ[key]=str(env[key])
from fp8_headmix_codec_v127 import LC67Codec as Selected
from fp8_headmix_base127 import OPTIONS
if OPTIONS != set(env['CODEC_OPT'].split(',')):
    raise RuntimeError('Selected153 import-order mismatch: shared FP8 module loaded before selected options; configure CODEC_OPT before worker startup')
from headmix_config115 import rank_levels

class StorageCodec(Selected):
    backend='selected153_FP8_MixHQ_levels23_LC_QSA_INT4_noHad_group4'
    def __init__(self,groups,stream,rank,tp_size):
        levels,mask,head=rank_levels(rank,tp_size)
        super().__init__(groups,stream,levels)
        self.mask_sha256=mask;self.unique_head=head
        self.kv_head=head;self.levels=levels
        self.encoder_pages=int(os.getenv('KVSERVE_PD_CODEC_BATCH_PAGES','32'))
        if self.encoder_pages not in (32,64,128,256):raise ValueError('Codec batch pages')
        if self.encoder_pages>32:
            import ctypes as C
            from fp8_headmix_base127 import bind,QuantPart,P,I
            root=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
            self._expanded=[C.CDLL(str(root/n)) for n in ('libpd-wide-key.so','libpd-wide-mixed.so','libpd-wide-packet.so')]
            self.key=bind(self._expanded[0],'headmix_key_tile',[QuantPart,P,P,I,I,P])
            self.mixed_encode=bind(self._expanded[1],'headmix_mixed_0_3',[P,QuantPart,P,I,I,P,P,P])
            self.finish_packet=bind(self._expanded[2],'headmix_finish_packetfast',[P,P,P,P,P,P,P,P,P,P,I,I,P])
        import logging
        logging.getLogger(__name__).info('KVS_CODEC_BATCH pages=%d quant_group_pages=4 expanded=%d',self.encoder_pages,int(self.encoder_pages>32))

        self.stats['selected153_storage_binding']=1
        self.stats['hadamard']=0
        self.stats['full_layers']=12
        import logging
        logging.getLogger(__name__).info('SELECTED153_BIND rank=%d tp=%d restore_lib=%s options=%s',rank,tp_size,self._restore_opt._name,','.join(sorted(OPTIONS)))

def create_main(groups,stream,rank,tp_size):
    return StorageCodec(groups,stream,rank,tp_size)
