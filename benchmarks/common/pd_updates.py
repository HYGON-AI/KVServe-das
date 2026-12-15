"""Symmetric TP2 FP8 delivery. Preserve the original client, ranks, seeds and graph flags."""
from pathlib import Path
import collections
import hashlib
import json
import re
import shlex

ROOT = Path(__file__).resolve().parents[2]


def apply(work, plan):
    env = plan['env']
    if (plan['test_group'] != 'kvserve' or plan['pd_tp'] != 2
        or plan['length'] != 65536 or env.get('KVSERVE_PD_FRAME_PAGES') != '256'
        or env.get('KVSERVE_PD_PACKET127') != '1' or env.get('KVSERVE_PD_BULK_ENCODE') != '1'
        or env.get('KVSERVE_PD_EARLY_PREFIX') != '0'):
        raise ValueError('Unsupported 64K FP8 P/D plan')
    manifest = json.loads((ROOT/'MANIFEST.json').read_bytes())['files']

    def checked(name):
        path = (ROOT/name).resolve()
        if ROOT not in path.parents:
            raise ValueError(name)
        buf = path.read_bytes()
        if hashlib.sha256(buf).hexdigest() != manifest[name]:
            raise ValueError('Unexpected package file: ' + name)
        return buf

    mapping = json.loads(checked('kvserve/FILE_MAP.json'))['pd_tp2_1214']
    cfg = json.loads(checked('kvserve/adapters/pd/fp8_tp2/binding.json'))
    work = work.resolve()
    for rel, name in mapping.items():
        dst = work/rel
        if dst.is_symlink() or work not in dst.resolve().parents:
            raise ValueError(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(checked(name))
    worker = work/'worker.sh'
    src = worker.read_text()
    marker = 'for arg in "${extra[@]}"; do'
    old_moe = '  extra+=(-v "$PWD/hc-kernels/$decode_moe:/usr/local/lib/python3.10/dist-packages/aiter/fused_moe_c.py:ro")'
    if src.count(marker) != 1 or src.count(old_moe) != 1:
        raise ValueError('Original P/D launch template has changed')

    def flags(values):
        if not all(k.startswith(('KVSERVE_PD_', 'QWEN_')) and re.fullmatch('[a-zA-Z_0-9]+', k) for k in values):
            raise ValueError('Unexpected environment override')
        return ['-e ' + shlex.quote(k + '=' + v) for k,v in values.items()]

    mounts=[]
    for key,dest in cfg['mounts'].items():
        if key not in mapping or not re.fullmatch(r'store_model/[\w.-]+', key):
            raise ValueError(key)
        mounts.append('-v "$PWD/' + key + '":' + shlex.quote(dest + ':ro'))
    pre=flags(cfg['prefill'])+[
        '-v "$PWD/lc-overlay/prefill_delayer.py:$package/managers/prefill_delayer.py:ro"',
        '-v "$PWD/prefill_model/qwen_sparse_attn_backend.py:$package/layers/attention/qwen_sparse_attn_backend.py:ro"',
        '-v "$PWD/prefill_model/kvserve_fp8_history.py:$package/layers/attention/kvserve_fp8_history.py:ro"',
        '-v "$PWD/prefill_model/libcache-nd.so:/tmp/kvserve_cache_nd.so:ro"',
        '-e KVSERVE_FP8_CACHE_ND=/tmp/kvserve_cache_nd.so',
    ]
    dec=flags(cfg['decode']) + flags(cfg['model']) + mounts
    snippet='if [[ $role == prefill ]]; then\n  extra+=(' + ' '.join(pre) + ')\n'
    snippet+='else\n  extra+=(' + ' '.join(dec) + ')\nfi\n'
    src=src.replace(old_moe, '  : # Decode MoE supplied once by the validated FP8 overlay')
    worker.write_text(src.replace(marker, snippet + marker))
    plan.update(pd_codec_profile='fp8-1214',pd_fp8_bindings=cfg,
                pd_fp8_runtime_sha256={k:manifest[v] for k,v in mapping.items()})


def qualify(work, c):
    rows=[json.loads(s) for s in (work/'client.log').read_text().splitlines() if s.startswith('{')]
    rooms={str(r['room']) for r in rows if r['event']=='request' and not r['warmup']}
    if len(rooms)!=c['rounds']*20:
        raise RuntimeError('Unexpected number of measured P/D rooms')
    logs={role:(work/('evidence-kvserve-unified-'+c['tag']+'-'+role)/'model.log').read_text(errors='replace')
          for role in ('prefill','decode')}
    sent,received,wire_p,wire_d,paths=[collections.Counter() for _ in range(5)]
    calls=collections.Counter()
    for role,log in logs.items():
        for line in log.splitlines():
            rank=re.search(r'\bTP(\d+)\b',line)
            if not rank or 'room=' not in line:
                continue
            fields=dict(re.findall(r'(\w+)=([^\s]+)',line))
            if fields.get('room') not in rooms:
                continue
            key=(fields['room'],rank[1])
            if role=='prefill' and 'QWEN_PACKET127_SEND ' in line:
                sent[key]+=int(fields['pages'])
                wire_p[key]+=int(fields['wire'])
            if role=='decode' and 'QWEN_PACKET127_RESTORE ' in line:
                received[key]+=int(fields['pages'])
                wire_d[key]+=int(fields['wire'])
            if 'QWEN_FULL153_RESTORE ' in line and fields.get('tp2_path'):
                paths[key+(fields['tp2_path'],)]+=int(fields['pages'])
            for event in ('QWEN_REUSE_HIT','KVS_R0_OVERLAP','QWEN_READY_ACK','QWEN_STREAM_SLOT',
                          'QWEN_BULK_ENCODE','QWEN_FULL153_RESTORE','QWEN_KV_BYTES',
                          'KVS_R0_SECOND','KVS_R0_MOVING','KVS_TP2_SECOND_POST'):
                if event+' ' in line:
                    calls[event]+=1
    expect={(room,rank):1024 for room in rooms for rank in ('0','1')}
    expected_paths={k+('meta49_h1',):v for k,v in expect.items()}
    checks=dict(sender_pages=sent==expect,receiver_pages=received==expect,receiver_layout=paths==expected_paths,
                matching_frames=wire_p==wire_d and sum(wire_p.values())>0,
                table40=logs['decode'].count('KVS_TABLE40 main=')>=2 and 'r64m49h1.so' in logs['decode'],
                flat=all(('KVS_TP2_FLAT armed=1 rank='+r) in logs['prefill'] for r in ('0','1')),
                cohort=logs['prefill'].count("KVS_TP2_COHORT enabled=1")>=2 and
                  all("KVS_BOOTSTRAP_ADMIT rank="+r+" " in logs['prefill'] for r in ('0','1')),
                prefill_gather=set(re.findall(r'STORE_KV_GATHER rank_device=([0-9]+) batch=[0-9]+ length=65536 ',logs['prefill']))=={'0','1'},
                decode_model=all(logs['decode'].count('STORE_MODEL_HIT '+k)>=2 for k in ('QSA','HC','MOE')),
                r40=all('libstore-r40.so' in v for v in logs.values()),
                full_rank_layout=all('HETERO_REPLICA_ELIDED' not in v for v in logs.values()))
    report=dict(passed=all(checks.values()),checks=checks,requests=len(rooms),codec_calls=dict(calls),
                main_qsa_bytes=sum(wire_d.values()),restored_pages_by_path={n:sum(v for k,v in paths.items() if k[2]==n) for n in ('meta49_h1','selected153_h1')},
                model_dispatch={k:logs['decode'].count('STORE_MODEL_HIT '+k) for k in ('QSA','HC','MOE')},
                accuracy_verified=False)
    (work/'FP8_PD_CHECK.json').write_text(json.dumps(report,indent=2))
    if not report['passed']:
        raise RuntimeError('FP8 P/D runtime verification failed: '+str(report))
