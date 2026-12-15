"""Materialize the verified FP8 Store extensions for KVServe only."""
from pathlib import Path
import hashlib
import json
import re
import shlex

ROOT = Path(__file__).resolve().parents[2]


def apply(work, plan, profile='fp8-1214'):
    if plan.get('test_group') != 'kvserve' or plan.get('store_tp') != 4:
        raise ValueError('The FP8 Store extension is for KVServe only')
    manifest = json.loads((ROOT / 'MANIFEST.json').read_bytes())['files']

    def checked(name):
        path = (ROOT / name).resolve()
        if ROOT not in path.parents:
            raise ValueError(name)
        buf = path.read_bytes()
        if hashlib.sha256(buf).hexdigest() != manifest[name]:
            raise ValueError('Unexpected delivery file: ' + name)
        return buf

    mapping = json.loads(checked('kvserve/FILE_MAP.json'))['store_fp8_1214']
    config = json.loads(checked('kvserve/adapters/store/fp8_1214/binding.json'))
    split = profile == 'fp8-1214-split'
    slab = profile=='fp8-1214-slab'
    if slab:
        if plan['scene']!='hbm_cpu_offload':raise ValueError('Expected a CPU cache scene')
        mapping.update(json.loads(checked('kvserve/FILE_MAP.json'))['cpu_blocks_1214'])
        if plan['concurrency']==16:
            mapping.update(json.loads(checked('kvserve/FILE_MAP.json'))['cpu_reserve16_1214'])
    direct = split or slab or profile in ('fp8-1214-direct','fp8-1214-nd')
    wide = split or profile == 'fp8-1214-wide' or (profile=='fp8-1214-direct' and plan['scene']=='ssd_l3')
    if direct:
        mapping.update(json.loads(checked('kvserve/FILE_MAP.json'))['store_cache_nd'])
        config['mounts'].update({
            'store_model/kvserve_fp8_history.py':'/usr/local/lib/python3.10/dist-packages/sglang/srt/layers/attention/kvserve_fp8_history.py',
            'store_model/libcache-nd.so':'/tmp/kvserve_cache_nd.so',
        })
        plan['env']['KVSERVE_FP8_CACHE_ND']='/tmp/kvserve_cache_nd.so'

    if wide:
        if plan['scene']!='ssd_l3':
            raise ValueError('Wider read slabs require native SSD')
        mapping.update(json.loads(checked('kvserve/FILE_MAP.json'))['ssd_wide_1214'])
        plan['env']['KVSERVE_SSD_KV_WIDTH']='64'
    if split:
        mapping.update(json.loads(checked('kvserve/FILE_MAP.json'))['ssd_split_1214'])
        config['mounts']['store_model/libpage-rows.so']='/tmp/kvserve_page_rows.so'
        plan['env'].update(KVSERVE_FP8_PAGE_ROWS='/tmp/kvserve_page_rows.so',KVSERVE_SSD_STATE_FIRST='1')
    work = work.resolve()
    for rel, name in mapping.items():
        dst = work / rel
        if dst.is_symlink() or work not in dst.resolve().parents:
            raise ValueError(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(checked(name))
    script = work / 'start.sh'
    src = script.read_text()
    extra = ['-e KVSERVE_FP8_CACHE_ND=/tmp/kvserve_cache_nd.so'] if direct else []
    if split:
        extra += ['-e KVSERVE_FP8_PAGE_ROWS=/tmp/kvserve_page_rows.so','-e KVSERVE_SSD_STATE_FIRST=1']
    for rel, dest in config['mounts'].items():
        if not re.fullmatch(r'store_model/[\w.-]+', rel) or rel not in mapping:
            raise ValueError(rel)
        extra.append('-v "$PWD/' + rel + '":' + shlex.quote(dest + ':ro'))
    for key, value in config['environment'].items():
        if not key.startswith('QWEN_') or value != '1':
            raise ValueError(key)
        extra.append('-e ' + shlex.quote(key + '=' + value))

    def once(s, a, b):
        if s.count(a) != 1:
            raise ValueError('Store launch template changed: ' + a)
        return s.replace(a, b)

    if wide:
        src = once(src,'export KVSERVE_SSD_KV_WIDTH=32 KVSERVE_NATIVE_READERS=4',
                   'export KVSERVE_SSD_KV_WIDTH=64 KVSERVE_NATIVE_READERS=4')
        # Keep the same reserved pool, historical working set and concurrency.
    src = once(src, 'states=112', 'mounts+=(' + ' '.join(extra) + ')\nstates=112')
    src = once(src, 'mkdir "$code_dir/native"',
               'cp "$source_root/overlay/r40table.bin" "$code_dir/"\nmkdir "$code_dir/native"')
    src = once(src, 'sha256sum *.py *.so *.json native/*.so',
               'sha256sum *.py *.so *.json r40table.bin native/*.so')
    script.write_text(src)
    receipt = work / 'build_receipt.py'
    code = once(receipt.read_text(), 'def digest(path):',
                "LIBRARIES += ('native/libstore-r40.so',)\n\ndef digest(path):")
    code = once(code, '    return {p.relative_to',
                "    paths += list((ROOT/'store_model').glob('*')) + [ROOT/'overlay/r40table.bin', ROOT/'overlay/selected153-env.json']\n    return {p.relative_to")
    receipt.write_text(code)
    plan['store_profile'] = profile
    plan['fp8_store_bindings'] = config
    plan['fp8_store_runtime_sha256'] = {dst: manifest[name] for dst, name in mapping.items()}


def qualify(work, evidence):
    log = (evidence / 'model.log').read_text(errors='replace')
    ranks = sorted(set(map(int, re.findall(r'STORE_R40_BIND rank=(\d+)', log))))
    writes = log.count('STORE_R40_WRITE')
    markers = {key: log.count('STORE_MODEL_HIT ' + key) for key in ['QSA', 'MOE', 'HC']}
    details = dict(store_profile=json.loads((work/'PLAN.json').read_bytes())['store_profile'], bound_ranks=ranks, write_markers=writes,
                   model_dispatch_markers=markers, passed=(ranks == [0, 1, 2, 3] and writes >= 4),
                   accuracy_verified=False)
    if details['store_profile'] in ('fp8-1214-direct','fp8-1214-nd','fp8-1214-split','fp8-1214-slab'):
        seen = re.findall(r'STORE_KV_GATHER rank_device=([0-9]+) batch=([0-9]+) length=([0-9]+) dtype=e5m2 head=1', log)
        details['fp8_history_gather'] = [list(map(int,x)) for x in seen]
        details['passed'] = details['passed'] and all(v >= 4 for v in markers.values())
        expected = json.loads((work/'PLAN.json').read_bytes())
        if expected['length']==65536 and expected['concurrency'] in (8,16) and not expected.get('smoke'):
            details['passed'] = details['passed'] and {int(x[0]) for x in seen if int(x[2])>=65536}==set(range(4))
    if details['store_profile']=='fp8-1214-split':
        markers=re.findall(r'KVS_PAGE_ROWS rank_device=([0-9]+) pages=([0-9]+) stride=64',log)
        details['compact_page_indices']=[list(map(int,x)) for x in markers]
        if expected['length']==65536 and expected['concurrency'] in (8,16) and not expected.get('smoke'):
            details['passed']=details['passed'] and {int(i) for i,n in markers if int(n)>=1024}==set(range(4))
    (work / 'FP8_STORE_CHECK.json').write_text(json.dumps(details, indent=2))
    if not details['passed']:
        raise RuntimeError('R40 runtime not observed on all four ranks: ' + str(details))
