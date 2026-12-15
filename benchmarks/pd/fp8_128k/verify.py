"""Validate saved two-node workload evidence. No network access and no new inference."""
import argparse, collections, gzip, json, re, statistics, sys
from pathlib import Path

def validate(folder,stage):
    if not __debug__:raise RuntimeError('Python checks must be enabled')
    def read(name):return gzip.decompress((folder/name).read_bytes()).decode('utf-8','replace')
    assert read('prefill-client.status.gz').strip()=='0'
    events=[json.loads(s) for s in read('prefill-client.jsonl.gz').splitlines() if s.startswith('{')]
    cfg=next(x for x in events if x['event']=='configuration')
    summary=next(x for x in events if x['event']=='run_summary')
    rows=[x for x in events if x['event']=='request']
    assert len(rows)==len({r['room'] for r in rows})==summary['requests']==8
    rooms={str(r['room']) for r in rows}
    formal=stage=='formal'
    pages=2048 if formal else 8
    output=1024 if formal else 4
    assert cfg['arm']=='D' and cfg['concurrency']==8 and cfg['waves']==1
    assert all(r['input_tokens']==pages*64 and r['output_tokens']==len(r['output_ids'])==output for r in rows)
    src=read('prefill-server.log.gz');dst=read('decode-server.log.gz')
    def fields(s):return dict(re.findall(r'(\w+)=([^,\s]+)',s))
    def items(marker,text=dst,filtered=True):
        values=[fields(s) for s in text.splitlines() if marker+' ' in s]
        return [d for d in values if not filtered or d.get('room') in rooms]
    for role,text in [('prefill',src),('decode',dst)]:
        meta=json.loads(read(role+'-inspect.json.gz'))
        cmd=meta['Config']['Cmd']
        assert '--disable-prefill-cuda-graph' in cmd
        assert ('--disable-radix-cache' in cmd)==(role=='decode')
        assert cmd[cmd.index('--kv-cache-dtype')+1]=='fp8_e5m2'
        assert cmd[cmd.index('--tp-size')+1]==cmd[cmd.index('--ep-size')+1]=='8'
        if role=='decode':
            assert '--disable-decode-cuda-graph' not in cmd and 'breakable' in cmd
            assert '--enable-dp-attention'in cmd and 'KV133_LAYOUT=expanded' in meta['Config']['Env']
        assert meta['Image']==json.loads((Path(__file__).with_name('profile.json')).read_bytes())['image']
        bindings=[s for s in text.splitlines() if 'SELECTED153_BIND ' in s]
        assert len(bindings)>=(8 if role=='prefill' else 64) and all('libmain140-compact3.so' in s and 'kvencode' in s and 'restoreport' in s for s in bindings)
    assert any('format=selected153-dense-pd-v49' in x and 'encode=1' in x for x in src.splitlines())
    assert sum('KVS_R0_DENSE ' in x and 'format=selected153-dense-pd-v49' in x and 'decode=1' in x for x in dst.splitlines())==8
    proj=items('KV133_PROJECTION',dst,False)
    assert len(proj)==96 and all(x['side']=='0' for x in proj)
    assert not any(items(k,dst,False) for k in ['KV133_INDEX','KV133_COMPACT','KV133_MATERIALIZE','KV133_RESERVE'])
    main=items('HETERO_MAIN_RESTORE');gdn=items('HETERO_GDN_FUSED')
    restore={}
    for room in rooms:
        parts=[a for a in main if a['room']==room]
        assert {r['source'] for r in parts}=={'0','4'}
        for rank in ('0','4'):
            seg=[a for a in parts if a['source']==rank]
            assert sum(int(t['pages']) for t in seg)==pages and all(t['direct']=='1' and int(t['qsa_owner'])==int(rank=='0') for t in seg)
        shards=[g for g in gdn if g['room']==room]
        assert len(shards)==1 and shards[0]['checked_headers']=='16' and shards[0]['layers']=='36'
        assert shards[0]['shards']=='8' and shards[0]['direct_conv']=='1'
        restore[room]=dict(pages_per_head=pages,heads=2,qsa_pages=pages,main_layers=12,qsa_layers=12,gdn_layers=36,shards=8,conv=True)
    if not formal:
        print('Smoke verified: FP8 v49, expanded reader, 8 rooms, 12+12 layers and 8 GDN shards')
        return
    assert cfg['prefix_cache_reuse'] and cfg['history_tokens']==130944 and cfg['new_tokens']==128
    assert all(sum(x['event']==event for x in events)==8 for event in ('seed_request','warmup_request'))
    assert all(x['prefill_meta']['cached_tokens']==130944 and x['decode_meta']['cached_tokens']==130944 for x in rows)
    assert summary['prefill_cached_tokens']==8*130944 and summary['measured_new_tokens']==1024
    hashes={str(r['index']):r['input_sha256'] for r in rows}
    assert hashes==json.loads(Path(__file__).with_name('profile.json').read_bytes())['input_hashes']
    pg=re.findall(r'Prefill batch[^\n]*cuda graph: (True|False)',src)
    dg=re.findall(r'Decode batch[^\n]*#full token: (\d+)[^\n]*cuda graph: (True|False)',dst)
    dg=[hit for full,hit in dg if int(full)>=131072]
    assert set(pg)=={'False'} and len(dg)==8192 and set(dg)=={'True'},('graph verification',len(pg),len(dg))
    for role,log,cap in [('prefill',src,2883584),('decode',dst,2705792)]:
        caps={int(x)for x in re.findall(r'KV Cache is allocated\. dtype: torch.float8_e5m2, #tokens: (\d+)',log)}
        assert caps=={cap},(role,caps)
        stats=[fields(s) for s in log.splitlines() if 'ReqTimeStats('in s and fields(s).get('bootstrap_room') in rooms]
        assert len(stats)==8 and all(int(s['cached_input_len'])==130944 for s in stats),(role,len(stats))
    for signal in ('KV133_ACQUIRE','KV133_RELEASE'):
        signals=items(signal)
        assert len(signals)==8 and {a['room'] for a in signals}==rooms and all(a['compact']=='0' for a in signals)
        if signal=='KV133_RELEASE':
            assert all(a['low']==a['high']=='1023' and a['errors']=='0' and a['last_min']==a['last_max']=='132095' for a in signals)
        else:assert all(a['layers']=='12' and a['qsa']=='0' for a in signals)
    assert len(items('QWEN_PACKET127_RESTORE'))==len(items('QWEN_PACKET127_SEND',src))==144
    replicas=items('HETERO_REPLICA_ELIDED',src)
    for room in rooms:
        for rank in ('1','2','3','5','6','7'):
            assert sum(int(t['pages']) for t in replicas if t['source']==rank and t['room']==room and t['gdn_preserved']=='1')==2048
    api=items('KVCOMM_RDMA',src)
    assert {int(t['rank']) for t in api}==set(range(8)) and all(int(t['status'])==0 for t in api)
    kinds=collections.Counter(t['kind'] for t in api)
    assert kinds==dict(kvserve_frame=144,gdn_int4=64,other=64,qwen_aux_bundle=8),kinds
    for room in rooms:
        assert {int(t['rank']) for t in api if t['room']==room and t['kind']=='gdn_int4'}==set(range(8))
    total=last=0
    for start,end in sorted((int(t['start_ns']),int(t['end_ns']))for t in api):
        assert end>=start
        total+=max(0,end-max(start,last));last=max(last,end)
    wire=sum(int(t['bytes'])for t in api)
    core=sum(int(t['bytes'])for t in api if t['kind'] in ('kvserve_frame','gdn_int4'))
    # Two unique heads, 12 layers, K+V, 256 FP8 channels. QSA and GDN count once.
    logical=8*(131072*12*2*2*256 + 131072*768 + 115458048)
    assert logical==14613872640
    slow=max(rows,key=lambda r:r['first_ns'])
    summary.update(post_mean_s=statistics.mean((r['last_ns']-r['first_ns'])/1e9 for r in rows),
        last_admitted_ttft_ms=slow['ttft_ms'],last_admitted_post_s=(slow['last_ns']-slow['first_ns'])/1e9)
    assert abs(8192/summary['wall_s']-summary['output_tok_s'])<1e-5
    result=dict(profile='fp8-128k',arm='kvserve',summary=summary,verified_requests=8,input_sha256_by_index=hashes,
        payload=dict(logical_bytes=logical,compressed_bytes=core,logical_ratio=logical/core,wire_bytes=wire,api_calls=dict(kinds)),
        transfer_api=dict(activity_union_s=total/1e9,scope='8 sending ranks, host API union, not physical IB time'),
        coverage=restore,decode_local_prefix_cache=False,reader='expanded',decode_graph_true=len(dg),
        prefill_graph_false=len(pg),decode_steps_verified=1023,accuracy_verified=False,seed_warmup_timed=False)
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_sha256_by_index','coverage')}))
if __name__=='__main__':
    validate(Path(sys.argv[1]),sys.argv[2])
