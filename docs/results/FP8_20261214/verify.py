"""Recompute the published per-request, byte and timing comparisons offline."""
import argparse, hashlib, importlib.util, json, re, tarfile, tempfile
from collections import Counter
from pathlib import Path
from proof import validate, check, near, union_ns, pd_timing, cpu_write_summary, hbm_timings
DIR = Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def digest(data):
    return hashlib.sha256(data).hexdigest()
def one(rows,scene,n,arm):
    hits=[r for r in rows if r['scene']==scene and r['concurrency']==n and r['arm']==arm]
    check(len(hits)==1,(scene,n,arm))
    return hits[0]
def measured(raw):
    return [r for r in raw if r['event']=='request' and not r['warmup']]
def old_lc_replay(rows, log, expected, differences):
    rooms={int(x['room']) for x in measured(rows)}
    check(len(rooms)==80, 'old KVServe requests')
    pattern=re.compile(
        r'KVCOMM_RDMA room=(-?\d+) rank=(\d+) kind=(\S+) bytes=(\d+) paced=\d+ '
        r'queued_ns=\d+ service_begin_ns=\d+ service_end_ns=\d+ '
        r'start_ns=(\d+) end_ns=(\d+) status=(-?\d+)')
    counters=Counter()
    transfers=[]
    seen=set()
    for room,rank,kind,amount,begin,end,rc in pattern.findall(log):
        if int(room) not in rooms:
            continue
        check(int(rc)==0 and int(rank) in (0,1),'old KVServe send')
        seen.add((int(room),int(rank)))
        counters[kind]+=int(amount)
        transfers.append(dict(start_ns=int(begin),end_ns=int(end)))
    check(seen=={(r,k) for r in rooms for k in (0,1)},'old KVServe TP2')
    check(counters==differences['archived_kvserve_by_type'],'old KVServe classes')
    check(sum(counters.values())==expected['transmitted_payload_bytes']==differences['archived_kvserve_bytes'],'old KVServe bytes')
    near(union_ns(transfers)/1e9,expected['read_or_send_api_s'],'old API')
    check(all(counters[k]==differences['current_by_type'][k] for k in ('gdn_int4','qwen_aux_bundle','other')),'auxiliary state sizes')
def raw_groups(hist, log):
    # Frozen 20261129 P/D only. Count sends, never infer a compression ratio from dtype.
    shape = ("RAW_COMPAT_REGISTER main_buffers=24 qsa_layers=12 components=["
             "('StateType.MAMBA', 72, 57729024), ('StateType.QWEN_PLE', 2, 184336), "
             "('StateType.QWEN_QSA_RING', 13, 12384), ('StateType.QWEN_QSA_PAGES', 12, 49152)]")
    check(log.count(shape)>=2,'uncompressed state shape')
    def main(n):return 12*2*256*n
    per_rank={'kvserve_frame':(main(65408),main(128),49152*1024),
              'gdn_int4':(57729024,), 'qwen_aux_bundle':(184336,12384),'other':(1600,)}
    expected=Counter({(rk,n):80 for rk in range(2) for group in per_rank.values() for n in group})
    check(Counter((e['rank'],e['bytes'])for e in hist)==expected,'RAW TP2 send size distribution')
    return {k:sum(v)*160 for k,v in per_rank.items()}

def raw_replay(requests, reference, old, differences, archive):
    def ids(rows):
        return sorted((r['round'], r['index'], r['input_sha256']) for r in rows)
    with tarfile.open(archive,'r:gz') as b:
        def original(name):
            return b.extractfile('pd/c29a-pd-c20-'+name).read()
        def rows(name):
            return [json.loads(l) for l in original(name+'/client.log').splitlines() if l.startswith(b'{')]
        trace=rows('raw')
        rq=measured(trace)
        check(ids(rq)==ids(measured(rows('lc')))==ids(requests),'different P/D input')
        old_lc_replay(rows('lc'),original('lc/mixhq-qsa-frame48-prefill.log').decode(errors='replace'),old,differences)
        windows=[]
        for w in trace:
            if w['event']!='summary' or w['warmup']:continue
            a=min(q['submit_ns'] for q in rq if q['room'] in w['rooms'])
            windows.append((a,a+round(w['jct_s']*1e9)))
        check(len(windows)==4,'reference waves')
        log=original('raw/fp8-qsa-raw-prefill.log').decode(errors='replace')
        hist=[]
        for row in re.findall(r'RAW_API rank=(\d+) bytes=(\d+) start_ns=(\d+) end_ns=(\d+) status=(\d+)',log):
            rank,amount,start,end,status=map(int,row)
            if not any(a<=start<=b for a,b in windows):continue
            check(status==0 and rank in (0,1),'historical native transfer')
            hist.append(dict(start_ns=start,end_ns=end,bytes=amount,rank=rank))
    check(len(hist)==1120 and Counter(e['rank'] for e in hist)=={0:560,1:560},'native sends')
    check(raw_groups(hist,log)==differences['archived_raw_by_type'],'RAW component totals')
    total=sum(x['bytes']for x in hist)
    check(total==reference['transmitted_payload_bytes'],'native bytes')
    near(union_ns(hist)/1e9, reference['read_or_send_api_s'],'native API')
    return total

def store_replay(get, key, reference, old, current, diff, archive, timings=None):
    scene,n=current['scene'],current['concurrency']
    latest=json.loads(get(key+'/client.json'))['summary']
    cpu=scene=='hbm_cpu_offload'
    tag='cpu_cache_read' if cpu else 'native_l3_read'
    new=[json.loads(x) for x in get(key+'/events.jsonl').splitlines()]
    with tarfile.open(archive,'r:gz') as src:
        for arm,base,field in [('lc',old,'archived_kvserve_bytes'),('raw',reference,'archived_raw_bytes')]:
            run=f'c29a-{scene}-c{n}-{arm}'
            def fetch(name):return src.extractfile(scene+'/'+run+'/'+name).read()
            s=json.loads(fetch('run-'+run+'/summary.json'))
            if key=='hbm_cpu_offload/c16' and arm=='lc' and timings is not None:
                q=[json.loads(x) for x in fetch('run-'+run+'/requests.jsonl').splitlines() if x.strip()]
                old16=hbm_timings([x for x in q if x['turn']>0],s,old)
                new16=hbm_timings(json.loads(get(key+'/client.json'))['requests'],latest,current)
                check(timings=={'archived':old16,'current':new16},'CPU client timing')
            check(s['rounds']==4 and s['data_sha256']==latest['data_sha256'] and
                  s['recipe_sha256']==latest['recipe_sha256']==base['input_recipe_sha256'],'archive store inputs')
            reads=[]
            prefix=f'{scene}/{run}/evidence-'
            for rank in range(4):
                suffix=f'-{run}/rank{rank}.jsonl'
                paths=[name for name in src.getnames() if name.startswith(prefix) and name.endswith(suffix)]
                check(len(paths)==1,('archived evidence path',run,rank))
                for line in src.extractfile(paths[0]).read().splitlines():
                    if not line.strip():continue
                    v=json.loads(line)
                    if v['event']==tag and s['wall_start_ns']<=v['start_ns']<s['wall_end_ns']:
                        check(v['rank']==rank and v['end_ns']>=v['start_ns'],'archived read')
                        reads.append(v)
            check(sum(x['payload_bytes']for x in reads)==base['read_payload_bytes']==diff[field],'archived read bytes')
            near(union_ns(reads)/1e9,base['read_or_send_api_s'],'archived read timing')
            if not cpu and arm=='lc':
                def group(rows,kind):
                    return [x for x in rows if x['event']==tag and x['object_kind']==kind]
                prev,cur=group(reads,'kv'),group(new,'kv')
                check(len(prev)==len(cur)*2,'SSD KV call reduction')
                for kind in ('kv','state'):
                    counts=[sum(r['objects']for r in group(rows,kind)) for rows in (reads,new)]
                    check(counts[0]==counts[1]>0,'SSD restored object count')
                check(sum(x['payload_bytes'] for x in group(reads,'state'))==
                      sum(x['payload_bytes'] for x in group(new,'state')),'SSD state size')
    check(diff['current_bytes']==current['read_payload_bytes'],'current store size')
    if cpu:
        check(diff['compression_vs_archived_raw'] is None,'HBM resident bytes vary')
    else:
        near(reference['read_payload_bytes']/current['read_payload_bytes'],diff['compression_vs_archived_raw'],'SSD ratio')

def public_runtime_key(path):
    # The historical reference can use its original accelerator suffix.
    # Normalize only the two QSA Store mounts to their public HCU names.
    parent, _, name = path.rpartition('/')
    if parent == 'store_model' and name.endswith('.py'):
        stem = name[:-3].rsplit('_', 1)[0]
        if stem in ('qsa_decode', 'qsa_indexer'):
            return f'{parent}/{stem}_hcu.py'
    return path


def verify_parent_materialization(cfg, md, mapping, used, reference_root):
    """Rebuild the recorded SSD parent overlay from its exact measured source."""
    target = 'overlay/parent_completed.py'
    detail = cfg['fp8_store_runtime_materialization'][target]
    steps = ['benchmarks/common/retained/apply_lc_ple.py',
             'benchmarks/common/retained/apply_lc_ingress100.py']
    check(detail['source'] == used[target] and detail['steps'] == steps and detail['reason'],
          'SSD parent materialization provenance')
    sources = dict(mapping['store'])
    sources.update(used)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work/'overlay').mkdir()
        for rel in (target, 'overlay/profile_factory.py', 'overlay/qwen38_linker_base.py'):
            source = sources[rel]
            data = (reference_root/source).read_bytes()
            check(digest(data) == md['files'][source], source)
            (work/rel).write_bytes(data)
        release = DIR.parents[2]
        for step in steps:
            spec = importlib.util.spec_from_file_location(Path(step).stem, release/step)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.apply(work)
        check(digest((work/target).read_bytes()) == cfg['fp8_store_runtime_sha256'][target],
              'reproduced SSD parent runtime hash')


def runtime_files(get, key, scene, md, mapping, reference_root):
    rec=json.loads(get(key+'/receipt.json'))
    cfg=rec['configuration']
    check(cfg['scene']==scene and cfg['image']==md['image'],'target')
    used={}
    if scene=='pd':
        used=mapping['pd_tp2_1214']
        check(cfg['physical_cards']==['6,7','0,1'] and cfg['pd_codec_profile']=='fp8-1214','TP2')
        check(rec['dispatch']['restored_pages_by_path']=={'meta49_h1':163840,'selected153_h1':0},'direct decode')
        check(all(rec['dispatch']['checks'].values()) and rec['dispatch']['checks']['cohort'],'binding')
        actual=cfg['pd_fp8_runtime_sha256']
        source=actual
    else:
        policy=cfg['lc_ingress_path']
        check(md['files'][policy]==digest((reference_root/policy).read_bytes())==cfg['lc_ingress_sha256'],'actual ingress worker')
        prof=md['validated_profiles'][scene]
        check(cfg['physical_cards']==['4,5,6,7'] and cfg['store_profile']==prof,'TP4')
        n=key.split('/c')[-1]
        specific=md.get('runtime_by_concurrency',{}).get(scene,{}).get(n,[])
        check((specific==['cpu_reserve16_1214'])==(key=='hbm_cpu_offload/c16'),'16-session binding')
        for section in md['validated_runtime_mappings'][scene]+specific:
            used.update(mapping[section])
        actual=cfg['fp8_store_runtime_sha256']
        source=cfg.get('fp8_store_source_sha256',actual)
    public_used = {public_runtime_key(path): name for path, name in used.items()}
    check(len(used) == len(public_used), ('duplicate public runtime key', key))
    used = public_used
    check(set(used)==set(source)==set(actual),('incomplete runtime map',key))
    for path,name in used.items():
        check(md['files'][name]==digest((reference_root/name).read_bytes())==source[path],name)
        if source[path]!=actual[path]:
            check(scene=='ssd_l3' and path=='overlay/parent_completed.py','unexpected materialization change')
            verify_parent_materialization(cfg, md, mapping, used, reference_root)
    return cfg

def component_proof(get):
    for label in ('pattern','kv_sample'):
        source=json.loads(get('components/'+label+'.json'))
        rows=source['trials']
        check(len(rows)==32 and {x['rank'] for x in rows}=={0,1},'codec component scope')
        if label=='kv_sample':
            check({int(l.split()[1]) for l in source['sources']}=={0,1},'two sample ranks')
        for rank in (0,1):
            def grouped(enabled):
                known={}
                for q in rows:
                    if q['rank']!=rank or q['enabled']!=enabled:continue
                    key=(q['pages'],tuple(q['sha256']))
                    known.setdefault(key,[]).append(q['size'])
                return known
            a,b=grouped(False),grouped(True)
            check(set(a)==set(b) and sum(map(len,a.values()))==8,'codec hashes')
            check({x[0]for x in a}=={4,16,64,252,254,256},'codec page coverage')
            for key,old in a.items():
                check(len(old)==len(b[key]),'replicates')
                for v,w in zip(sorted(old),sorted(b[key])):
                    check(0<w<=v and (w<v if key[0]==256 else True),'wire size')
    for name,markers in {
            'reserved16':['PIN_PREFIX_OK boundaries=11 reserve=3221225472 occupancy=0',
                          'CPU_BLOCKS_OK entries=130 bytes=17179869184','RES1_COMPONENT_OK'],
            'cache-c2':['FP8_GATHER_OK 69'],'idx-i1':['PAGE_ROWS_OK 220'],
            'pin-t4':['CPU_FIRST_WRITE_OK 640','PIN_FIRST_WRITE bounds=ok blocks=4 allocated=1073741824',
                      'CPU_BLOCKS_OK entries=130 bytes=17179869184']}.items():
        trace=get('components/'+name+'.log').decode('utf8').splitlines()
        check(all(x in trace for x in markers),name+' validation')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, required=True,
                        help='Original measured delivery tree with its raw evidence and source hashes')
    args=parser.parse_args()
    ref=args.reference_root.resolve()
    archive=ref/'docs/results/measured_evidence_20261129.tar.gz'
    baseline=read(ref/'docs/results/RESULTS.json')['results']
    md=read(ref/'MANIFEST.json')
    live=read(ref/'kvserve/FILE_MAP.json')
    result=read(DIR/'RESULTS.json')
    for rel,val in result['archive_reference'].items():
        check(digest((ref/rel).read_bytes())==val,'archive changed '+rel)
    check(len(result['results'])==5 and result['accuracy_verified'] is False and result['new_raw_runs']==0,'scope')
    total=0
    evidence=DIR/'evidence'
    get=lambda name:(evidence/name).read_bytes()
    files={p.relative_to(evidence).as_posix() for p in evidence.rglob('*') if p.is_file()}
    check(files==set(result['evidence_sha256']),'evidence set')
    for k,h in result['evidence_sha256'].items():check(digest(get(k))==h,k)
    component_proof(get)
    for scene,ns in [('pd',[20]),('ssd_l3',[8,16]),('hbm_cpu_offload',[8,16])]:
        for n in ns:
            key='pd' if scene=='pd' else scene+'/c'+str(n)
            row=one(result['results'],scene,n,'kvserve')
            old=one(baseline,scene,n,'kvserve')
            raw=one(baseline,scene,n,'raw')
            cfg=runtime_files(get,key,scene,md,live,ref)
            count=validate(get,key,row,old,raw)
            total+=count
            dif=result['changes'][key]
            near(row['output_token_s']/old['output_token_s']-1,dif['output_gain'],'throughput')
            near(1-row['ttft_mean_s']/old['ttft_mean_s'],dif['ttft_reduction'],'ttft')
            a,b=old['read_or_send_api_s'],row['read_or_send_api_s']
            near(a-b,dif['api_saved_s'],'API')
            if a>0 and b>0:near(a/b,dif['api_speedup'],'speedup')
            else:check(dif['api_speedup'] is None,'zero API')
            if scene=='pd':
                x=raw_replay(json.loads(get(key+'/client.json'))['requests'],raw,old,dif,archive)
                check(json.loads(get('pd/receipt.json'))['kind_bytes']==dif['current_by_type'],'current KVServe classes')
                marks=json.loads(get('pd/decode_times.json'))
                traffic=[json.loads(q)for q in get('pd/send.jsonl').splitlines()]
                ticks=pd_timing(marks,json.loads(get('pd/client.json'))['requests'],traffic)
                check(len(ticks)==len(dif['wave_timing'])==4,'all waves')
                check(dif['current_bytes']==row['transmitted_payload_bytes'] and dif['archived_raw_bytes']==x,'P/D bytes')
                for a1,b1 in zip(ticks,dif['wave_timing']):
                    for k,v in a1.items():near(v,b1[k],'P/D clock '+k)
                near(x/row['transmitted_payload_bytes'],dif['compression_vs_archived_raw'],'P/D ratio')
            else:
                store_replay(get,key,raw,old,row,dif,archive,result['hbm16_client'])
            print(key,count,'requests, TTFT %.6f s, output %.6f token/s' %(row['ttft_mean_s'],row['output_token_s']))
    records=[json.loads(l)for l in get('hbm_cpu_offload/c16/events.jsonl').splitlines()]
    starts=[[v for v in records if v['event']=='model_host_forward' and v['mode'].endswith('EXTEND') and v['rank']==i]for i in range(4)]
    check(all([r['batch_size']for r in x]==[12,4]*4 for x in starts),'16-session forward groups')
    check(len(result['hbm16_start_gaps'])==4,'HBM16 timing coverage')
    for ix,z in enumerate(result['hbm16_start_gaps']):
        times=[q[ix*2]for q in starts]
        check(z['wave']==ix+1 and z['last_rank']==max(times,key=lambda q:q['start_ns'])['rank'],'last rank')
        for field in ('start','end'):
            marks=[t[field+'_ns']for t in times]
            near((max(marks)-min(marks))/1e6,z[field+'_gap_ms'],'HBM16 forward timestamps')
    diag=result['hbm16_diagnostics']
    check(set(diag)==set(['diagnostic/pm01', 'diagnostic/pm02', 'diagnostic/storej', 'diagnostic/storek', 'diagnostic/storel', 'hbm_cpu_offload/c16']),'screening records')
    for key,entry in diag.items():
        check(entry['stats']==cpu_write_summary(get,key),'CPU write counters')
        if key.startswith('diagnostic/'):
            before=one(baseline,'hbm_cpu_offload',16,'kvserve')
            ref=one(baseline,'hbm_cpu_offload',16,'raw')
            check(validate(get,key,entry['record'],before,ref)==64,'independent screening')
        else:
            check(entry['record']==one(result['results'],'hbm_cpu_offload',16,'kvserve'),'reported CPU case')
    page_rows=[json.loads(x)for x in get('components/hbm16/timed_page_returns.jsonl').splitlines()]
    nested=json.loads(get('components/hbm16/pm02-nested-events.json'))
    check(len(nested)==16 and [x['minflt']for a in nested if a['rank']==2 and a['wave']==3 for x in a['calls'] if x['name']=='_drain_device_frees' and x['duration_ms']==13.435]==[1231],'rank 2 trace')
    wall16=json.loads(get('hbm_cpu_offload/c16/client.json'))['summary']
    for i,lst in enumerate(starts):
        bound=[r for r in page_rows if r['rank']==i and r['event']=='kv16_page_handler']
        hits=[r for r in page_rows if r['rank']==i and r['event']=='kv16_page_return']
        check(len(bound)==1 and bound[0]['policy']=='bounded_full_page_mask','page binding')
        check(all(wall16['wall_start_ns']<=r['start_ns']<=r['end_ns']<=wall16['wall_end_ns'] for r in hits),'page time scope')
        third=[r for r in hits if lst[3]['end_ns']<=r['start_ns']<lst[4]['start_ns']]
        check(sum(r['handled']for r in third)==4 and sum(r['handled']for r in hits)==20 and not any(r['fallback'] for r in hits),'observed page releases')
        if i==2:
            check(round(sum(r['end_ns']-r['start_ns'] for r in third)/1e6,4)==1.4734 and sum(r['minflt']for r in third)==0,'rank 2 page timing')
        check(all(r['capacity']>0 and r['handled']+r['fallback']>0 for r in hits),'page event')
    old_c16=diag['diagnostic/storel']['record']
    target_c16=diag['hbm_cpu_offload/c16']['record']
    initial_c16=one(baseline,'hbm_cpu_offload',16,'kvserve')
    check(target_c16['ttft_p50_s']<=initial_c16['ttft_p50_s'],'P50 versus original')
    check(target_c16['ttft_mean_s']<=old_c16['ttft_mean_s'],'mean versus previous')
    check(target_c16['output_token_s']>=old_c16['output_token_s'],'throughput versus previous')
    prior16=[json.loads(q)for q in get('diagnostic/storel/events.jsonl').splitlines()]
    spans=[[v['start_ns']for v in prior16 if v['event']=='model_host_forward' and v['mode'].endswith('EXTEND') and v['rank']==i and v['batch_size']==12] for i in range(4)]
    wave3=[u[2] for u in spans]
    check(max(wave3)-min(wave3)==709341657 and wave3.index(max(wave3))==2,'preserved third wave')
    check(total==result['requests']==272,'total requests')
    print('PASS: 272 timed requests. Performance and execution audit only.')
if __name__=='__main__':main()
