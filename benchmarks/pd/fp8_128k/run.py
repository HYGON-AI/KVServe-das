# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Reproduce the qualified FP8/v49 D workload directly from this delivery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import build_opener,ProxyHandler
import argparse, base64, gzip, hashlib, ipaddress, json, os, re, shutil
import signal, socket, subprocess as sp, sys, time, uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONFIG = json.loads((HERE/'profile.json').read_bytes())
IMAGE = CONFIG['image']
ROLES = ('prefill', 'decode')
def dump(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def run(args, timeout=90):
    return sp.run([str(a) for a in args], stdout=sp.PIPE, stderr=sp.PIPE, timeout=timeout)
def check(args, timeout=90):
    r=run(args,timeout)
    if r.returncode:
        raise RuntimeError(str(args[:2])+' rc='+str(r.returncode)+' '+(r.stderr+r.stdout)[-2000:].decode(errors='replace'))
    return r.stdout
def require(x,msg):
    if not x:raise RuntimeError(msg)
def resolve(s,c,role):
    fields=dict(local='/dev/shm/kv-'+c['nonce']+'-'+role, p_ip=c['prefill_ip'], d_ip=c['decode_ip'],
                p_port=str(c['port']), d_port=str(c['port']+1), boot_port=str(c['port']+2),
                owner=c['nonce'], name='kvserve-'+c['tag']+'-'+role, model=c['model'])
    for k,v in fields.items():s=s.replace('@'+k+'@',v)
    return s
def command(c,role):
    return [resolve(s,c,role) for s in CONFIG[role]]
def verify_device():
    txt=check(['/opt/hyhal/bin/hy-smi','--showpids'],20).decode()
    require('No KFD PIDs currently running!' in txt,'TP8 requires eight free cards: '+txt[-570:])
    require(check(['docker','image','inspect',IMAGE,'--format','{{.Id}}']).decode().strip()==IMAGE,'image mismatch')
def materialize(c,role):
    manifest=json.loads((ROOT/'MANIFEST.json').read_bytes())
    require('native_build' not in manifest, 'Build the runtime first: python3 benchmarks/prepare_native.py /new/runtime; run from /new/runtime')
    folder=Path(resolve('@local@',c,role))
    folder.mkdir(mode=0o700,exist_ok=False)
    (folder/'owner').write_text(c['nonce'])
    require(sha(ROOT/'MANIFEST.json')==c['source_manifest_sha256'],'source changed')
    mapping=json.loads((ROOT/'kvserve/FILE_MAP.json').read_bytes())['pd_fp8_128k']
    require(set(mapping)==set(CONFIG['runtime']),'runtime map mismatch')
    for key, rel in mapping.items():
        src=ROOT/rel
        dst=folder/'runtime'/key
        require(ROOT in src.resolve().parents and (folder/'runtime') in dst.resolve().parents,'unsafe file mapping')
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dst)
        require(sha(dst)==CONFIG['runtime'][key]==manifest['files'][rel],rel)
    (folder/'client').mkdir()
    for src in (HERE/'prefix_cached_client.py',HERE/'full_prefill_client.py',ROOT/'benchmarks/data/long-input-ids.json.gz'):
        dst=folder/'client'/src.name
        shutil.copyfile(src,dst)
        require(sha(dst)==manifest['files'][src.relative_to(ROOT).as_posix()],src.name)
    return len(mapping)
def get_meta(c,role,missing_ok=False):
    name=resolve('@name@',c,role)
    res=run(['docker','inspect',name])
    if res.returncode and missing_ok and b'No such' in res.stderr:return None
    require(res.returncode==0,'docker inspect failed: '+res.stderr.decode()[-280:])
    m=json.loads(res.stdout)[0]
    require(m['Config']['Labels'].get('kvserve.delivery')==c['nonce'] and m['Image']==IMAGE,'foreign container or wrong image')
    return m
def worker(c,role,action):
    name=resolve('@name@',c,role)
    if action=='check':
        verify_device()
        require(not check(['docker','ps','-aq','--filter','name=^/'+name+'$']).strip(),'tag in use')
        return dict(host=socket.gethostname(),image=IMAGE,free=8)
    if action=='start':
        total=materialize(c,role)
        args=command(c,role)
        require(args[:3]==['docker','run','-d'] and args[args.index('--name')+1]==name,'unexpected runtime')
        verify_device()
        cid=check(args,120).decode().strip()
        get_meta(c,role)
        return dict(started=cid[-12:],files=total)
    if action=='stop':
        m=get_meta(c,role,True)
        if m:
            if m['State']['Running']:check(['docker','stop','-t','30',m['Id']],70)
            check(['docker','rm',m['Id']])
        folder=Path(resolve('@local@',c,role))
        if folder.exists():
            require(folder.resolve()==folder and folder.parent==Path('/dev/shm') and
                    (folder/'owner').read_text()==c['nonce'],'wrong owner')
            shutil.rmtree(folder)
        return dict(stopped=True)
    m=get_meta(c,role)
    if action=='ready':
        target='http://'+resolve('@p_ip@:@p_port@' if role=='prefill' else '@d_ip@:@d_port@',c,role)
        since=time.monotonic()
        probe=build_opener(ProxyHandler({}))
        while time.monotonic()-since < 1350:
            if not get_meta(c,role)['State']['Running']:break
            try:
                with probe.open(target+'/model_info',timeout=3) as f:
                    if f.status==200 and json.load(f):return dict(ready=True,seconds=round(time.monotonic()-since,1))
            except (OSError,ValueError):pass
            time.sleep(4)
        t=run(['docker','logs','--tail','30',name])
        raise RuntimeError('not ready '+(t.stdout+t.stderr)[-1200:].decode(errors='replace'))
    if action in ('smoke','formal'):
        require(role=='prefill','wrong client source')
        argv=[resolve(s,c,role) for s in CONFIG[action]]
        r=run(['docker','exec',m['Id'],*argv],1500)
        return dict(rc=r.returncode,log=base64.b64encode(gzip.compress(r.stdout+r.stderr)).decode())
    if action=='collect':
        r=run(['docker','logs',m['Id']],120)
        require(r.returncode==0,'docker logs failed')
        return {k:base64.b64encode(gzip.compress(v)).decode() for k,v in {
            'server.log':r.stdout+r.stderr, 'inspect.json':json.dumps(m).encode()}.items()}
    raise ValueError(action)

def call(c,role,action):
    host=c['node' if role=='prefill' else 'decode_node']
    s=['srun','--jobid='+c['job_id'],'--overlap','--exact','--cpu-bind=none','--input=none','-N1','-n1','-c1','-w',host,
       'python3','-B',str(HERE/'run.py'),'worker',role,action,json.dumps(c,separators=(',',':'))]
    b=check(s,1620 if action in ('ready','smoke','formal') else 245)
    return json.loads(b)
def both(c,action):
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs={r:pool.submit(call,c,r,action) for r in ROLES}
        results={r:f.result() for r,f in fs.items()}
    if action!='collect':print(action,results,flush=True)
    return results
def evidence(c,folder):
    out=both(c,'collect')
    for r,d in out.items():
        for name,enc in d.items():
            (folder/(r+'-'+name+'.gz')).write_bytes(base64.b64decode(enc))
def validate(folder,stage):
    sp.run([sys.executable,'-B',str(HERE/'verify.py'),str(folder),stage],check=True)
def execute(c,outdir):
    sp.run([sys.executable,'-B',str(ROOT/'benchmarks/verify_package.py')],check=True)
    both(c,'check')
    folder=outdir/'startup'
    folder.mkdir()
    try:
        both(c,'start')
        both(c,'ready')
        for stage in ('smoke','formal'):
            print('BEGIN',stage,time.strftime('%F %T'),flush=True)
            folder=outdir/stage
            folder.mkdir()
            result=call(c,'prefill',stage)
            (folder/'prefill-client.jsonl.gz').write_bytes(base64.b64decode(result['log']))
            (folder/'prefill-client.status.gz').write_bytes(gzip.compress(str(result['rc']).encode()))
            evidence(c,folder)
            require(result['rc']==0,'client failed; see '+str(folder))
            validate(folder,stage)
            print('END',stage,time.strftime('%F %T'),flush=True)
    except BaseException:
        if not (folder/'decode-server.log.gz').exists():
            try:evidence(c,folder)
            except Exception as ex:print('partial capture',ex,flush=True)
        raise
    finally:
        both(c,'stop')
    stats=json.loads((folder/'summary.json').read_bytes())
    dump(outdir/'QUALIFICATION.json',dict(passed=True,scope='one measured D wave, verified FP8 v49 and expanded read',accuracy_verified=False))
    dump(outdir/'RESULTS.json',dict(scene='pd',test_group='kvserve',results=[stats],comparisons=[],accuracy_verified=False))
def main():
    ap=argparse.ArgumentParser(description='FP8 TP8/DP8 cached-prefix KVServe qualification')
    ap.add_argument('--workdir',required=True,type=Path)
    ap.add_argument('--job-id',default=os.environ.get('SLURM_JOB_ID',''))
    ap.add_argument('--node',default='f14r2n18')
    ap.add_argument('--decode-node',default='f14r2n19')
    ap.add_argument('--prefill-ip',default='12.6.14.38')
    ap.add_argument('--decode-ip',default='12.6.14.39')
    ap.add_argument('--port',default=43140,type=int)
    ap.add_argument('--model', default=os.environ.get('KVSERVE_MODEL_DIR',
                    '/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp'))
    ap.add_argument('--tag',default='pd128-'+time.strftime('%m%d-%H%M%S'))
    ap.add_argument('--length',default=131072,type=int,choices=[131072])
    ap.add_argument('--concurrency',default=8,type=int,choices=[8])
    ap.add_argument('--rounds',default=1,type=int,choices=[1])
    ap.add_argument('--output',default=1024,type=int,choices=[1024])
    ap.add_argument('--graph',default='decode',choices=['decode'])
    ap.add_argument('--group',default='kvserve',choices=['kvserve'])
    ap.add_argument('--tp',type=int,choices=[8],default=8)
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args()
    if a.execute and 'native_build' in json.loads((ROOT/'MANIFEST.json').read_bytes()):
        ap.error('Run python3 benchmarks/prepare_native.py /new/runtime first, then launch from /new/runtime')
    if a.execute and (os.name=='nt' or not a.job_id.isdigit() or sys.flags.optimize):
        ap.error('Use Linux with --job-id and Python checks enabled')
    if a.node==a.decode_node or any(not re.fullmatch(r'[A-Za-z0-9][\w.-]{0,48}',s) for s in (a.node,a.decode_node,a.tag)):
        ap.error('Need distinct hosts and a safe run tag')
    if not Path(a.model).is_absolute() or ':' in a.model:
        ap.error('Use an absolute model directory without colons')
    if not 1024<=a.port<=65533:ap.error('Use port between 1024 and 65533')
    if ipaddress.IPv4Address(a.prefill_ip)==ipaddress.IPv4Address(a.decode_ip):ap.error('Use distinct host IPs')
    w=a.workdir.resolve()
    if not a.workdir.is_absolute() or w==ROOT or ROOT in w.parents:ap.error('New absolute --workdir outside delivery required')
    w.mkdir(parents=True,exist_ok=False)
    cfg={k:v for k,v in vars(a).items() if k!='workdir'}
    cfg.update(scene='pd',test_group='kvserve',profile='fp8-128k',format='selected153-dense-pd-v49',
               nonce=uuid.uuid4().hex,history=130944,new_input=128,output_tokens=1024,image=IMAGE,reader='expanded',
               source_manifest_sha256=sha(ROOT/'MANIFEST.json'),graph_requested={'prefill':False,'decode':True})
    dump(w/'PLAN.json',dict(config=cfg,commands={r:command(cfg,r) for r in ROLES},accuracy_verified=False))
    print('PLAN',w/'PLAN.json',flush=True)
    if a.execute:
        signal.signal(signal.SIGTERM,lambda *args:sys.exit(143))
        try:
            execute(cfg,w)
        except BaseException as ex:
            dump(w/'RUN_EXIT.json',dict(success=False,error=str(ex)[-1000:]))
            raise
        dump(w/'RUN_EXIT.json',dict(success=True,accuracy_verified=False))
        print('PASS',w/'RESULTS.json',flush=True)
if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        print(json.dumps(worker(json.loads(sys.argv[4]),sys.argv[2],sys.argv[3])))
    else:main()
