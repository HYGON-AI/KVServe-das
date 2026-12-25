#!/usr/bin/env python3
"""CPU-only regressions for workload parity, RAW dispatch and failure reporting."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib,hashlib,importlib.util,io,json,os,sys,tempfile,unittest,subprocess

ROOT=Path(__file__).resolve().parents[1]
COMMON=ROOT/'benchmarks/common'
sys.path.insert(0,str(COMMON))
sys.path.insert(0,str(COMMON/'retained'))

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

case=module('delivery_case',COMMON/'case.py')
run=module('delivery_run',ROOT/'benchmarks/compare.py')
verify=module('delivery_verify',ROOT/'benchmarks/verify_package.py')
from native_artifacts import check_native
with patch.dict(os.environ,{'KVSERVE_COMPARE_OUTPUT':'/tmp/audit','KVSERVE_COMPARE_CASE_TAG':'audit'}):
    raw=module('raw_store_case',COMMON/'retained/raw_store_case.py')

class DeliveryChecks(unittest.TestCase):
    def test_native_scan_checks_embedded_urls_and_preserves_public_links(self):
        header = b'\x7fELF\x02\x01' + bytes(10) + b'\x03\x00\x3e\x00' + bytes(44)
        check_native('sample.so', header + b'https://example.org/toolchain\0')
        data = header + b'https://example.org/toolchain\0' + header + b'https://127.0.0.1/project.git\0'
        with self.assertRaisesRegex(ValueError, '1 restricted URL'):
            check_native('sample.so', data)

    def test_existing_pd_work_refuses_graph_or_topology_changes(self):
        with tempfile.TemporaryDirectory() as d:
            w=Path(d)
            c=dict(scene='pd',arm='raw',test_group='raw',length=65536,output=4,
                   concurrency=20,rounds=4,tag='case',workdir=str(w),graph='decode',
                   graph_requested=dict(prefill=False,decode=True),job_id='100001',
                   node='node-a.example',decode_node='node-b.example',cards='6,7',decode_cards='0,1',
                   prefill_numa='6,5',decode_numa='0,3',prefill_ip='192.0.2.11',decode_ip='192.0.2.12')
            topology={k:c[k] for k in ('node','decode_node','cards','decode_cards','prefill_numa','decode_numa','prefill_ip','decode_ip')}
            plan={k:c[k] for k in ('scene','arm','length','output','concurrency','rounds','tag','graph_requested','job_id','test_group')}
            topology.update(port=18960,pd_tp=2,pd_ib='shca_0',pd_warmups=3,pd_frame_pages=128)
            plan.update(source_delivery=str(case.ROOT),source_manifest_sha256=case.rt.digest(case.ROOT/'MANIFEST.json'),launch_topology=topology)
            (w/'PLAN.json').write_text(json.dumps(plan))
            fake=SimpleNamespace(parse=lambda:SimpleNamespace(port=18960,pd_tp=2,pd_ib='shca_0',pd_warmups=3,pd_lc_frame_pages=128))
            with patch.object(sys,'argv',['test']):
                self.assertEqual(case.prepare_pd(c,fake)[1],w)
            for change in (dict(graph_requested=dict(prefill=True,decode=True)),dict(cards='4,5'),dict(job_id='1')):
                with patch.object(sys,'argv',['test']):
                    with self.assertRaises(AssertionError):case.prepare_pd(dict(c,**change),fake)

    def test_raw_rounds_match_requested_client_workload(self):
        for rounds in (1,2,3,4):
            for tier in ('ssd','cpu'):
                cmd=raw.client_command(Path('/tmp/test'),tier,8,'case',rounds=rounds)
                self.assertEqual(cmd[cmd.index('--rounds')+1],str(rounds))
                self.assertEqual('--pilot' in cmd,rounds!=4)
                self.assertNotIn('--force-cpu-restore',cmd)

    def test_default_four_wave_raw_command_is_unchanged(self):
        w=Path('/tmp/test')
        expected=['python3','-u',w/'bench_long.py','--scene','ssd','--arm','raw','--length','65536',
                  '--concurrency',8,'--rounds','4','--tag','case']
        self.assertEqual(raw.client_command(w,'ssd',8,'case'),expected)

    def test_raw_dispatch_forwards_rounds(self):
        for rounds in (1,4):
            c=dict(scene='ssd_l3',concurrency=8,tag='case',output_root='/tmp/test',workdir='/tmp/test/case',rounds=rounds)
            fake=SimpleNamespace(run=unittest.mock.Mock())
            with patch.dict(sys.modules,{'raw_store_case':fake}),patch.object(case.rt,'read',return_value={}),patch.object(case.rt,'write'),patch.dict(os.environ,{},clear=False):
                case.run_store_raw(c)
            fake.run.assert_called_once_with('ssd_l3',8,rounds=rounds)

    def test_raw_store_interface_resolution_in_run_and_plan(self):
        cases = [(None, None, 'eno1'), ('fabric0', None, 'fabric0'),
                 ('fabric0', 'fabric1', 'fabric1')]
        for inherited, explicit, expected in cases:
            with self.subTest(inherited=inherited, explicit=explicit), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                settings = {'SLURM_JOB_ID': '100001', 'KVSERVE_COMPARE_CASE_TAG': 'execute'}
                options = {'store_interface': explicit} if explicit is not None else {}
                with patch.dict(os.environ, settings):
                    os.environ.pop('KVSERVE_STORE_INTERFACE', None)
                    if inherited is not None:
                        os.environ['KVSERVE_STORE_INTERFACE'] = inherited
                    # Capture the real execution path at the launcher boundary without starting a service.
                    with patch.object(raw, 'B', work), patch.object(raw.rt, 'collect'), \
                         patch.object(raw.rt, 'checked', side_effect=RuntimeError('launcher boundary')) as launch:
                        with self.assertRaisesRegex(RuntimeError, 'launcher boundary'):
                            raw.run('hbm_cpu_offload', 8, store_ip='192.0.2.11', **options)
                    command = launch.call_args.args[0]
                    self.assertEqual(command[command.index('--interface') + 1], expected)
                    self.assertNotIn('KVSERVE_STORE_INTERFACE', launch.call_args.kwargs['env'])

                    config = dict(scene='hbm_cpu_offload', arm='raw', concurrency=8, tag='plan',
                                  workdir=str(work/'plan'), length=65536, graph='decode', **options)
                    with patch.object(sys, 'argv', ['case.py', '--config-json', json.dumps(config),
                                                    '--materialize-only']), contextlib.redirect_stdout(io.StringIO()):
                        case.main()
                    docker = json.loads((work/'plan/RAW_DOCKER_COMMAND.json').read_text())
                    self.assertIn('NCCL_SOCKET_IFNAME=' + expected, docker)

    def test_invalid_rounds_rejected_before_launch(self):
        for n in (0,5,True,'4'):
            with self.assertRaises(ValueError):raw.client_command(Path('/tmp/test'),'ssd',8,'case',rounds=n)

    def test_public_and_legacy_names_resolve_to_same_arm(self):
        for arm in ('kvserve','lc'):
            c=case.runtime_config(dict(arm=arm))
            self.assertEqual((c['test_group'],c['arm']),('kvserve','kvserve'))
            self.assertNotIn('runtime_arm',c)

    def test_conflicting_raw_label_is_rejected(self):
        for c in (dict(arm='raw',test_group='kvserve'),dict(arm='kvserve',test_group='raw'),dict(arm='kvserve',runtime_arm='raw')):
            with self.assertRaises(ValueError):case.runtime_config(c)

    def test_case_failure_stops_matrix_and_records_failure(self):
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)/'new'
            argv=['run.py','ssd_l3','--job-id','100001','--tag','check','--workdir',str(work)]
            with patch.object(sys,'argv',argv):a=run.parse()
            a.execute=True;a.on_node=True
            failure=subprocess.CalledProcessError(7,['case.py'])
            with patch.object(run,'parse',return_value=a),patch.object(run.subprocess,'run',side_effect=[None,failure]) as launch:
                with self.assertRaises(subprocess.CalledProcessError):run.main()
            state=json.loads((work/'RUN_EXIT.json').read_text())
            self.assertFalse(state['success']);self.assertTrue(state['active_case'].endswith('-raw'))
            self.assertEqual(state['completed_cases'],[]);self.assertEqual(launch.call_count,2)
            self.assertFalse((work/'COMPARISON.csv').exists())

    def test_unlisted_source_and_orphan_bytecode_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();files={}
            for folder in ('kvserve/adapters/raw_store','sglang/raw_compat'):
                p=root/folder/'MANIFEST.json';p.parent.mkdir(parents=True);p.write_text('{"files":{}}')
                files[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
            (root/'MANIFEST.json').write_text(json.dumps(dict(files=files,image='sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5')))
            (root/'.git').mkdir()
            (root/'.git/HEAD').write_text('ref: refs/heads/test')
            with patch.object(verify,'ROOT',root),patch.object(verify,'verify_native'),patch.object(sys,'argv',['verify_package.py']):
                verify.main()
            for name in ('unexpected.py','sitecustomize.pyc'):
                p=root/name;p.write_bytes(b'not listed')
                with patch.object(verify,'ROOT',root),patch.object(verify,'verify_native'),patch.object(sys,'argv',['verify_package.py']):
                    with self.assertRaisesRegex(AssertionError,'Unlisted'):verify.main()
                p.unlink()

    def test_release_entry_selects_the_requested_mode(self):
        sys.path.insert(0, str(ROOT/'benchmarks'))
        try:
            entry = module('delivery_entry', ROOT/'benchmarks/run.py')
        finally:
            sys.path.pop(0)
        single = SimpleNamespace(arm='kvserve')
        for argv, expected in ((['run.py','pd'], 'single'),
                               (['run.py','pd','--compare'], 'compare')):
            with patch.object(sys,'argv',argv), patch.object(entry.engine,'parse',return_value=single), \
                 patch.object(entry.engine,'main') as standalone, patch.object(entry.compare,'main') as paired:
                entry.main()
                self.assertEqual(standalone.called, expected=='single')
                self.assertEqual(paired.called, expected=='compare')
                if expected == 'compare':
                    paired.assert_called_once_with(['pd'])
            for option in (['--tp', '8'], ['--tp=8'], ['--pd-tp', '8']):
                with patch.object(sys,'argv',['run.py','pd',*option]), patch.object(entry.compare,'main') as paired:
                    entry.main()
                    paired.assert_called_once_with(['pd',*option])

    def test_tp8_defaults_and_topology(self):
        args = ['pd','--tp','8','--workdir','/tmp/delivery-tp8']
        a = run.parse(args)
        self.assertEqual((a.pd_tp,a.length,a.concurrency,a.rounds,a.graph,a.pd_warmups),(8,32768,[40],4,'none',6))
        self.assertEqual(a.cards,a.decode_cards)
        self.assertEqual(a.prefill_numa,a.decode_numa)
        self.assertEqual(json.loads(a.pd_ib),{str(i): f'shca_{i//2}' for i in range(8)})
        self.assertEqual(run.parse(args + ['--node', 'other.example']).pd_ib, a.pd_ib)
        for invalid in (['--node','same.example','--decode-node','same.example'],
                        ['--pd-ib','shca_0,shca_1'], ['--pd-ib','{"0":"shca_0"}']):
            with self.assertRaises(SystemExit):
                run.parse(args + invalid)
        tp2 = run.parse(['pd','--workdir','/tmp/delivery-tp2'])
        self.assertEqual((tp2.pd_tp,tp2.length,tp2.concurrency,tp2.graph,tp2.pd_warmups),(2,65536,[20],'decode',3))

    def test_store_tp8_presets_and_forwarded_workload(self):
        for scene, length, levels in (('ssd_l3',65536,[8,16]),('hbm_cpu_offload',131072,[16])):
            args = [scene,'--tp','8','--workdir','/tmp/delivery-store-tp8']
            a = run.parse(args)
            self.assertEqual((a.store_tp,a.cards,a.length,a.concurrency,a.graph),
                             (8,'0,1,2,3,4,5,6,7',length,levels,'decode'))
            legacy = run.parse([scene,'--workdir','/tmp/delivery-store-tp4'])
            self.assertEqual((legacy.store_tp,legacy.cards,legacy.length,legacy.concurrency),
                             (4,'4,5,6,7',65536,[8,16]))
        c=dict(scene='hbm_cpu_offload',arm='raw',concurrency=16,tag='case',graph='decode',
               length=131072,store_tp=8,output_root='/tmp/test',workdir='/tmp/test/case',rounds=4)
        fake=SimpleNamespace(run=unittest.mock.Mock())
        with patch.dict(sys.modules,{'raw_store_case':fake}),patch.object(case.rt,'read',return_value={}),patch.object(case.rt,'write'),patch.dict(os.environ,{},clear=False):
            case.run_store_raw(c)
        fake.run.assert_called_once_with('hbm_cpu_offload',16,rounds=4,tp=8,length=131072,graph='decode')

    def test_store_help_and_default_work_directory(self):
        for scene in ('ssd_l3', 'hbm_cpu_offload'):
            help_output = io.StringIO()
            with contextlib.redirect_stdout(help_output), self.assertRaises(SystemExit):
                run.parse([scene, '--help'])
            help_text = help_output.getvalue()
            self.assertIn(f'benchmarks/{scene}/run.sh --tp 8', help_text)
            self.assertIn('--group', help_text)
            self.assertNotIn('--pd-warmups', help_text)
            a = run.parse([scene, '--tp', '8'])
            self.assertTrue(a.workdir.startswith(f'/dev/shm/kvserve-{scene}-'))
            self.assertNotEqual(a.workdir,run.parse([scene, '--tp','8']).workdir)

    def test_store_srun_receives_the_resolved_output_and_tag(self):
        argv = ['hbm_cpu_offload', '--tp', '8', '--job-id', '100001', '--execute',
                '--node', 'store.example', '--store-ip', '198.51.100.20', '--store-interface', 'net0']
        with patch.object(run.os,'execvp',side_effect=SystemExit) as launch, self.assertRaises(SystemExit):
            run.main(argv)
        _, command = launch.call_args.args
        self.assertIn('--on-node',command)
        self.assertTrue(command[command.index('--workdir')+1].startswith('/dev/shm/kvserve-hbm_cpu_offload-'))
        self.assertTrue(command[command.index('--tag')+1].startswith('cmp-'))
        self.assertEqual(command[command.index('-w')+1], 'store.example')
        self.assertEqual(command[command.index('--store-ip')+1], '198.51.100.20')
        self.assertEqual(command[command.index('--store-interface')+1], 'net0')

    def test_pd_discovers_nodes_and_addresses_from_the_selected_job(self):
        def interface_address(ip):
            return json.dumps([{'addr_info': [{'scope': 'global', 'local': ip}]}])

        outputs = ['pool[3-4]\n', 'allocate-three.example\nallocate-four.example\n',
                   interface_address('192.0.2.30'), interface_address('192.0.2.40')]
        argv = ['pd', '--tp', '8', '--job-id', '100001', '--workdir', '/tmp/delivery-topology',
                '--pd-interface', 'fabric0', '--execute']
        with patch.dict(os.environ, {}, clear=True), patch.object(run.rt.subprocess, 'check_output', side_effect=outputs) as call:
            parsed = run.parse(argv)
        self.assertEqual((parsed.node, parsed.decode_node), ('allocate-three.example', 'allocate-four.example'))
        self.assertEqual((parsed.prefill_ip, parsed.decode_ip), ('192.0.2.30', '192.0.2.40'))
        self.assertEqual(call.call_args_list[0].args[0], ['squeue','--noheader','--jobs','100001','--format','%N'])
        self.assertEqual(call.call_args_list[1].args[0], ['scontrol','show','hostnames','pool[3-4]'])
        for node, entry in zip((parsed.node, parsed.decode_node), call.call_args_list[2:]):
            command = entry.args[0]
            self.assertEqual(command[command.index('-w')+1], node)
            self.assertEqual(command[-7:], ['ip','-j','-4','addr','show','dev','fabric0'])

    def test_compare_rejects_stale_numa_after_card_change(self):
        args = ['pd', '--workdir', '/tmp/delivery-audit', '--cards', '0,1']
        with self.assertRaises(SystemExit):
            run.parse(args)
        a = run.parse(args + ['--prefill-numa', '0,3'])
        self.assertEqual((a.cards, a.prefill_numa), ('0,1', '0,3'))

if __name__=='__main__':unittest.main()
