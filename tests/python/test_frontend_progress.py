"""Frontend contract regression; no scheduler, solver or numerical rerun."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sam_job.problem import normalize_job
from sam_submit.progress import snapshot, capabilities
from sam_submit.__main__ import main


def event(sequence=1, status='running', phase='svd', rank=0):
    return dict(schema='sam.frontend_event.v1', rank=rank, sequence=str(sequence),
                monotonic_ns=str((1 << 58) + sequence), scope='rank_local', global_completion=False,
                operation=dict(instance='12', kind='incremental_split', layer=5, ordinal=0,
                               block=0, input_shape=[8192,8192]),
                phase=dict(kind=phase, status=status, percent=None))


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'attempt';self.root.mkdir()
        (self.root/'live').mkdir()
        self.save('params.json',dict(schema='sam.job.v2',execution=dict(regroup_mode='serial_incremental_qr')))
    def tearDown(self):self.tmp.cleanup()
    def save(self,name,data):
        (self.root/name).write_text(json.dumps(data)+'\n',encoding='utf-8')
    def events(self,values,rank=0):
        (self.root/f'live/rank-{rank:05d}.progress.jsonl').write_text(''.join(json.dumps(v)+'\n'for v in values),encoding='utf-8')
    def test_mode_default_and_explicit(self):
        for mode in ('parallel','serial_incremental_qr'):
            user=dict(schema='sam.job.v2',execution=dict(regroup_mode=mode,retention=dict(kind='bond-dimension',maximum_bond_dimension=256)))
            original=copy.deepcopy(user);self.assertEqual(normalize_job(user,self.root)['execution']['regroup_mode'],mode);self.assertEqual(user,original)
        self.assertEqual(normalize_job(dict(schema='sam.job.v2',execution=dict(retention={})),self.root)['execution']['regroup_mode'],'parallel')
    def test_mode_rejections(self):
        for mode in ['serial','bad',None,True,{}]:
            with self.assertRaises(ValueError):normalize_job(dict(schema='sam.job.v2',execution=dict(regroup_mode=mode,retention={})),self.root)
        with self.assertRaises(ValueError):normalize_job(dict(schema='sam.job.v2',execution=dict(regroup_mode='serial_incremental_qr',retention=dict(kind='tolerance'))),self.root)
    def test_experiment_fixed_rank(self):
        user=dict(schema='sam.job.v2',experiment=dict(numerics=dict(chi_max=256,trunc_tol=0)),execution=dict(regroup_mode='serial_incremental_qr'))
        self.assertEqual(normalize_job(user,self.root)['execution']['retention'],dict(kind='bond-dimension',maximum_bond_dimension=256))
        user['experiment']['numerics']['trunc_tol']=1e-6
        with self.assertRaises(ValueError):normalize_job(user,self.root)
    def test_capabilities(self):
        self.assertEqual([x['value']for x in capabilities()['modes']],['parallel','serial_incremental_qr'])
        out=io.StringIO()
        with contextlib.redirect_stdout(out):self.assertEqual(main(['--capabilities']),0)
        self.assertEqual(json.loads(out.getvalue())['default_mode'],'parallel')
    def test_cluster_cli_json_and_wrong_cluster(self):
        launcher=Path(self.tmp.name)/'backend.py';launcher.write_text('# backend placeholder\n',encoding='utf-8')
        entry=dict(backend='x86',command=[str(launcher)])
        from sam_submit.__main__ import configuration
        registry=Path(self.tmp.name)/'clusters.json';registry.write_text(json.dumps(dict(schema='sam.clusters.v1',default_cluster='local',clusters=dict(local=entry))),encoding='utf-8')
        _,_,binding=configuration(registry,'local');self.save('cluster.json',binding)
        self.events([event()]);out=io.StringIO()
        with patch.dict(os.environ,SAM_CLUSTERS=str(registry)),contextlib.redirect_stdout(out):
            self.assertEqual(main(['--progress',str(self.root)]),0)
        self.assertEqual(json.loads(out.getvalue())['current']['phase']['kind'],'svd')
        self.save('cluster.json',dict(binding,cluster='other'))
        with patch.dict(os.environ,SAM_CLUSTERS=str(registry)),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--progress',str(self.root)]),1)
    def test_short_qr_svd_boundaries_are_not_sampled_away(self):
        self.events([event(1,phase='qr'),event(2,'completed','qr'),event(3),event(4,'completed')])
        result=snapshot(self.root)
        self.assertEqual(len(result['events']),4);self.assertEqual(result['regroup_mode'],'serial_incremental_qr')
        self.assertEqual(result['events'][2]['phase']['kind'],'svd');self.assertIsNone(result['current'])
        self.assertIsNone(result['phase_percent']);self.assertFalse(result['incomplete_history'])
    def test_cursor_deduplicates_and_keeps_all_pending_events(self):
        self.events([event(i)for i in range(1,100)]+[event(99)])
        a=snapshot(self.root);self.assertEqual(len(a['events']),64)
        b=snapshot(self.root,a['cursor']);self.assertEqual(len(b['events']),35)
        self.assertEqual(snapshot(self.root,b['cursor'])['events'],[])
    def test_different_attempt_and_job_rejected(self):
        self.events([event()]);cursor=snapshot(self.root)['cursor'];cursor['identity']['attempt_id']='other'
        with self.assertRaises(ValueError):snapshot(self.root,cursor)
        self.save('run-started.json',dict(job_id='1'));cursor=snapshot(self.root)['cursor'];self.save('run-started.json',dict(job_id='2'))
        with self.assertRaises(ValueError):snapshot(self.root,cursor)
    def test_pending_to_started_cursor_and_partial_line(self):
        self.events([event()]);cursor=snapshot(self.root)['cursor'];self.save('run-started.json',dict(job_id='123'))
        with (self.root/'live/rank-00000.progress.jsonl').open('a',encoding='utf-8')as f:f.write('{"schema":')
        self.assertEqual(snapshot(self.root,cursor)['identity']['job_id'],'123')
    def test_no_cross_host_clock_ordering_or_rank_completion(self):
        a=event(rank=0);a['monotonic_ns']='999999999999999999';self.events([a])
        b=event(status='completed',rank=1);b['monotonic_ns']='1';self.events([b],1)
        value=snapshot(self.root);self.assertEqual(value['current']['rank'],0)
        self.assertEqual(value['state'],'observed');self.assertEqual(value['liveness'],'not_inferred_from_logs')
    def test_terminal_clears_stale_current(self):
        self.events([event()]);self.save('status.json',dict(status='COMPLETE'))
        value=snapshot(self.root);self.assertIsNone(value['current']);self.assertEqual(value['state'],'terminal_receipt')
    def test_invalid_and_wrong_rank_records_ignored(self):
        self.events([event(rank=1),dict(event(),sequence='-1'),dict(event(),sequence=True)])
        self.assertEqual(snapshot(self.root)['events'],[])
    def test_nonfinite_exponent_and_duplicate_keys_ignored(self):
        path=self.root/'live/rank-00000.progress.jsonl'
        path.write_text(json.dumps(event()).replace('"percent": null','"percent": 1e999')+'\n'+
                        json.dumps(event()).replace('"rank": 0','"rank": 0, "rank": 0')+'\n',encoding='utf-8')
        self.assertEqual(snapshot(self.root)['events'],[])
    def test_legacy_sample_and_scalar(self):
        live=dict(schema='sam.live_probe.v1',rank=0,monotonic_ns=1<<58,
            native_operation=dict(kind='split',active=True),factor_stages=dict(pzgesvd=dict(active=1)))
        self.save('live/rank-00000.live.jsonl',live)
        self.save('calculation.log',dict(schema='sam.layer_scalars.v1',completed_layer_count=4))
        value=snapshot(self.root);self.assertEqual(value['current']['phase']['kind'],'svd')
        self.assertTrue(value['ranks'][0]['sampled']);self.assertIsInstance(value['current']['monotonic_ns'],str)
        self.assertEqual(value['completed_layer']['completed_layer_count'],4)
    def test_symlink_escape_rejected(self):
        target=Path(self.tmp.name)/'outside';target.write_text('{}\n',encoding='utf-8')
        try:(self.root/'live/rank-00000.progress.jsonl').symlink_to(target)
        except OSError:self.skipTest('OS does not permit creating symlinks')
        with self.assertRaises(ValueError):snapshot(self.root)
    def test_truncated_history_reported(self):
        self.events([event(i)for i in range(1,10)])
        with patch('sam_submit.progress.TAIL_BYTES',1000):
            self.assertTrue(snapshot(self.root)['incomplete_history'])
    def test_sequence_reset_rejected(self):
        self.events([event(10)]);cursor=snapshot(self.root)['cursor'];self.events([event(1)])
        with self.assertRaises(ValueError):snapshot(self.root,cursor)
    def test_nested_qr_parent_remains_active(self):
        value=event(2,status='completed',phase='qr')
        value['active_factor_stages']=dict(qr_lq=dict(active=1,begin_ns='10'))
        self.events([value]);result=snapshot(self.root)
        self.assertEqual(result['current']['phase']['status'],'running')
        self.assertEqual(result['current']['phase']['detail'],'qr_lq')
        value['active_factor_stages']={};self.events([value]);self.assertIsNone(snapshot(self.root)['current'])
    def test_rank_pagination_preserves_other_cursors(self):
        self.events([event()]);self.events([event(rank=1)],1)
        with patch('sam_submit.progress.MAX_RANKS',1):
            first=snapshot(self.root);self.assertEqual(first['rank_page']['next_offset'],1)
            second=snapshot(self.root,first['cursor'],1);self.assertEqual(second['current']['rank'],1)
            self.assertEqual(set(second['cursor']['ranks']),{'0','1'})
    def test_json_schema_examples_and_response(self):
        try:from jsonschema import Draft202012Validator
        except ImportError:self.skipTest('JSON Schema validator is installed by Linux CI')
        repo=next(p for p in Path(__file__).resolve().parents if (p/'SOURCE-MANIFEST.json').is_file())
        request=json.loads((repo/'docs/contracts/sam.frontend_execution.v1.schema.json').read_text(encoding='utf-8'))
        for name in ['circuit.json','circuit-serial.json']:
            Draft202012Validator(request).validate(json.loads((repo/'examples/circuit'/name).read_text(encoding='utf-8')))
        self.events([event()])
        response=json.loads((repo/'docs/contracts/sam.frontend_progress.v1.schema.json').read_text(encoding='utf-8'))
        Draft202012Validator(response).validate(snapshot(self.root))


if __name__=='__main__':unittest.main()
