import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import sam_resources as policy
import sam_large_resources as large

class LargePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog=policy.load(policy.CATALOG);cls.history=policy.load(large.HISTORY)
    def dep(self):
        return dict(budget=dict(node_cpus=608,node_memory_bytes=400<<30,rank_memory_bytes=48<<30,
            runtime_guard_bytes=64<<20,communication_guard_bytes=128<<20,workspace_guard_bytes=8<<30,auxiliary_threads=1,
            headroom_fraction=.05,max_matrix_dimension=2147483647),resident=dict(maximum_nodes=32,ranks_per_node=8),
            svd_profiles=[dict(nodes=1,ranks=8,threads=16,process_rows=2,process_cols=4,upper_shape_size=1000000,measured_seconds=3)],
            gemm_profiles=[dict(nodes=1,ranks=8,threads=16,process_rows=2,process_cols=4,upper_shape_size=1000000)],
            svd_core_profiles=[dict(nodes=1,ranks=32,threads=16)])
    def test_bounded_candidates_include_history_and_multiple_densities(self):
        cs=large.candidates(self.catalog,self.history,'serial_incremental_qr',2048,65536,self.dep())
        self.assertLessEqual(len(cs),12);self.assertTrue({128,256}<={c['core_ranks']for c in cs})
        self.assertEqual({c['ranks_per_node']for c in cs},{8,16,32})
        self.assertTrue(all(c['core_nodes']<=32 for c in cs))
        custom=self.dep();custom['resident']['ranks_per_node']=4
        self.assertLessEqual(len(large.candidates(self.catalog,self.history,'serial_incremental_qr',2048,65536,custom)),12)
    def test_node_cap_and_power_of_two_grids(self):
        d=self.dep();d['resident']['maximum_nodes']=8
        for c in large.candidates(self.catalog,self.history,'serial_incremental_qr',4096,131072,d):
            self.assertLessEqual(c['core_nodes'],8)
            self.assertEqual(c['core_grid'][0]*c['core_grid'][1],c['core_ranks'])
            self.assertEqual(c['core_ranks']&(c['core_ranks']-1),0)
    def test_density_adaptation_preserves_every_memory_limit(self):
        d=self.dep();before=copy.deepcopy(d)
        c=next(c for c in large.candidates(self.catalog,self.history,'serial_incremental_qr',2048,65536,d)if c['ranks_per_node']==32)
        result=large.deployment_for(d,c)
        self.assertEqual(d,before);self.assertEqual(result['budget'],before['budget'])
        self.assertEqual(result['resident']['maximum_nodes'],32)
        self.assertEqual(result['resident']['ranks_per_node'],32)
        self.assertEqual(result['svd_profiles'][0]['ranks'],32)
        self.assertNotIn('measured_seconds',result['svd_profiles'][0])
    def test_model_reproduces_its_two_svd_samples(self):
        for mode in ('serial_incremental_qr',):
            m=large.model_for(self.catalog,mode)
            for p in m['calibration']:
                science={'operations':[dict(operation='svd',m=16384,n=16384,transition=0,block=0)]}
                self.assertAlmostEqual(large.score(science,dict(core_ranks=p['ranks']),m,mode),p['svd_seconds'],places=9)
            self.assertIn('not whole-layer',m['scope'])
    def test_serial_chain_score_adds_independent_blocks(self):
        m=large.model_for(self.catalog,'serial_incremental_qr');c=dict(core_ranks=128)
        ops=[dict(operation='svd',m=32768,n=32768,transition=0,block=b)for b in(0,1)]
        single=large.score(dict(operations=ops[:1]),c,m,'serial_incremental_qr')
        self.assertAlmostEqual(large.score(dict(operations=ops),c,m,'serial_incremental_qr'),single*2)
    def test_parallel_large_api_rejected(self):
        with self.assertRaisesRegex(ValueError,'serial_incremental_qr only'):
            large.candidates(self.catalog,self.history,'parallel',2048,65536,self.dep())
        with self.assertRaisesRegex(ValueError,'serial_incremental_qr only'):
            large.model_for(self.catalog,'parallel')
        with self.assertRaisesRegex(ValueError,'serial_incremental_qr only'):
            large.score(dict(operations=[]),{}, {},'parallel')
    def test_small_task_model_uses_its_tier_not_the_largest_core(self):
        m=large.model_for(self.catalog,'serial_incremental_qr');ops=dict(operations=[dict(operation='svd',m=4096,n=4096)])
        profiles=[dict(upper_shape_size=4096,ranks=1),dict(upper_shape_size=65536,ranks=256)]
        self.assertAlmostEqual(large.score(ops,dict(core_ranks=256),m,'serial_incremental_qr',profiles),m['local_reference_svd_seconds'])
    def test_selection_does_not_buy_resources_for_sub_ten_percent_gain(self):
        a=dict(nodes=8,world_ranks=128,candidate=dict(core_threads=16,core_ranks=128),svd_stage_score=100)
        b=dict(nodes=16,world_ranks=256,candidate=dict(core_threads=16,core_ranks=256),svd_stage_score=95)
        self.assertIs(large.select([a,b]),a)
        b['svd_stage_score']=80;self.assertIs(large.select([a,b]),b)
    def test_native_memory_and_core_change_fail_closed(self):
        c=dict(core_ranks=128,core_threads=16,ranks_per_node=8)
        r=dict(required_nodes=16,ranks_per_node=8,threads_per_rank=16,rank_peak_bytes=[1],node_peak_bytes=[8],
            rank_memory_ceiling=10,node_memory_ceiling=80,stages=[dict(tasks=[dict(core_svd=dict(ranks=list(range(128)),threads=16))])])
        large.check_resources(r,self.dep(),c)
        for key,value in [('rank_peak_bytes',[11]),('node_peak_bytes',[81]),('required_nodes',33),('ranks_per_node',16)]:
            bad=copy.deepcopy(r);bad[key]=value
            with self.assertRaises(ValueError):large.check_resources(bad,self.dep(),c)
    def test_all_rejections_leave_report_and_never_select_plan(self):
        science=dict(operations=[dict(operation='svd',m=65536,n=65536)])
        def reject(argv,log,env):
            log.write_text('native memory admission rejected')
            raise subprocess.CalledProcessError(1,argv)
        with tempfile.TemporaryDirectory()as directory:
            out=Path(directory)
            with self.assertRaisesRegex(ValueError,'NO_FEASIBLE_CONFIGURATION'):
                large.search(self.catalog,self.history,'serial_incremental_qr',2048,65536,self.dep(),science,'sam.out',out,{},reject,policy.save,policy.load)
            report=policy.load(out/'large-search.json')
            self.assertEqual(report['status'],'NO_FEASIBLE_CONFIGURATION');self.assertEqual(report['science_runs'],0)
            self.assertFalse((out/'plan.json').exists())
    def test_runtime_margin_is_checked_before_a_candidate_is_feasible(self):
        d=self.dep();r=dict(ranks_per_node=16,rank_memory_ceiling=48<<30,rank_peak_bytes=[25<<30])
        with self.assertRaisesRegex(ValueError,'shared runtime rank allowance'):
            large.runtime_admission_bound(r,d,{'execution':{'scheduler_allocation_limit_bytes':440<<30}})
        r['rank_peak_bytes']=[20<<30]
        a=large.runtime_admission_bound(r,d,{})
        self.assertEqual(a['node_memory_target_bytes'],400<<30)
        self.assertGreaterEqual(a['rank_allowance_bytes'],max(r['rank_peak_bytes'])+(2<<30))
    def test_provider_environment_error_stops_search(self):
        def reject(argv,log,env):
            log.write_text('shared library missing');raise subprocess.CalledProcessError(127,argv)
        with tempfile.TemporaryDirectory()as directory:
            out=Path(directory)
            with self.assertRaises(subprocess.CalledProcessError):
                large.search(self.catalog,self.history,'serial_incremental_qr',2048,65536,self.dep(),dict(operations=[]),'sam.out',out,{},reject,policy.save,policy.load)
            report=policy.load(out/'large-search.json');self.assertEqual(len(report['attempts']),1)
    def test_large_cli_without_job_only_emits_candidates(self):
        with tempfile.TemporaryDirectory()as directory,patch('builtins.print'):
            out=Path(directory)/'query'
            policy.main(['--mode','serial_incremental_qr','--chi','2048','--output',str(out)])
            data=policy.load(out/'configuration.json')
            self.assertEqual(data['status'],'CANDIDATES_REQUIRE_INPUT')
            self.assertIsNone(data['recommendation']['target_layer_seconds'])
            self.assertIsNone(data['recommendation']['core_ranks'])
            self.assertFalse((out/'environment.sh').exists())

if __name__=='__main__':unittest.main()
