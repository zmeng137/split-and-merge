import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('resource_launch', ROOT/'common/tools/zn_resource_launch.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)

class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.program = json.dumps({'schema':'sam.swap_program.v1', 'spec':{
            'grid':{'rows':7,'columns':8}, 'numerics':{'chi_max':1024,'trunc_tol':1e-10},
            'partitions':[]}, 'initial_layout':{'columns':[[i] for i in range(8)]}}).encode()
        self.config = {'schema':'sam.zn_swap_run.v1','program_sha256':hashlib.sha256(self.program).hexdigest(),
            'grid':[8,8], 'rank_order':list(range(64)), 'tile':32, 'threads':32,
            'total_budget_bytes':1<<30, 'provider_safety_bytes':1<<20,
            'input_metadata_budget_bytes':64<<20,
            'checkpoint':{'every_steps':1,'async_io':True}, 'measurement_max_workers':8}
        self.env = {'SAM_ZN_PARTIAL_SVD':'1','SAM_ZN_SVD_STATE_DISTANCE_TOL':'0.001',
            'SAM_ZN_SVD_RETRY_PREFIX':'1','SAM_ZN_SVD_BOUNDED_RETRY':'1',
            'SAM_ZN_SVD_REFUSE_COMPLETE_RETRY':'1','UCX_TLS':'self,ud,sm'}
        self.plan = {'schema':'sam.zn-resource-plan.v1','nodes':4,'ranks_per_node':64,'threads':8,
            'tile':32,'parent_grid':[16,16], 'group_sizes':[64]*4,'group_grids':[[8,8]]*4,
            'chi':1024,'physical_tolerance':1e-10,'state_distance_tolerance':.001,
            'lattice':{'height':7,'columns':8,'chi':1024,'order':7},
            'hardware':{'cores_per_node':512,'memory_per_node_bytes':192<<30,'reserve_per_node_bytes':32<<30,
                'max_nodes':4,'profile':'lingsheng-202611','automatic_core':True},
            'effort':{'early_exit':False,'compact_width':False,'thin_direct':True,'retry_prefix':True}}

    def apply(self): return launch.prepare(self.plan,self.config,self.env,self.program)

    def test_apply_preserves_science_and_memory(self):
        original=copy.deepcopy(self.config); env=copy.deepcopy(self.env)
        result=self.apply(); config=result['config']; out=result['environment']
        self.assertEqual(self.config,original);self.assertEqual(self.env,env)
        self.assertEqual(config['rank_order'],list(range(256)))
        self.assertEqual(config['threads'],8);self.assertEqual(config['grid'],[16,16])
        for key,value in original.items():
            if key not in ('grid','rank_order','tile','threads'): self.assertEqual(config[key],value)
        for key,value in env.items():self.assertEqual(out[key],value)
        self.assertEqual(out['SAM_ZN_RESOURCE_THREADS'],out['OMP_NUM_THREADS'])
        self.assertEqual(out['SAM_ZN_SECTOR_NODE_RANKS'],'64')
        self.assertEqual(out['SAM_ZN_PROJECTED_CORE'],'auto')

    def test_reject_mismatched_chi_or_distance(self):
        self.plan['chi']=2048
        with self.assertRaises(ValueError):self.apply()
        self.plan['chi']=1024;self.env['SAM_ZN_SVD_STATE_DISTANCE_TOL']='0.005'
        with self.assertRaises(ValueError):self.apply()

    def test_reject_grid_or_memory_or_effort(self):
        self.plan['parent_grid']=[8,16]
        with self.assertRaises(ValueError):self.apply()
        self.plan['parent_grid']=[16,16];self.config['total_budget_bytes']=10<<30
        with self.assertRaises(ValueError):self.apply()
        self.config['total_budget_bytes']=1<<30;self.env['SAM_ZN_SVD_EARLY_EXIT']='1'
        with self.assertRaises(ValueError):self.apply()

    def test_reject_unmodelled_core_and_rank_order(self):
        self.env['SAM_ZN_PROJECTED_CORE_RANKS']='16'
        with self.assertRaises(ValueError):self.apply()
        del self.env['SAM_ZN_PROJECTED_CORE_RANKS'];self.config['rank_order'].reverse()
        with self.assertRaises(ValueError):self.apply()

    def test_reject_program_hash_or_non_single_column(self):
        self.config['program_sha256']='0'*64
        with self.assertRaises(ValueError):self.apply()

        doc=json.loads(self.program);doc['initial_layout']['columns']=[[0,1]]
        self.program=json.dumps(doc).encode();self.config['program_sha256']=hashlib.sha256(self.program).hexdigest()
        with self.assertRaises(ValueError):self.apply()

    def test_reject_completion_placement(self):
        self.env['SAM_ZN_SECTOR_BALANCE']='completion'
        with self.assertRaises(ValueError):self.apply()

if __name__=='__main__':unittest.main()
