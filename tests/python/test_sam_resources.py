import copy
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import sam_resources as policy

class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.catalog=policy.load(policy.CATALOG)
    def test_serial_small(self):
        r=policy.choose(self.catalog,'serial',128)
        self.assertEqual((r['core_ranks'],r['core_threads']),(1,16))
        self.assertEqual(r['reference_total_mpi'],32)
    def test_medium_and_large(self):
        for mode in ('serial','serial_incremental_qr'):
            self.assertEqual(policy.choose(self.catalog,mode,256)['core_ranks'],16)
            self.assertEqual(policy.choose(self.catalog,mode,512)['core_ranks'],32)
    def test_neighbour_and_matrix_bound(self):
        self.assertEqual(policy.choose(self.catalog,'serial',200)['selection_scope'],'conservative-neighbour')
        self.assertEqual(policy.choose(self.catalog,'serial',128,10000)['reference_chi'],512)
    def test_unknown_scale_requires_explicit_fallback(self):
        with self.assertRaises(ValueError):policy.choose(self.catalog,'serial',513)
        self.assertEqual(policy.choose(self.catalog,'serial',513,allow_unmeasured=True)['selection_scope'],'unmeasured-extension')
        with self.assertRaises(ValueError):policy.choose(self.catalog,'serial',0)
    def test_memory_and_user_node_cap_preserved(self):
        dep={'budget':{'node_cpus':608,'max_matrix_dimension':2147483647,'rank_memory_bytes':123456,'headroom_fraction':.2},
            'resident':{'ranks_per_node':8,'maximum_nodes':9},'svd_core_profiles':[{'measured_seconds':3,'measured_m':4096,'measured_n':4096}]}
        original=copy.deepcopy(dep);r=policy.choose(self.catalog,'serial',512)
        result=policy.deployment_for(dep,r)
        self.assertEqual(dep,original)
        self.assertEqual(result['budget'],original['budget'])
        self.assertEqual(result['resident']['maximum_nodes'],9)
        self.assertEqual(result['svd_core_profile_metric'],'fixed-core-v1')
        self.assertEqual(result['svd_core_profiles'][0]['ranks'],32)
        self.assertNotIn('measured_seconds',result['svd_core_profiles'][0])
    def test_density_mismatch_rejected(self):
        with self.assertRaises(ValueError):policy.deployment_for({'budget':{'node_cpus':608},'resident':{'ranks_per_node':4}},policy.choose(self.catalog,'serial',128))
    def test_pending_calibration_is_not_recommended(self):
        catalog=copy.deepcopy(self.catalog)
        for r in catalog['recommendations']:
            if r['reference_chi']==128:r['status']='PENDING'
        with self.assertRaises(ValueError):policy.choose(catalog,'serial',128)
    def test_rectangular_bound_uses_reduced_core(self):
        science={'operations':[{'operation':'svd','m':131072,'n':4096},{'operation':'svd','m':2048,'n':65536},{'operation':'gemm','m':999999,'n':999999}]}
        self.assertEqual(policy.planned_core_dimension(science),4096)

    def test_catalog_and_api_are_serial_only(self):
        self.assertEqual({r['mode']for r in self.catalog['recommendations']},{'serial_incremental_qr'})
        self.assertEqual(len(self.catalog['recommendations']),3)
        with self.assertRaisesRegex(ValueError,'serial_incremental_qr only'):
            policy.choose(self.catalog,'parallel',128)

    def test_default_query_is_serial(self):
        with patch('builtins.print')as output:
            self.assertEqual(policy.main(['--chi','128']),0)
        self.assertEqual(json.loads(output.call_args.args[0])['mode'],'serial_incremental_qr')

    def test_parallel_cli_rejected_before_output_or_native_command(self):
        with tempfile.TemporaryDirectory()as directory,patch.object(policy,'command')as command,patch('sys.stderr'):
            out=Path(directory)/'rejected'
            with self.assertRaises(SystemExit):
                policy.main(['--mode','parallel','--chi','128','--output',str(out)])
            command.assert_not_called();self.assertFalse(out.exists())

    def test_parallel_job_cannot_be_converted_by_serial_override(self):
        with tempfile.TemporaryDirectory()as directory,patch.object(policy,'command')as command,patch('sys.stderr'):
            root=Path(directory);job=root/'input.json';dep=root/'site.json';out=root/'rejected'
            policy.save(job,{'execution':{'regroup_mode':'parallel'}});policy.save(dep,{})
            for override in ([],['--mode','serial']):
                with self.assertRaises(SystemExit):
                    policy.main(['--job',str(job),'--deployment',str(dep),'--output',str(out)]+override)
            command.assert_not_called();self.assertFalse(out.exists())

if __name__=='__main__':unittest.main()
