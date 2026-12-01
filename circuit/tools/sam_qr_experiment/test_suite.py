import json
import pathlib
import tempfile
import unittest
from analyze import summarize
from make_controls import generate


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=pathlib.Path(self.temp.name)
        cases=[('controls-r%d'%p,p,1,0) for p in (1,3,4,8,16,32)]
        cases += [('practical-correctness-r32',32,1,0)]
        cases += [('scaling-r%d'%p,p,5,1) for p in (1,2,4,8,16,32)]
        progress=[]
        for label,ranks,repeats,warmups in cases:
            rows=[]
            for method,seconds in [('scalapack',1.),('mgs2',.5),('tsqr',.25)]:
                for rep in range(-warmups,repeats):
                    rows.append(dict(schema='sam.qr_benchmark.v1',matrix='panel',input_sha256='same-bytes',
                        rows=100,columns=8,ranks=ranks,method=method,repeat=rep,warmup=rep<0,status='completed',
                        seconds=seconds,timing_rank=0,to_row_seconds=0.,core_seconds=seconds,from_row_seconds=0.,other_seconds=0.,
                        validation=dict(passed=True,finite=True,orthogonality_frobenius=1e-14,
                                        relative_reconstruction_frobenius=1e-15,relative_spectrum_max_error=1e-15)))
            (self.root/(label+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rows))
            progress.append(dict(label=label,ranks=ranks,repeats=repeats,warmups=warmups,matrix_count=1))
        (self.root/'progress.json').write_text(json.dumps(progress))

    def alter(self,label,change):
        path=self.root/(label+'.jsonl');rows=[json.loads(x) for x in path.read_text().splitlines()]
        change(rows);path.write_text(''.join(json.dumps(x)+'\n' for x in rows))

    def test_expected_speedup(self):
        result=summarize(self.root)
        self.assertAlmostEqual(next(x['geometric_mean_speedup'] for x in result['scaling'] if x['method']=='mgs2'),2.)

    def test_practical_failure_disqualifies_global_speedup(self):
        def change(rows):
            row=next(x for x in rows if x['method']=='mgs2')
            row['validation']=dict(passed=False,reason='breakdown');row['status']='breakdown'
        self.alter('practical-correctness-r32',change)
        result=summarize(self.root)
        self.assertTrue(all(x['geometric_mean_speedup'] is None for x in result['scaling'] if x['method']=='mgs2'))

    def test_reject_false_numerical_pass(self):
        self.alter('scaling-r32',lambda rows: rows[0]['validation'].update(orthogonality_frobenius=1e-2))
        with self.assertRaises(AssertionError):summarize(self.root)

    def test_all_practical_failures_remain_reportable(self):
        def change(rows):
            for row in rows:
                if row['method']=='mgs2':
                    row['validation']=dict(passed=False,reason='breakdown');row['status']='breakdown'
        for path in self.root.glob('*.jsonl'):
            if not path.name.startswith('controls-'):self.alter(path.stem,change)
        result=summarize(self.root)
        self.assertIsNone(result['numerical']['mgs2']['maximum_practical_orthogonality'])

    def test_reject_changed_matrix(self):
        self.alter('scaling-r32',lambda rows: rows[0].update(input_sha256='different-bytes'))
        with self.assertRaises(AssertionError):summarize(self.root)

    def test_reject_missing_repetition(self):
        self.alter('scaling-r16',lambda rows: rows.pop())
        with self.assertRaises(AssertionError):summarize(self.root)

    def test_reject_mixed_rank_partition(self):
        self.alter('scaling-r8',lambda rows: rows[0].update(core_seconds=2.))
        with self.assertRaises(AssertionError):summarize(self.root)


class ControlTests(unittest.TestCase):
    def test_reproducible_files_and_zero_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);a=generate(root/'a');b=generate(root/'b')
            self.assertEqual(a,b)
            zero=next(x for x in a if x['kind']=='zero')
            self.assertEqual((root/'a'/zero['file']).read_bytes(),bytes(16*zero['rows']*zero['columns']))
            self.assertTrue(any(x['rows']<32 for x in a))


if __name__=='__main__':unittest.main()
