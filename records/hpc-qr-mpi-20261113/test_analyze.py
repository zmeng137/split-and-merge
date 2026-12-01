"""Ensure malformed partitions cannot produce a performance claim."""
import copy
import json
import pathlib
import tempfile
import unittest
from analyze import REGIONS, analyze


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.case = pathlib.Path(self.temp.name)
        (self.case / 'result').mkdir()
        (self.case / 'profile').mkdir()
        (self.case / 'result/acceptance.json').write_text(json.dumps(dict(
            runtime_completed=True, final_state_exported=True, world_ranks=1, maximum_member_runtime_seconds=20)))
        regions = {name: dict(seconds=1., calls=1) for name in REGIONS}
        regions['pzgeqrf']['mpi'] = {'Recv': dict(seconds=.5, calls=3, declared_payload_bytes=48)}
        phase = dict(seconds=6., calls=1, qr_regions=regions, mpi=copy.deepcopy(regions['pzgeqrf']['mpi']))
        self.row = dict(schema='sam.subspace_profile.v2', invocation=0, world_rank=0,
                        shape=[100, 100], grid=[1, 1], width=8, first_power=0, last_power=1,
                        seconds=13., outside_phase_seconds=1., phases={'qr_z': phase, 'qr_y': copy.deepcopy(phase)})

    def run_case(self):
        (self.case / 'profile/rank-000000.jsonl').write_text(json.dumps(self.row) + '\n')
        return analyze(self.case)

    def test_valid(self):
        result = self.run_case()['chosen_rank']
        self.assertEqual(result['qr_seconds'], 12.)
        self.assertEqual(result['regions']['pzgeqrf']['communication_seconds'], 1.)

    def test_missing_interception(self):
        self.row['phases']['qr_z']['qr_regions']['pzgeqrf']['calls'] = 0
        with self.assertRaises(AssertionError):
            self.run_case()

    def test_mpi_double_count(self):
        self.row['phases']['qr_z']['qr_regions']['sam_wrapper']['mpi'] = copy.deepcopy(self.row['phases']['qr_z']['mpi'])
        with self.assertRaises(AssertionError):
            self.run_case()

    def test_mpi_exceeds_parent(self):
        self.row['phases']['qr_z']['qr_regions']['pzgeqrf']['mpi']['Recv']['seconds'] = 2.
        with self.assertRaises(AssertionError):
            self.run_case()

    def test_negative_wrapper(self):
        self.row['phases']['qr_z']['qr_regions']['sam_wrapper']['seconds'] = -1.
        with self.assertRaises(AssertionError):
            self.run_case()


if __name__ == '__main__':
    unittest.main()
