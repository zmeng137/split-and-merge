"""Portable regressions for matched saved-state planning and moment products."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime'))

from live_workflow import assemble_moments
from moment_products import matched_saved_moments, saved_moments, validate_moment_scope
from preparation_windows import compile_preparation, load_preparation_timeline, matched_source_step
from timeline_plan import plan_timeline


def write_program(path):
    # Minimal compiled-program fixture consumed by the window planner. Vary all
    # angles with the step so that accidentally using the final gates is visible.
    grid = {'rows': 3, 'columns': 3}
    after = {'columns': [[1], [2], [3]], 'center': 0}
    ops = [{'kind': 'measurement', 'step': 0, 'after': after}]
    edges = [[c * 3 + r, c * 3 + (r + 1) % 3] for c in range(3) for r in range(3)]
    for step in range(20):
        ops.extend([{'kind': 'rx', 'step': step, 'angle': (step + 1) / 32},
                    {'kind': 'zz', 'step': step, 'edges': edges, 'angle': -(step + 1) / 16},
                    {'kind': 'rx', 'step': step, 'angle': (step + 1) / 64},
                    {'kind': 'measurement', 'step': step + 1, 'after': after}])
    program = {'spec': {'grid': grid, 'evolution': {'steps': 20},
                        'initial_state': {'kind': 'uniform_ry'}}, 'operations': ops}
    data = json.dumps(program).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def product_records(timeline):
    # Deterministic spin outcomes constant within each column, with total spin
    # 3 on step 17 and 9 on step 18. Scale each unnormalized query by norm2=2.
    records = []
    for target in timeline['targets']:
        for q in timeline['query_plan']['queries']:
            sign = 1
            for site in q['sites']:
                if target['target_step'] == 17 and site // 3 == 1:
                    sign *= -1
            records.append({'query_id': q['id'], 'target_step': target['target_step'],
                            'physical_sha256': target['physical_sha256'], 'status': 'PASS',
                            'value': [2 * sign, 0], 'seconds': 0})
    return records


class MatchedSteps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.program = Path(tmp.name) / 'program.json'
        self.pin = write_program(self.program)

    def timeline(self, **kwargs):
        return plan_timeline(self.program, self.pin, 2, use_translation=True, **kwargs)

    def test_interior_window_uses_original_gates_and_measurement(self):
        plan, order = load_preparation_timeline(
            self.program, self.pin, 2, source_step=16, metadata_limit_bytes=32 << 20,
            use_translation=True, with_source_order=True)
        self.assertEqual(plan, self.timeline(source_step=16))
        self.assertEqual(plan['program_sha256'], self.pin)
        self.assertEqual((plan['source_step'], plan['source_operation'], plan['final_step']), (16, 64, 18))
        self.assertEqual(order, tuple(range(9)))
        self.assertEqual([t['target_step'] for t in plan['targets']], [17, 18])
        for target in plan['targets']:
            self.assertEqual([(v['rx_first_exponent'], v['zz_exponent'], v['rx_last_exponent'])
                              for v in target['layers']],
                             [(i / 64, -i / 16, i / 128) for i in range(17, target['target_step'] + 1)])
        tail = self.timeline()
        self.assertEqual(tail, self.timeline(source_step=18))
        self.assertEqual([t['target_step'] for t in tail['targets']], [19, 20])
        self.assertNotEqual(plan['targets'][0]['physical_sha256'], tail['targets'][0]['physical_sha256'])
        prepared = compile_preparation(plan, order, metadata_limit_bytes=32 << 20)
        self.assertEqual(len(prepared['bindings']), validate_moment_scope(plan)['logical_queries'])
        with self.assertRaises(ValueError):
            load_preparation_timeline(self.program, self.pin, 2, source_step=16,
                                      metadata_limit_bytes=32 << 20, use_translation=True, restored_timeline=tail)

    def test_source_selection_and_bounds(self):
        saved = {'completed_steps': 16}
        self.assertEqual(matched_source_step({'saved_state': saved}), 16)
        self.assertIsNone(matched_source_step({}))
        self.assertIsNone(matched_source_step({'saved_state': saved, 'performance_only': True}))
        for value in ({}, {'completed_steps': True}, {'completed_steps': -1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                matched_source_step({'saved_state': value})
        for source, depth in ((-1, 1), (19, 2), (20, 1), (True, 1), (16, 0), (16, 2.0)):
            with self.subTest(source=source, depth=depth), self.assertRaises(ValueError):
                plan_timeline(self.program, self.pin, depth, source_step=source)
        self.assertEqual(plan_timeline(self.program, self.pin, 0)['final_step'], 20)
        with self.assertRaises(ValueError):
            plan_timeline(self.program, '0' * 64, 2, source_step=16)

    def test_full_register_products_and_performance_scope(self):
        plan = self.timeline(source_step=16)
        coverage = validate_moment_scope(plan)
        self.assertEqual((coverage['covered_singles_per_depth'], coverage['covered_pairs_per_depth'],
                          coverage['diagonal_identity_terms_per_depth']), (9, 36, 9))
        records = product_records(plan)
        source = SimpleNamespace(source_step=16, operator_source_step=16, source_operation=64,
                                 operator_source_operation=64, operator_program_sha256=self.pin, norm2=2)
        result = matched_saved_moments(plan, records, source, 1e-12)
        self.assertEqual([(r['physical_target_step'], r['measurement_scope'], r['matched_time']) for r in result],
                         [(17, 'saved_state_matched', True), (18, 'saved_state_matched', True)])
        for row, expected in zip(result, [1/3, 1]):
            self.assertAlmostEqual(row['mz'], expected)
            self.assertAlmostEqual(row['mz2'], expected**2)
        ordinary = [dict(step=i, norm2=2, mz=1, mz2=1) for i in plan['ordinary_steps']]
        stitched = assemble_moments(plan, ordinary, records, 1e-12)
        self.assertEqual([r['physical_target_step'] for r in stitched], list(range(19)))
        self.assertTrue(all(r['full_register'] and r['matched_time'] for r in stitched))
        self.assertEqual([r['mz2'] for r in stitched[-2:]], [r['mz2'] for r in result])
        benchmark = saved_moments(plan, records, source.norm2, 20, 1e-12)
        self.assertEqual([(r['source_step'], r['operator_target_step'], r['physical_target_step'],
                           r['measurement_scope'], r['matched_time']) for r in benchmark],
                         [(20, 17, None, 'saved_state_performance', False),
                          (20, 18, None, 'saved_state_performance', False)])
        with self.assertRaises(ValueError):
            matched_saved_moments(plan, records[:-1], source, 1e-12)
        for key, value in [('source_step', 20), ('operator_source_operation', 65),
                           ('operator_program_sha256', '1' * 64)]:
            bad = SimpleNamespace(**{**vars(source), key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                matched_saved_moments(plan, records, bad, 1e-12)

    def test_subset_requires_explicit_scope(self):
        subset = self.timeline(sites=[0, 1], source_step=16)
        with self.assertRaises(ValueError):
            validate_moment_scope(subset)
        with self.assertRaises(ValueError):
            assemble_moments(subset, [dict(step=i, norm2=2, mz=1, mz2=1)
                                     for i in subset['ordinary_steps']], product_records(subset), 1e-12)
        coverage = validate_moment_scope(subset, 'selected_sites')
        self.assertFalse(coverage['full_register'])
        self.assertEqual((coverage['covered_singles_per_depth'], coverage['covered_pairs_per_depth']), (2, 1))
        source = SimpleNamespace(source_step=16, operator_source_step=16, source_operation=64,
                                 operator_source_operation=64, operator_program_sha256=self.pin, norm2=2)
        rows = matched_saved_moments(subset, product_records(subset), source, 1e-12)
        self.assertEqual([(r['sites'], r['scope'], r['mz2']) for r in rows],
                         [([0, 1], 'selected-site moments', 1)] * 2)


if __name__ == '__main__':
    unittest.main()
