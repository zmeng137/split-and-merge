"""Summarize a complete campaign; failed methods cannot earn global speedups."""
import argparse
import collections
import csv
import hashlib
import json
import math
import pathlib
import statistics


def summarize(root):
    progress = json.loads((root / 'progress.json').read_text())
    required = {'controls-r%d' % p for p in (1,3,4,8,16,32)}
    required |= {'scaling-r%d' % p for p in (1,2,4,8,16,32)} | {'practical-correctness-r32'}
    assert {x['label'] for x in progress} == required, 'Incomplete campaign'
    records = []
    for case in progress:
        path = root / (case['label']+'.jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == case['matrix_count']*3*(case['repeats']+case['warmups'])
        for row in rows:
            assert row['schema'] == 'sam.qr_benchmark.v1'
            assert math.isfinite(row['seconds']) and row['seconds'] >= 0
            assert row['ranks'] == case['ranks']
            assert 0 <= row['timing_rank'] < row['ranks']
            parts = [row[k] for k in ('to_row_seconds','core_seconds','from_row_seconds','other_seconds')]
            assert all(math.isfinite(x) and x >= -1e-8 for x in parts)
            assert abs(sum(parts)-row['seconds']) < 1e-8
            if row['validation']['passed']:
                assert row['status'] == 'completed' and row['validation']['finite']
                for key in ('orthogonality_frobenius','relative_reconstruction_frobenius','relative_spectrum_max_error'):
                    assert math.isfinite(row['validation'][key]) and row['validation'][key] <= 1e-10
            row = dict(row)
            row['case'] = case['label']
            records.append(row)
    # Every performance rank must use precisely the same matrix bytes.
    signatures = []
    for ranks in (1,2,4,8,16,32):
        signatures.append({(r['matrix'],r['input_sha256']) for r in records if r['case']=='scaling-r%d'%ranks})
    assert all(s == signatures[0] for s in signatures)
    failures = [r for r in records if not r['validation']['passed']]
    practical_failures = [r for r in failures if not r['case'].startswith('controls-')]
    eligible = {method: not any(r['method']==method for r in practical_failures) for method in ('scalapack','mgs2','tsqr')}
    groups = collections.defaultdict(list)
    for row in records:
        if row['case'].startswith('scaling-') and not row['warmup']:
            groups[(row['ranks'],row['matrix'],row['method'])].append(row)
    details = []
    for (ranks,matrix,method),rows in sorted(groups.items()):
        assert len(rows)==5 and {r['repeat'] for r in rows}==set(range(5))
        baseline = groups[(ranks,matrix,'scalapack')]
        valid = all(r['validation']['passed'] for r in rows+baseline)
        median = statistics.median(r['seconds'] for r in rows)
        baseline_median = statistics.median(r['seconds'] for r in baseline)
        details.append(dict(ranks=ranks,matrix=matrix,method=method,rows=rows[0]['rows'],columns=rows[0]['columns'],
                            passed=valid,median_seconds=median,min_seconds=min(r['seconds'] for r in rows),
                            max_seconds=max(r['seconds'] for r in rows),
                            median_core_seconds=statistics.median(r['core_seconds'] for r in rows),
                            median_conversion_seconds=statistics.median(r['to_row_seconds']+r['from_row_seconds'] for r in rows),
                            speedup_vs_scalapack=baseline_median/median if valid else None,
                            sample_ranges_favor_candidate=valid and max(r['seconds'] for r in rows)<min(r['seconds'] for r in baseline)))
    scaling = []
    for ranks in (1,2,4,8,16,32):
        for method in ('scalapack','mgs2','tsqr'):
            rows = [r for r in details if r['ranks']==ranks and r['method']==method]
            passed = all(r['passed'] for r in rows)
            scaling.append(dict(ranks=ranks,method=method,cases=len(rows),practical_eligible=eligible[method],
                                sum_case_medians_seconds=sum(r['median_seconds'] for r in rows),
                                geometric_mean_speedup=math.exp(statistics.mean(math.log(r['speedup_vs_scalapack']) for r in rows)) if passed and eligible[method] else None,
                                cases_at_least_10_percent_faster=sum(r['speedup_vs_scalapack'] is not None and r['speedup_vs_scalapack']>=1.1 for r in rows),
                                cases_with_nonoverlapping_faster_ranges=sum(r['sample_ranges_favor_candidate'] for r in rows)))
    numerical = {}
    for method in ('scalapack','mgs2','tsqr'):
        rows = [r for r in records if r['method']==method and r['validation']['passed']]
        practical = [r for r in rows if not r['case'].startswith('controls-')]
        numerical[method] = dict(passing_results=len(rows),failures=sum(r['method']==method for r in failures),
                                 practical_failures=sum(r['method']==method for r in practical_failures),
                                 maximum_practical_orthogonality=max((r['validation']['orthogonality_frobenius'] for r in practical),default=None),
                                 maximum_practical_relative_residual=max((r['validation']['relative_reconstruction_frobenius'] for r in practical),default=None),
                                 maximum_practical_relative_spectrum_error=max((r['validation']['relative_spectrum_max_error'] for r in practical),default=None))
    return dict(schema='sam.qr_study_summary.v1',progress=progress,scaling=scaling,numerical=numerical,
                failures=failures,details=details,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl')})


def write_report(root, summary):
    lines = ['# Standalone QR experiment: initial HPC2 results', '',
             'All runs use one exclusive node and one numerical thread per rank. This is an initial single-allocation study.',
             'All algorithms return explicit thin Q in the original 2-D layout and replicated R. MGS2/TSQR conversion costs are included.',
             'Each input/method has five measured repetitions after one warmup, with deterministically shuffled method order.', '',
             '## Correctness and numerical stability', '']
    for method, item in summary['numerical'].items():
        fmt=lambda value: 'no passing result' if value is None else '%.3g'%value
        lines.append('- %s: %d passing results; %d failures (%d on practical inputs); maximum practical ||Q^H Q-I||_F %s, relative reconstruction %s, relative spectrum error %s.' %
                     (method,item['passing_results'],item['failures'],item['practical_failures'],fmt(item['maximum_practical_orthogonality']),
                      fmt(item['maximum_practical_relative_residual']),fmt(item['maximum_practical_relative_spectrum_error'])))
    if summary['failures']:
        lines += ['', 'Failures are retained in `analysis.json`; failed methods/cases must not be counted as valid speedups.']
        unique = sorted({(r['matrix'],r['method'],r['status']) for r in summary['failures']})
        lines += ['- %s / %s: %s.' % x for x in unique]
    lines += ['', '## Scaling and comparisons', '',
              'The timing subset is selected by geometry, Z/Y phase and first/last power step before timing.',
              'Speedup below is the geometric mean of per-matrix median ScaLAPACK time divided by candidate time.',
              'The sum of case medians equally weights this subset; it is not a predicted SAM trajectory runtime.', '']
    for row in summary['scaling']:
        speed = 'ineligible' if row['geometric_mean_speedup'] is None else '%.3fx' % row['geometric_mean_speedup']
        lines.append('- %d ranks, %s: sum of case medians %.6f s; geometric-mean speedup %s; %d/%d cases >=10%% faster; %d/%d have nonoverlapping faster sample ranges.' %
                     (row['ranks'],row['method'],row['sum_case_medians_seconds'],speed,row['cases_at_least_10_percent_faster'],row['cases'],
                      row['cases_with_nonoverlapping_faster_ranges'],row['cases']))
    lines += ['', '## Decision boundaries', '',
              'These results establish the behavior of these implementations on this corpus and allocation. Five repeats are descriptive, not a confidence interval.',
              'Rank-deficient MGS breakdown is a limitation even when all practical samples pass. Production integration would need an explicit policy for those inputs.',
              'Replicated R is part of this benchmark contract; SAM discards R here. Benchmark a Q-only contract before projecting integration gains.',
              'A method should be repeated on another allocation and tested on larger chi/longer trajectories before a production decision.',
              'No candidate is integrated into SAM by this experiment.', '',
              'Evidence: `analysis.json`, `per-matrix.csv`, `scaling.csv`, input manifests, build/study identities and per-run JSONL records.', '']
    (root / 'REPORT.md').write_text('\n'.join(lines))
    for name,rows in [('per-matrix.csv',summary['details']),('scaling.csv',summary['scaling'])]:
        with (root / name).open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__ == '__main__':
    cli=argparse.ArgumentParser();cli.add_argument('study',type=pathlib.Path);args=cli.parse_args()
    result=summarize(args.study)
    (args.study/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    write_report(args.study,result)
    print(json.dumps(dict(numerical=result['numerical'],scaling=result['scaling'])))
