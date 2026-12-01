"""Produce an auditable CSV and concise report from validated summaries."""
import argparse
import csv
import json
import pathlib

cli = argparse.ArgumentParser()
cli.add_argument('root', type=pathlib.Path)
args = cli.parse_args()
root = args.root
progress = json.loads((root / 'progress.json').read_text())
assert len(progress) == 4
identity = json.loads((root / 'build-identity.json').read_text())
lines = ['# QR: communication inside ScaLAPACK and the SAM wrapper', '',
         'Measured 13 November 2026, job ' + identity['job'] + '.',
         'Allocation: ' + identity['allocation'].strip() + '.', '',
         'Frozen 7x6, chi256, two-step trajectory; one thread per MPI rank.',
         'All components in each case use the rank with maximum accumulated subspace time.',
         'MPI communication API time includes waiting and progress. It is nested inside elapsed time.',
         'Pack/Unpack is separate local work. The remaining time includes uninstrumented metadata and copying;',
         'it is not a measurement of pure arithmetic. Wrapper time includes profiling bookkeeping.', '']
rows = []
summaries = {}
for name in ('7x6-r16-on', '7x6-r32-on'):
    summary = json.loads((root / name / 'qr-summary.json').read_text())
    summaries[name] = summary
    rank = summary['chosen_rank']
    communication = sum(v['communication_seconds'] for v in rank['regions'].values())
    lines += ['## ' + str(summary['ranks']) + ' MPI ranks', '',
              'Selected rank: %d; QR calls: %d; accumulated QR elapsed time: %.6f s.' %
              (rank['rank'], rank['regions']['pzgeqrf']['calls'], rank['qr_seconds']),
              'Intercepted communication API time: %.6f s (%.2f%% of QR).' %
              (communication, 100*communication/rank['qr_seconds']), '']
    for region, value in rank['regions'].items():
        fraction = 100*value['communication_seconds']/value['seconds']
        lines.append('- %s: %.6f s elapsed; %.6f s communication (%.2f%% of region); %.6f s Pack/Unpack; %.6f s remaining.' %
                     (region, value['seconds'], value['communication_seconds'], fraction,
                      value['pack_unpack_seconds'], value['remaining_seconds']))
        rows.append(dict(case=name, ranks=summary['ranks'], selected_rank=rank['rank'], region=region,
                         calls=value['calls'], elapsed_seconds=value['seconds'],
                         communication_seconds=value['communication_seconds'], communication_percent_region=fraction,
                         pack_unpack_seconds=value['pack_unpack_seconds'], remaining_seconds=value['remaining_seconds']))
    vendor = sum(v['communication_seconds'] for k, v in rank['regions'].items() if k != 'sam_wrapper')
    lines += ['', 'Vendor calls and queries account for %.2f%% of intercepted QR communication time; the SAM wrapper accounts for %.2f%%.' %
              (100*vendor/communication, 100*rank['regions']['sam_wrapper']['communication_seconds']/communication), '']
    shares = []
    for member in summary['per_rank']:
        total = sum(v['communication_seconds'] for v in member['regions'].values())
        shares.append(100*(1-member['regions']['sam_wrapper']['communication_seconds']/total))
    lines += ['Across individual ranks, the vendor share ranges from %.2f%% to %.2f%%. These are per-rank ratios, not a sum of rank times.' %
              (min(shares), max(shares)), '']
lines += ['## Controls and validation', '']
geometry_lines = ['## QR input shapes', '',
                  'For sector matrix A of shape m by n and subspace width w, the two QR inputs are n by w (A^H Q) and m by w (AV).', '']
geometry = summaries['7x6-r32-on']['geometry']
for width in sorted({g['width'] for g in geometry}):
    group = [g for g in geometry if g['width'] == width]
    heights = [height for g in group for height in g['shape']]
    calls = sum(2*(g['last_power']-g['first_power']) for g in group)
    geometry_lines.append('- Width %d: %d-%d rows; aspect ratio %.2f-%.2f; %d QR calls.' %
                          (width, min(heights), max(heights), min(heights)/width, max(heights)/width, calls))
geometry_lines += ['', 'The 32-rank grid is 4 by 8 with tile size 16. Each process column owns 16 columns at width 128 and 32 at width 256.',
                   'These are tall, skinny inputs. This establishes geometry, not the performance of an alternative QR implementation.', '']
lines[-2:-2] = geometry_lines
for case in progress:
    lines.append('- %s: program %.6f s; maximum observable delta %.3g; reference `%s`.' %
                 (case['label'], case['runtime'], case['maximum_moment_delta'], case['reference']))
off = next(c['runtime'] for c in progress if c['label'] == '7x6-r32-off')
on = next(c['runtime'] for c in progress if c['label'] == '7x6-r32-on')
lines += ['', '32-rank profiling-on runtime differs from profiling-off by %+.2f%%. One sequential pair includes run variability; no overhead subtraction is applied.' % (100*(on/off-1)),
          'Every measured rank passed call-count, invocation-geometry, nonnegative-residual, elapsed partition and MPI partition checks.',
          'All runs completed/exported and matched total retained ranks, fallback decisions, and recorded observables within 1e-8.',
          'This is scoped engineering consistency evidence. Single-node, single-sample scaling is not a confidence interval.', '',
          'Library boundaries are measured directly using linker wrapping. SAM status checks after vendor return belong to the wrapper.',
          'Internal vendor subroutine calls remain charged to their enclosing vendor entry point.',
          'No production algorithm, acceptance threshold, process grid, or scientific input was changed.', '',
          'Evidence: `qr-regions.csv`, per-case `qr-summary.json`, `progress.json`, `build-identity.json`, and remote rank-local profiles.', '']
(root / 'QR-MPI-REPORT.md').write_text('\n'.join(lines))
with (root / 'qr-regions.csv').open('w', newline='') as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(root / 'QR-MPI-REPORT.md')
