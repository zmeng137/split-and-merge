"""Validate and partition QR library-call/MPI measurements on every rank."""
import argparse
import collections
import hashlib
import json
import pathlib

REGIONS = ('sam_wrapper', 'pzgeqrf', 'pzungqr', 'pzgemr2d', 'pzgeqrf_query', 'pzungqr_query')
LOCAL_MPI = {'Pack', 'Unpack'}


def analyze(case):
    acceptance = json.loads((case / 'result/acceptance.json').read_text())
    assert acceptance['runtime_completed'] and acceptance['final_state_exported']
    files = sorted((case / 'profile').glob('rank-*.jsonl'))
    assert len(files) == acceptance['world_ranks']
    ranks = []
    geometries = []
    for file in files:
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        assert rows and [r['invocation'] for r in rows] == list(range(len(rows)))
        geometry = [{k: r[k] for k in ('shape', 'grid', 'width', 'first_power', 'last_power')} for r in rows]
        geometries.append(geometry)
        totals = {name: dict(seconds=0., calls=0, mpi={}) for name in REGIONS}
        qr_seconds = 0.
        for row in rows:
            assert row['schema'] == 'sam.subspace_profile.v2'
            assert row['outside_phase_seconds'] >= -1e-8
            for name in ('qr_z', 'qr_y'):
                phase = row['phases'][name]
                steps = row['last_power'] - row['first_power']
                assert phase['calls'] == steps
                regions = phase['qr_regions']
                assert set(regions) == set(REGIONS)
                assert abs(sum(r['seconds'] for r in regions.values()) - phase['seconds']) < 1e-8
                reconstructed = collections.defaultdict(lambda: dict(seconds=0., calls=0, declared_payload_bytes=0))
                for region, value in regions.items():
                    assert value['calls'] == steps, (file, region, value['calls'], steps)
                    assert value['seconds'] >= -1e-8
                    mpi = value.get('mpi', {})
                    assert sum(x['seconds'] for x in mpi.values()) <= value['seconds'] + 1e-8
                    target = totals[region]
                    target['seconds'] += value['seconds']
                    target['calls'] += value['calls']
                    for kind, count in mpi.items():
                        dst = target['mpi'].setdefault(kind, dict(seconds=0., calls=0, declared_payload_bytes=0))
                        for key, number in count.items():
                            dst[key] += number
                            reconstructed[kind][key] += number
                assert set(reconstructed) == set(phase.get('mpi', {}))
                for kind, value in reconstructed.items():
                    for key, number in value.items():
                        assert abs(number - phase['mpi'][kind][key]) < (1e-8 if key == 'seconds' else 1)
                qr_seconds += phase['seconds']
        for value in totals.values():
            value['communication_seconds'] = sum(v['seconds'] for k, v in value['mpi'].items() if k not in LOCAL_MPI)
            value['pack_unpack_seconds'] = sum(v['seconds'] for k, v in value['mpi'].items() if k in LOCAL_MPI)
            value['remaining_seconds'] = value['seconds'] - value['communication_seconds'] - value['pack_unpack_seconds']
        ranks.append(dict(rank=rows[0]['world_rank'], subspace_seconds=sum(r['seconds'] for r in rows),
                          qr_seconds=qr_seconds, regions=totals, invocations=len(rows),
                          profile_sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    assert all(g == geometries[0] for g in geometries)
    chosen = max(ranks, key=lambda r: r['subspace_seconds'])
    return dict(schema='sam.qr_mpi_breakdown.v1', case=str(case), ranks=len(ranks),
                runtime_seconds=acceptance['maximum_member_runtime_seconds'], chosen_rank=chosen,
                per_rank=ranks, geometry=geometries[0],
                notes=['One rank supplies every component; selected by maximum accumulated subspace time.',
                       'MPI communication API time includes waiting/progress; Pack/Unpack is separate local work.',
                       'Remaining time is not pure arithmetic: metadata APIs and library copies are not separated.',
                       'SAM wrapper is QR elapsed time minus direct library calls; includes timer overhead.',
                       'All MPI counters partition exactly by call region; no stage maxima are added.'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('case', type=pathlib.Path)
    cli.add_argument('--output', type=pathlib.Path, required=True)
    args = cli.parse_args()
    result = analyze(args.case)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps({k: result[k] for k in ('case', 'ranks', 'chosen_rank')}))
