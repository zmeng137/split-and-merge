#!/usr/bin/env python3
"""Check actual placement before MPI initialization, then exec the payload."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.sam_donau_validation.communication_evidence import capture_node, selected_environment
from tools.sam_donau_validation.receipt import publish


def decimal(environment, key):
    value = environment.get(key, '')
    if re.fullmatch(r'0|[1-9][0-9]*', value) is None:
        raise ValueError('missing or invalid ' + key)
    return int(value)


def validate(placement, environment, host, cpu_ids):
    """Use actual OS hostname/affinity, not MPI's advertised node mapping."""
    if placement.get('schema') != 'sam.lingsheng-validation-placement.v1':
        raise ValueError('invalid placement schema')
    if str(placement.get('ccs_job_id')) != environment.get('CCS_JOB_ID'):
        raise ValueError('current Donau job differs from placement')
    rank = decimal(environment, 'OMPI_COMM_WORLD_RANK')
    size = decimal(environment, 'OMPI_COMM_WORLD_SIZE')
    local_rank = decimal(environment, 'OMPI_COMM_WORLD_LOCAL_RANK')
    rows = placement['assignments']
    if len(rows) != size or sorted(row['world_rank'] for row in rows) != list(range(size)) or rank >= size:
        raise ValueError('MPI world differs from placement')
    expected = next(row for row in rows if row['world_rank'] == rank)
    if expected['host'].split('.')[0] != host.split('.')[0]:
        raise ValueError('rank %d host mismatch: expected %s; actual %s' % (rank, expected['host'], host))
    local = sorted(row['world_rank'] for row in rows if row['host'] == expected['host'])
    if local_rank != local.index(rank):
        raise ValueError('local rank differs from placement')
    if sorted(cpu_ids) != expected['cpu_ids']:
        raise ValueError('rank %d CPU affinity differs from placement' % rank)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--placement', type=Path, required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('payload', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    payload = args.payload[1:] if args.payload[:1] == ['--'] else args.payload
    if not payload or re.fullmatch(r'[A-Za-z0-9_.-]+', args.stage) is None:
        raise ValueError('invalid stage or empty MPI payload')
    rank = decimal(os.environ, 'OMPI_COMM_WORLD_RANK')
    directory = args.placement.parent / 'rank-entry' / args.stage
    directory.mkdir(parents=True, exist_ok=True)
    receipt = dict(schema='sam.donau-rank-entry.v1', rank=rank,
                   host=socket.gethostname(), cpu_ids=sorted(os.sched_getaffinity(0)),
                   job_id=os.environ.get('CCS_JOB_ID'), payload=payload, status='failed',
                   stage=args.stage, entered_at=time.time(), pid=os.getpid(),
                   communication_environment=selected_environment(os.environ))
    publish(directory / ('rank-%d.entered.json' % rank),
            dict(receipt, status='entered_before_placement_read'))
    try:
        with args.placement.open() as stream:
            placement = json.load(stream)
        receipt['expected'] = validate(placement, os.environ, receipt['host'], receipt['cpu_ids'])
        if args.stage == 'sam-context' and decimal(os.environ, 'OMPI_COMM_WORLD_LOCAL_RANK') == 0:
            diagnostic = capture_node(args.placement.parent, os.environ, receipt['host'])
            receipt['communication_evidence_status'] = diagnostic['status']
        receipt['status'] = 'passed'
    except Exception as error:
        receipt['error'] = str(error)
    publish(directory / ('rank-%d.json' % rank), receipt)
    if receipt['status'] != 'passed':
        print('sam-lingsheng: rank placement refused before MPI: ' + receipt['error'], file=sys.stderr)
        return 91
    print('SAM_RANK_ENTRY_PASS rank=%d host=%s stage=%s' % (rank, receipt['host'], args.stage), flush=True)
    os.execv(payload[0], payload)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print('sam-lingsheng: rank entry failed before MPI: ' + str(error), file=sys.stderr)
        sys.exit(91)
