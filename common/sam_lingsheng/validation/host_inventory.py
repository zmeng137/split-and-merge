#!/usr/bin/env python3
"""Collect validation inventory with explicit collector-cgroup CPU permission."""
import argparse
import json
import os
from pathlib import Path
import sys

# This file is also invoked by absolute path from a remote SSH working directory.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.lingsheng_probe.lib.host_inventory import collect_inventory, _memory_bytes
from sam_lingsheng.validation.cpu_allowance import collect_effective_cpu_allowance


def collect_validation_inventory(*, expected_host=None):
    """Extend shared schema 2; parent affinity remains unchanged diagnostics."""
    document = collect_inventory(expected_host=expected_host)
    # Use kernel interfaces: compute nodes need no dnode, uname or other query CLI.
    document['architecture'] = os.uname().machine
    document['mem_total_bytes'] = _memory_bytes(Path('/proc/meminfo'), 'MemTotal')
    document['effective_cpu_allowance'] = collect_effective_cpu_allowance()
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-host', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    document = collect_validation_inventory(expected_host=args.expected_host)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = args.output_dir / (document['host'] + '.json')
    # An incomplete write stays visible as failed evidence and is never reused.
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        stream.write(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
