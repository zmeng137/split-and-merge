"""One scientific JSON and one prepare/submit/status interface for every cluster."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from sam_auto.io import read_json, require, sha256


def configuration(path, name):
    registry = read_json(path)
    require(registry.get('schema') == 'sam.clusters.v1', 'invalid cluster registry')
    clusters = registry.get('clusters', {})
    name = name or registry.get('default_cluster')
    require(isinstance(name, str) and name in clusters, 'select a configured cluster with --cluster')
    entry = clusters[name]
    require(isinstance(entry, dict) and set(entry) == {'backend', 'command'}, 'invalid cluster entry')
    require(entry['backend'] in ('x86', 'donau'), 'unsupported cluster backend')
    command = entry['command']
    require(isinstance(command, list) and command and all(isinstance(v, str) and v for v in command),
            'cluster command must be a nonempty argument array')
    launcher = Path(command[0])
    require(launcher.is_absolute() and launcher.is_file(), 'cluster launcher must be an installed absolute path')
    digest = hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return name, entry, dict(schema='sam.cluster_attempt.v1', cluster=name,
        configuration_sha256=digest, launcher_sha256=sha256(launcher))


def invoke(entry, arguments, capture=False):
    result = subprocess.run(entry['command']+list(map(str, arguments)),
                            text=True, stdout=subprocess.PIPE if capture else None)
    if capture and result.stdout:
        print(result.stdout, end='', flush=True)
    require(result.returncode == 0, 'cluster backend exited '+str(result.returncode))
    return result.stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cluster', help='configured compute cluster name')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--params', type=Path)
    mode.add_argument('--run-prepared', type=Path)
    mode.add_argument('--status', type=Path)
    mode.add_argument('--progress', type=Path, help='frontend progress JSON for a prepared attempt')
    mode.add_argument('--capabilities', action='store_true', help='frontend mode and progress contract JSON')
    parser.add_argument('--cursor', type=Path, help='previous progress response cursor JSON')
    parser.add_argument('--rank-offset', type=int, default=0, help='rank page offset for --progress')
    parser.add_argument('--prepare-only', action='store_true')
    # Compatibility for installed local callers; ordinary users only select a cluster.
    parser.add_argument('--state-root', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--foreground', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--installation', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        require(not args.cursor or args.progress, '--cursor requires --progress')
        require(args.rank_offset == 0 or args.progress, '--rank-offset requires --progress')
        if args.capabilities:
            from .progress import capabilities
            print(json.dumps(capabilities(), ensure_ascii=False, allow_nan=False))
            return 0
        registry = Path(os.environ.get('SAM_CLUSTERS', Path.home()/'.config/sam/clusters.json'))
        name, entry, binding = configuration(registry, args.cluster)
        if args.installation:
            require(args.cluster is None and entry['backend'] == 'x86',
                    '--installation is a legacy local option; cluster installations belong in backend configuration')
            existing = args.run_prepared or args.status or args.progress
            require(not existing or not (existing/'cluster.json').exists(),
                    'cluster-bound attempts cannot override installation; use --cluster without --installation')
            require(not args.progress, '--progress uses the configured cluster; omit legacy --installation')
            legacy = ['--installation', args.installation.resolve()]
            for key in ('params', 'run_prepared', 'status', 'state_root'):
                if getattr(args, key):
                    legacy.extend(['--'+key.replace('_', '-'), getattr(args, key).resolve()])
            for key in ('prepare_only', 'foreground'):
                if getattr(args, key):
                    legacy.append('--'+key.replace('_', '-'))
            invoke(entry, legacy)
            return 0
        require(not args.prepare_only or args.params is not None, '--prepare-only requires --params')
        require(not args.state_root or args.params is not None, '--state-root requires --params')
        require(not (args.state_root or args.foreground) or entry['backend'] == 'x86',
                'legacy local options require the local backend')
        if args.params:
            extra = ['--state-root', args.state_root.resolve()] if args.state_root else []
            output = invoke(entry, ['--params', args.params.resolve(), '--prepare-only', *extra], capture=True)
            attempts = re.findall(r'^Attempt: (.+)$', output, flags=re.MULTILINE)
            require(len(attempts) == 1, 'backend did not return exactly one prepared attempt')
            attempt = Path(attempts[0]).resolve(strict=True)
            require(attempt.is_dir(), 'prepared attempt is not a directory')
            with (attempt/'cluster.json').open('x', encoding='utf-8') as stream:
                json.dump(binding, stream, indent=2)
                stream.write('\n')
            if args.prepare_only:
                return 0
        else:
            attempt = (args.run_prepared or args.status or args.progress).resolve(strict=True)
            if not (attempt/'cluster.json').exists() and args.cluster is None and entry['backend'] == 'x86':
                pass  # Legacy local records remain subject to the backend's frozen receipts.
            else:
                frozen = read_json(attempt/'cluster.json')
                require(frozen.get('schema') == binding['schema'] and frozen.get('cluster') == name,
                        'prepared attempt belongs to another cluster')
                if args.run_prepared:
                    require(frozen == binding, 'cluster configuration or launcher changed; prepare a new attempt')
        if args.progress:
            from .progress import snapshot
            cursor = read_json(args.cursor) if args.cursor else None
            print(json.dumps(snapshot(attempt, cursor, args.rank_offset), ensure_ascii=False, allow_nan=False))
            return 0
        action = ('--status' if args.status else '--run-prepared') if entry['backend'] == 'x86' else (
                  '--report' if args.status else '--submit-attempt')
        extra = ['--foreground'] if args.foreground and not args.status else []
        invoke(entry, [action, attempt, *extra])
        return 0
    except (ValueError, OSError) as error:
        print('sam-submit: '+str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
