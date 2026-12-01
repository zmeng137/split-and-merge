"""Install a cluster-neutral wrapper around already installed backend launchers."""
import argparse
from pathlib import Path
import shlex
import sys

from .__main__ import configuration
from sam_auto.io import read_json, require


def install(prefix, registry):
    prefix, registry = Path(prefix).resolve(), Path(registry).resolve(strict=True)
    for name in read_json(registry).get('clusters', {}):
        configuration(registry, name)
    require(read_json(registry).get('clusters'), 'cluster registry is empty')
    target = prefix/'bin/sam-submit'
    target.parent.mkdir(parents=True, exist_ok=True)
    tools = Path(__file__).resolve().parents[1]
    wrapper = '#!/bin/sh\nset -eu\nexport PYTHONPATH='+shlex.quote(str(tools))+'\n'
    wrapper += 'export SAM_CLUSTERS='+shlex.quote(str(registry))+'\n'
    wrapper += 'exec '+shlex.quote(sys.executable)+' -B -m sam_submit "$@"\n'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(wrapper)
    target.chmod(0o755)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    try:
        print(install(args.prefix, args.config))
        return 0
    except (ValueError, OSError) as error:
        print('sam-submit install: '+str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
