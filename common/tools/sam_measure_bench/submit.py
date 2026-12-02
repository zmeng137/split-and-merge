"""Submit one independent measurement job from --params; 0 means accepted, not finished."""
import argparse
from pathlib import Path
import sys

if __package__:
    # campaign's established imports use its own tools directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign
from json_params import load_params


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--params', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true',
                        help='validate and prepare, without submitting a Donau job')
    args = parser.parse_args(argv)
    try:
        prepared = load_params(args.params)
        campaign.prepare(prepared)
        if not args.prepare_only:
            campaign.submit(prepared.state)
        return 0
    except (ValueError, OSError, TimeoutError) as error:
        print('sam-measure-submit: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
