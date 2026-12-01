"""One JSON in; one complete, independently recorded attempt out."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name

from . import controller
from .io import read_json, require


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", type=Path)
    parser.add_argument("--site", type=Path, default=Path(__file__).resolve().parent.parent / "site.json")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--record", type=Path, help="exclusive preparation pointer; requires --prepare-only")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--submit-attempt", type=Path)
    actions.add_argument("--report", type=Path)
    actions.add_argument("--run", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--representation", choices=("dense",))
    parser.add_argument("--factor-diagnostics", choices=("strict", "performance"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        installed = controller.check_installation(required=__package__ == "sam_auto")
        if installed is not None:
            require(args.site.resolve() == Path(__file__).resolve().parent.parent / "site.json",
                    "installed launcher requires its verified site.json")
        action = args.submit_attempt or args.report or args.run
        require(not action or (args.representation is None and args.factor_diagnostics is None),
                "existing attempt action cannot override its frozen representation")
        from .representation import selection
        selection(args.representation, args.factor_diagnostics)
        require(not (action and (args.job or args.prepare_only)), "existing attempt action cannot take a job")
        require(not args.record or (args.job and args.prepare_only and not action),
                "--record requires a job and --prepare-only")
        if args.report:
            controller.report(args.report)
        elif args.run:
            return controller.run(args.run)
        elif args.submit_attempt:
            controller.submit(args.submit_attempt)
        else:
            require(args.job is not None, "provide one SAM job JSON")
            site = read_json(args.site)
            options = {} if args.representation is None else dict(representation=args.representation, factor_diagnostics=args.factor_diagnostics)
            attempt = (controller.prepare_recorded(args.job, site, args.record, **options) if args.record
                       else controller.prepare(args.job, site, **options))
            print("Attempt: " + str(attempt))
            if not args.prepare_only:
                controller.submit(attempt)
        return 0
    except (ValueError, OSError, TimeoutError) as error:
        print("sam-submit: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
