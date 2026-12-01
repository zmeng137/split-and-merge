"""Frozen launch-only selection, separate from sam.job.v2 scientific fields."""
from pathlib import Path
from .io import read_json, require

NAME = 'launch-options.json'
SCHEMA = 'sam.auto.launch-options.v1'


def selection(representation=None, factor_diagnostics=None):
    require(representation in (None, 'dense'), 'this installation requires dense ScaLAPACK; factor/PRIMME attempts are not supported')
    require(factor_diagnostics is None, 'factor diagnostics is unavailable in ScaLAPACK production')
    if representation is None:
        return None
    result = dict(schema=SCHEMA, representation=representation)
    return result


def read_selection(attempt):
    path = Path(attempt)/NAME
    if not path.exists():
        require(not path.is_symlink(), 'launch options must not be a symlink')
        return None
    require(path.is_file() and not path.is_symlink(), 'launch options must be a regular file')
    value = read_json(path)
    expected = selection(value.get('representation'), value.get('factor_diagnostics'))
    require(value == expected, 'invalid frozen launch options')
    return value


def arguments(attempt):
    value = read_selection(attempt)
    if value is None:
        return []
    result = ['--representation', value['representation']]
    return result


def validate_job(job, options):
    """Reject currently unsupported policies; never rewrite the scientific job."""
    if options is not None:
        require(options == selection(options.get('representation'), options.get('factor_diagnostics')),
                'invalid ScaLAPACK launch selection')
