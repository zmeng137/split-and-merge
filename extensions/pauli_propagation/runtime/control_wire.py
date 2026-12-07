"""Preflight compact ASCII JSON without materializing an encoded copy."""
import math

from operator_artifact_metadata import require


class WireCapacity(ValueError):
    pass


def _capacity(fits):
    if not fits:
        raise WireCapacity('controller message exceeds admission')


def wire_bound(value, remaining, depth=0):
    require(depth <= 18, 'controller message nesting exceeds domain')
    _capacity(remaining >= 0)
    kind = type(value)
    if kind is str:
        # Fast reject even a string consisting entirely of unescaped characters.
        _capacity(len(value)+2 <= remaining)
        count = 2
        for char in value:
            code = ord(char)
            count += (12 if code > 65535 else 6 if code >= 127 or code < 32 else
                      2 if char in ('"', '\\') else 1)
            _capacity(count <= remaining)
    elif kind in (list, tuple, dict):
        count = 2
        for key in value:
            if kind is dict:
                require(type(key) is str, 'controller JSON key must be text')
                count += wire_bound(key, remaining-count, depth+1)+1
                item = value[key]
            else:
                item = key
            count += wire_bound(item, remaining-count, depth+1)+1
        if value:
            count -= 1
    elif kind is int:
        require(value.bit_length() <= 64, 'controller integer exceeds JSON domain')
        count = len(str(value))
    elif kind is float:
        require(math.isfinite(value), 'nonfinite controller scalar')
        count = len(repr(value))
    else:
        require(value is None or kind is bool, 'unsupported controller JSON scalar')
        count = 5 if value is False else 4
    _capacity(count <= remaining)
    return count


def admit_wire(value, cap):
    # JSON wire ends in one LF. Input remains separately retained by the caller.
    return 1 + wire_bound(value, (cap-65536)//256-1)


def sequence_fits(header, items, cap):
    """Count the added items of an initially empty JSON array; retain one item view at a time."""
    limit = (cap-65536)//256-1
    try:
        used = wire_bound(header,limit)
        for index,item in enumerate(items):
            used += int(index>0)
            used += wire_bound(item,limit-used)
        return True
    except WireCapacity:
        return False
