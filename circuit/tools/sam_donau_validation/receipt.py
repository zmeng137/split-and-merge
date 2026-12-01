"""Publish a complete rank receipt without exposing a partially written name."""
import json
import os
from pathlib import Path
import uuid


def publish(path, value):
    path = Path(path)
    raw = (json.dumps(value, sort_keys=True, allow_nan=False)+'\n').encode('utf-8')
    if len(raw) > 64 << 10:
        raise ValueError('rank receipt exceeds byte quota')
    temporary = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    try:
        with temporary.open('xb') as stream:
            if stream.write(raw) != len(raw):
                raise OSError('short rank receipt write')
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.read_bytes() != raw:
            raise OSError('rank receipt readback differs before publication')
        # Same-directory link is atomic and refuses an existing canonical name.
        # Unlike replace(), it cannot overwrite another rank's retained evidence.
        os.link(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
