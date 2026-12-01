"""Bounded native publication helpers shared by both cluster backends."""
import json
from .io import require

def _rows(path):
    require(path.is_file() and not path.is_symlink(), 'torus persisted journal missing or unsafe')
    with path.open('rb') as stream:
        while True:
            line=stream.readline((16<<20)+1)
            if not line:break
            require(len(line) <= 16<<20, 'torus journal row exceeds metadata bound')
            # Reuse strict duplicate/nonfinite checks without loading the full journal.
            def pairs(items):
                value={}
                for key,item in items:
                    require(key not in value, 'duplicate torus journal key');value[key]=item
                return value
            def constant(value):raise ValueError('nonfinite torus journal value')
            value=json.loads(line,object_pairs_hook=pairs,parse_constant=constant)
            require(isinstance(value,dict), 'torus journal row must be an object')
            yield value



def _local_extent(n,tile,coord,processes):
    full,rest=divmod(n,tile)
    return (full//processes)*tile+(tile if coord<full%processes else 0)+(rest if coord==full%processes else 0)
