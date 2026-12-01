"""Lightweight completion binding for native final checkpoints (no payload rescan)."""
from pathlib import Path
from .io import read_json, require, sha256

def document(path, limit=16<<20):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=limit,
            'native metadata missing, unsafe, or above capacity')
    return read_json(path)

def validate(attempt, layers):
    stage6=attempt/'result/stage6'
    reference=document(stage6/'FINAL.native.json')
    require(reference.get('schema')=='sam.stage6.native_reference.v1' and
            reference.get('integrity')=='sha256-per-chunk' and
            reference.get('payload_copied') is False,'native reference contract mismatch')
    target=Path(reference['directory'])
    if not target.is_absolute():target=stage6.parent/target
    expected=attempt/'checkpoints/FINAL.native'
    require(not target.is_symlink() and target.resolve()==expected.resolve() and
            expected.is_dir() and not expected.is_symlink(),'native reference directory mismatch')
    marker=document(expected/'COMPLETE.json',4096)
    manifest=document(expected/'manifest.json')
    digest=sha256(expected/'manifest.json')
    require(marker.get('schema')=='sam.native_checkpoint.complete.v1' and
            marker.get('manifest_sha256')==digest==reference.get('manifest_sha256'),
            'native manifest digest mismatch')
    require(manifest.get('schema')=='sam.native_checkpoint.v1' and
            manifest.get('integrity')=='sha256-per-chunk' and
            manifest.get('gauge')=='right-canonical-normalized','native manifest contract mismatch')
    header=manifest['semantic_header']
    require(header['generation']==reference['generation'] and
            header['identity'][2]==layers,'native generation or completed layers mismatch')
    ranks=manifest['rank_files'];chunk=manifest['chunk_bytes']
    require(isinstance(ranks,list) and len(ranks)==header['provenance'][4] and
            type(chunk) is int and chunk>0 and chunk%16==0,'native rank/chunk count mismatch')
    total=0
    for rank,record in enumerate(ranks):
        name='rank-%d.bin'%rank;size=record['bytes'];hashes=record['chunks']
        require(record['rank']==rank and record['file']==name and
                type(size) is int and size>=0 and size%16==0 and
                all(type(n) is int and n>=0 for n in record['block_counts']) and
                sum(record['block_counts'])*16==size,'native payload geometry mismatch')
        require(isinstance(hashes,list) and len(hashes)==(size+chunk-1)//chunk and
                all(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h)
                    for h in hashes),'native chunk digest coverage mismatch')
        path=expected/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size==size,
                'native payload length mismatch')
        total+=size
    require(total==reference['payload_bytes'],'native total payload size mismatch')
    return expected,total,dict(checkpoint_format='SAMNCP1',
        checkpoint_manifest_sha256=digest,payload_rehash='not_run',
        publication_verification='producer completion and metadata bindings; payload verified on independent read')
