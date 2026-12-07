"""Checkpoint selection, resource-plan capture and rank-result validation for measurement jobs."""
import argparse,hashlib,json,math,os,re,shlex,stat,subprocess,sys,time
from pathlib import Path
from .suite import require, connected_records


MAX_RESOURCE_PLAN_BYTES=1<<20


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def capture_resource_plan(requested):
    path=Path(requested).absolute()
    require(not path.is_symlink(),'resource plan must be a regular file')
    entry=path.lstat()
    require(stat.S_ISREG(entry.st_mode),'resource plan must be a regular file')
    require(0<entry.st_size<=MAX_RESOURCE_PLAN_BYTES,'resource plan size is invalid')
    flags=os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0)
    descriptor=os.open(str(path),flags)
    try:
        before=os.fstat(descriptor)
        require(stat.S_ISREG(before.st_mode),'resource plan must be a regular file')
        require(0<before.st_size<=MAX_RESOURCE_PLAN_BYTES,'resource plan size is invalid')
        identity=('st_dev','st_ino','st_size','st_mtime_ns')
        require(all(getattr(before,name)==getattr(entry,name) for name in identity),
                'resource plan changed before capture')
        remaining=before.st_size;chunks=[]
        while remaining:
            chunk=os.read(descriptor,min(remaining,65536))
            require(chunk,'resource plan changed during capture')
            chunks.append(chunk);remaining-=len(chunk)
        require(not os.read(descriptor,1),'resource plan changed during capture')
        after=os.fstat(descriptor)
    finally:os.close(descriptor)
    require(all(getattr(before,name)==getattr(after,name) for name in identity),
            'resource plan changed during capture')
    data=b''.join(chunks)
    try:value=json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError,ValueError) as error:
        raise ValueError('resource plan is not valid UTF-8 JSON: '+str(error))
    require(type(value) is dict,'resource plan must be a JSON object')
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),value=value,
                size=len(data),mtime_ns=before.st_mtime_ns)


def select_checkpoint(source):
    checkpoint_dir=Path(source)/'checkpoints'
    legacy=checkpoint_dir/'FINAL.samdpc2';native=checkpoint_dir/'FINAL.native'
    found=[path for path in (native,legacy) if path.exists()]
    require(len(found)==1,'ambiguous or missing final checkpoint format')
    require((found[0]==native and found[0].is_dir()) or
            (found[0]==legacy and found[0].is_file()),'final checkpoint type differs')
    return found[0]


def validate_rank_results(ranks,owner):
    """Validate storage layout and rank-local evidence without rereading samples."""
    common=('sample_count','sample_file','sample_fingerprint')
    require(ranks and all(x['samples']==owner['samples'] and
            all(x.get(k)==owner.get(k) for k in common) for x in ranks),
            'rank results differ')
    storage=owner.get('result_storage','per-rank')
    connected=connected_records(owner)
    connected_metadata=('connected_value_count','connected_value_fingerprint')
    require(all(all(row.get(key)==owner.get(key) for key in connected_metadata) for row in ranks),
            'connected rank results differ')
    if storage!='shared-rank0':
        require(storage=='per-rank' and all(x['values']==owner['values'] for x in ranks),
                'rank results differ')
        require(all(connected_records(row)==connected for row in ranks),
                'connected rank results differ')
        return
    expected='rank-0-%d-%s.json'%(owner['repeat'],owner['mode'])
    count=len(owner.get('values',[]));fingerprint=owner.get('value_fingerprint')
    require(count>0 and owner.get('value_count')==count and
            isinstance(owner.get('contracted_query_ids'),list) and
            isinstance(fingerprint,str) and fingerprint,
            'rank results differ')
    for rank,row in enumerate(ranks):
        require(row.get('result_storage')=='shared-rank0' and
                row.get('value_count')==count and row.get('value_fingerprint')==fingerprint,
                'rank results differ')
        if rank==0:
            require(row.get('values')==owner['values'] and
                    row.get('contracted_query_ids')==owner['contracted_query_ids'],
                    'rank results differ')
            require(connected_records(row)==connected, 'connected rank results differ')
        else:
            require('values' not in row and 'contracted_query_ids' not in row and
                    'connected_values' not in row and
                    row.get('result_owner_rank')==0 and row.get('values_file')==expected and
                    row.get('query_mapping_file')==expected,
                    'rank results differ')
