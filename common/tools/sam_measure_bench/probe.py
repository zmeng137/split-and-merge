"""Read a bounded geometry prefix only; full integrity is checked by C++ recovery."""
import hashlib,json,os,stat,struct
from pathlib import Path
try:
    from .suite import require
except ImportError:
    from suite import require

def _native(path):
    def small(name,maximum):
        p=path/name
        info=p.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_size<=maximum,
                'native checkpoint metadata is missing, linked, or exceeds bound: '+name)
        with p.open('rb') as f:
            value=f.read(maximum+1)
        require(len(value)==info.st_size and p.lstat().st_mtime_ns==info.st_mtime_ns,
                'native checkpoint metadata changed: '+name)
        return value,info
    complete,marker_stat=small('COMPLETE.json',4096)
    marker=json.loads(complete)
    require(marker['schema']=='sam.native_checkpoint.complete.v1','native completion schema differs')
    manifest_raw,manifest_stat=small('manifest.json',64<<20)
    digest=hashlib.sha256(manifest_raw).hexdigest()
    require(marker['manifest_sha256']==digest,'native manifest and COMPLETE differ')
    manifest=json.loads(manifest_raw)
    require(manifest['schema']=='sam.native_checkpoint.v1' and
            manifest['integrity']=='sha256-per-chunk' and
            manifest['encoding']=='complex128-little-endian-native-local-column-major-no-padding',
            'native manifest format differs')
    header=manifest['semantic_header'];identity=header['identity'];provenance=header['provenance']
    require(len(identity)==5 and len(provenance)==5,'native checkpoint identity malformed')
    blocks=[];seen=set()
    for block_id,sites,shape in header['blocks']:
        require(0<len(sites)<=62 and len(shape)==3 and shape[1]==1<<len(sites) and
                min(shape)>0 and len(set(sites))==len(sites) and not seen.intersection(sites),
                'invalid native block geometry')
        seen.update(sites);blocks.append(dict(id=block_id,sites=sites,extents=shape))
    require(0<len(blocks)<=4096,'native block count outside bound')
    payload_bytes=0;payload_files=[]
    for rank,file in enumerate(manifest['rank_files']):
        name='rank-%d.bin'%rank
        require(file['rank']==rank and file['file']==name,'native rank file identity differs')
        info=(path/name).lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_size==file['bytes'],
                'native payload file length/type differs: '+name)
        payload_bytes+=info.st_size
        payload_files.append(dict(file=name,bytes=info.st_size,mtime_ns=info.st_mtime_ns))
    require(len(payload_files)==provenance[4],'native writer rank count differs')
    return dict(path=str(path),checkpoint_format='SAMNCP1',
        bytes=payload_bytes+len(manifest_raw)+len(complete),payload_bytes=payload_bytes,
        index_bytes=len(manifest_raw),mtime_ns=manifest_stat.st_mtime_ns,
        complete_mtime_ns=marker_stat.st_mtime_ns,manifest_sha256=digest,
        payload_files=payload_files,blocks=blocks,site_ids=sorted(seen),
        source_circuit=identity[1],circuit_id=identity[0],completed_layers=identity[2],
        generation=header['generation'],partition_generation=header['partition_generation'],
        final_plan=identity[3],configuration=identity[4],
        integrity='manifest SHA-256 bound to COMPLETE; payload chunks verified by C++ recovery')

def probe(path):
    path=Path(path).resolve(strict=True)
    if path.is_dir():return _native(path)
    with path.open('rb') as f:
        stat=os.fstat(f.fileno())
        prefix=f.read(28)
        require(len(prefix)==28 and prefix[:8]==b'SAMDPC2\0','not SAMDPC2')
        version,index_bytes,payload_bytes=struct.unpack('<IQQ',prefix[8:])
        require(version==2 and 28+index_bytes+payload_bytes+64==stat.st_size,'checkpoint extent differs')
        end=28+index_bytes
        def read(n):
            require(0<=n<=1<<20 and f.tell()+n<=end,'geometry prefix outside bounded index')
            value=f.read(n);require(len(value)==n,'short index');return value
        def word():return struct.unpack('<Q',read(8))[0]
        circuit_id=word();source=read(word()).decode('utf8')
        layers,final_plan,config,generation,partition=(word() for _ in range(5))
        count=word();require(0<count<=4096,'block count outside bound')
        blocks=[];seen=set()
        for _ in range(count):
            block_id=word();n=word();require(0<n<=62,'block site count outside bound')
            sites=[word() for _ in range(n)];shape=[word(),word(),word()]
            require(len(set(sites))==n and not seen.intersection(sites),'repeated physical site')
            require(shape[1]==1<<n and min(shape)>0,'invalid canonical block geometry')
            seen.update(sites);blocks.append(dict(id=block_id,sites=sites,extents=shape))
        f.seek(-64,os.SEEK_END);trailer=f.read(64)
        final=os.fstat(f.fileno())
        require((stat.st_size,stat.st_mtime_ns)==(final.st_size,final.st_mtime_ns),'checkpoint changed while inspecting')
    return dict(path=str(path),checkpoint_format='SAMDPC2',bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
        index_bytes=index_bytes,payload_bytes=payload_bytes,blocks=blocks,site_ids=sorted(seen),
        source_circuit=source,circuit_id=circuit_id,completed_layers=layers,generation=generation,
        partition_generation=partition,final_plan=final_plan,configuration=config,
        index_sha256=trailer[:32].hex(),payload_sha256=trailer[32:].hex(),
        integrity='unverified geometry prefix; full C++ inspection and recovery required')

def memory_estimate(metadata,world,batch,threads):
    require(all(type(n) is int and n>0 for n in (world,batch,threads)),'invalid resource count')
    resident=[0]*world;boundary=1;slice_elements=1;physical=1;environment=0
    backend_fixed=0;backend_per_query=0
    for ordinal,block in enumerate(metadata['blocks']):
        left,d,right=block['extents'];physical=max(physical,d)
        boundary=max(boundary,left,right);slice_elements=max(slice_elements,left*right)
        environment+=right*right*16
        # Minimum one-physical panel plus cached native boundaries. The
        # runtime uses checked sizeof-based leases and may select larger panels
        # within the admitted budget; this is not a measured memory peak.
        backend_fixed=max(backend_fixed,64*(left*left+right*right)+(4*16384)+256*world+512*left*right)
        backend_per_query=max(backend_per_query,64*left+128*right+16*(left*left+right*right)+1024)
        pieces=min(world,d);base,extra=divmod(d,pieces)
        for i in range(pieces):resident[(ordinal+i)%world]+=left*(base+(i<extra))*right*16
    # Includes encoded/decoded index copies plus fixed transport/control reserve.
    metadata_factor=64 if metadata.get('checkpoint_format')=='SAMNCP1' else 8
    metadata_budget=metadata_factor*metadata['index_bytes']+(64<<20)
    contraction=(10*batch*boundary*boundary+8*slice_elements)*16
    sampling=batch*(2*boundary*16+physical*16+world*16+64)+threads*boundary*16+physical*8+slice_elements*16
    backend_minimum=backend_fixed+batch*backend_per_query
    estimated=max(resident)+metadata_budget+environment+max(contraction,sampling)+backend_minimum
    return dict(estimated_rank_peak_bytes=estimated,resident_bytes_per_rank=resident,
                metadata_reserve_bytes=metadata_budget,environment_reserve_bytes=environment,
                measurement_workspace_bytes=max(contraction,sampling),
                backend_minimum_workspace_bytes=backend_minimum,
                memory_status='NOT_VERIFIED',
                note='preflight admission estimate including minimum distributed panels; larger runtime panels remain ledger-bounded, not a cgroup peak')
