"""Linux platform boundaries. No lattice, bond, hostname or CPU-number constants."""
import hashlib
import json
from pathlib import Path, PurePosixPath


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.writing')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def checked_files(root,files):
    root=Path(root).resolve()
    for name,pin in files.items():
        rel=PurePosixPath(name)
        path=(root/name).resolve()
        if rel.is_absolute() or '..' in rel.parts or root not in path.parents:
            raise ValueError('source path escapes root')
        if sha(path)!=pin:raise ValueError('source identity differs: '+name)


def physical_cpus(allowed,topology,cap):
    if type(cap) is not int or cap<1:raise ValueError('invalid physical CPU cap')
    chosen={}
    for cpu in sorted(allowed):
        if cpu not in topology:raise ValueError('CPU topology is incomplete')
        chosen.setdefault(topology[cpu],cpu)
    return list(chosen.values())[:cap]


def split_cpus(cpus,ranks,threads):
    if ranks<1 or threads<1 or ranks*threads>=len(cpus):
        raise ValueError('ranks/threads leave no controller physical core')
    return [cpus[i*threads:(i+1)*threads] for i in range(ranks)],cpus[ranks*threads]


def memory_budget(limit,ranks):
    gib=1<<30
    controller,reserve,margin=4*gib,12*gib,2*gib
    total=((limit-controller-reserve)//ranks-margin)//(1<<20)*(1<<20)
    if total<2*gib:raise ValueError('memory cap cannot admit controller, rank runtime and workspaces')
    return dict(total=total,resident=total,workspace=total,process_margin=margin,
                address_limit=total+margin,controller=controller,reserve=reserve)
