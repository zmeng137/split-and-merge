"""Verify the selected native link inputs; performs no numerical self-test."""
import argparse,hashlib,json,re
from pathlib import Path

def verify(profile):
    text=profile.read_text()
    values=dict(re.findall(r'^override SAM_LINGSHENG_([A-Z0-9_]+)\s*:=\s*(\S+)\s*$',text,re.M))
    files={}
    for name in ('COMPILER','MPICXX','MPIRUN','KSCALAPACK','KLAPACK','KBLAS','KSERVICE'):
        path=Path(values[name]);digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1<<20),b''):digest.update(chunk)
        actual=digest.hexdigest()
        if actual!=values[name+'_SHA256']:raise ValueError('provider identity differs: '+name)
        files[name]={'path':str(path),'sha256':actual}
    return dict(schema='sam.measurement.native_provider.v1',files=files)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args();value=verify(args.profile)
    if args.receipt.exists():
        if json.loads(args.receipt.read_text())!=value:raise ValueError('provider receipt changed')
    else:
        with args.receipt.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print('Native compiler, MPI and ScaLAPACK/BLAS link inputs verified')
if __name__=='__main__':main()
