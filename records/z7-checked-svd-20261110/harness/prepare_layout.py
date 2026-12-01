import hashlib,json,pathlib,shutil,tarfile
ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT.parent/'layout-opt-20261109/swap8192-frame16384-56n-v1'
PROD=ROOT.parent/'chi8192-production-20261109/run-192n-v1'
REPO=pathlib.Path('E:/灵晟/SAM-z7-layout-opt-20261109')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8',newline='\n')
BUILD=r'''import concurrent.futures,hashlib,json,pathlib,socket,subprocess
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
b=p.parent.parent/'svd-opt-20261107/product-build-v15';r=json.loads((b/'build-receipt.json').read_text())
def sha(f):return hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
assert sha(b/'sam.out')==r['binary_sha256']
manifest=json.loads((p/'source-manifest.json').read_text())
for n,h in manifest.items():assert sha(p/n)==h,n
cwd='/home/share/zhoujingren/sam-z7-tfim-20261104/baseline-build-shanghanshu/source/build/circuit-source'
sources=[('zn_main','swap_bench.cc')]+[(n,n+'.cc') for n in ['scalapack_zn_tensor','scalapack_zn_partial_factorization','scalapack_zn_factorization','scalapack_zn_moments','scalapack_zn_swap_runtime']]
sources=[(k if k in r['compile'] else next(x for x,c in r['compile'].items() if pathlib.Path(c[c.index('-c')+1]).name==src),src) for k,src in sources]
replace={k+'.o':str(p/(k+'.o')) for k,_ in sources}
reused={x:r['output_objects'][x] for x in r['link'] if x.endswith('.o') and pathlib.Path(x).name not in replace}
for f,h in reused.items():assert sha(f)==h,f
def build(pair):
 k,src=pair;c=r['compile'][k][:];c[1:1]=['-I'+str(p/'include'),'-I'+str(p),'-I'+str(b/'include')]
 c[c.index('-c')+1]=str(p/src);c[c.index('-o')+1]=str(p/(k+'.o'))
 with (p/('compile-'+k+'.log')).open('w') as log:subprocess.run(c,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,check=True)
 return k,c
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:compiled=dict(pool.map(build,sources))
link=[replace.get(pathlib.Path(x).name,x) for x in r['link']];link[link.index('-o')+1]=str(p/'bench.out');subprocess.run(link,cwd=cwd,check=True)
(p/'build-receipt.json').write_text(json.dumps(dict(status='PASS',host=socket.gethostname(),pr32_head='474a3385ca107992399b04a4f8c51b6014ae7809',binary_sha256=sha(p/'bench.out'),source_sha256=manifest,compile=compiled,link=link,reused_objects=reused),indent=2)+'\n')
'''
REUSE=r'''import hashlib,json,pathlib,shutil,socket
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
b=p.parent/'pr32-swap-build-1n-v1';r=json.loads((b/'build-receipt.json').read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(b/'bench.out')==r['binary_sha256']
assert json.loads((p/'source-manifest.json').read_text())==r['source_sha256']
for n,h in r['source_sha256'].items():assert sha(p/n)==h,n
shutil.copy2(b/'bench.out',p/'bench.out');r['reused_from']=str(b);r['reuse_host']=socket.gethostname()
(p/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
'''
for build_only in [True,False]:
 name='pr32-swap-build-1n-v1' if build_only else 'pr32-swap8192-192n-v1'
 p=ROOT/name;p.mkdir(exist_ok=False)
 for n in ['control.py','binding.py','probe_binding_mpi.py','verify_libraries.py','measure_launch.py','frozen-ldd.txt']:shutil.copy2(PROD/n,p/n)
 shutil.copy2(SOURCE/'check_memory.py',p/'check_memory.py')
 shutil.copytree(SOURCE/'include',p/'include')
 for f in (p/'include').rglob('*'):
  src=REPO/'common/sam'/f.relative_to(p/'include')
  if f.is_file() and src.is_file():shutil.copy2(src,f)
 for n in ['scalapack_zn_tensor','scalapack_zn_partial_factorization','scalapack_zn_factorization','scalapack_zn_moments','scalapack_zn_swap_runtime']:shutil.copy2(REPO/'common/sam/platform'/(n+'.cc'),p/(n+'.cc'))
 shutil.copy2(SOURCE/'swap_bench.cc',p/'swap_bench.cc')
 save(p/'source-manifest.json',{f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file() and f.suffix in ['.cc','.h','.inc']})
 (p/'build_profile.py').write_text(BUILD if build_only else REUSE,encoding='utf-8',newline='\n')
 nodes=1 if build_only else 192
 req=dict(mode='pr32-build' if build_only else 'pr32-full-size-swap-pair',job_name='sam-'+name,nodes=nodes,ranks=nodes*16,ranks_per_node=16,grid=[4,4] if build_only else [48,64],memory_gib_per_node=441,threads=16,cores_per_node=256,per_node_required_bytes=(64<<30) if build_only else 16*((24<<30)+(16<<20))+(32<<30),purpose='Build only on one compute node' if build_only else 'One-shot actual chi8192-shaped swap+sector-transfer comparison, same192nodes; synthetic values, no SVD or physical-accuracy claim')
 save(p/'run-request.json',req)
 t=(SOURCE/'job.dsub.template').read_text().replace('profile-result.json" 28 32','profile-result.json" 48 64')
 if build_only:t=t[:t.index('python3 build_profile.py')]+'''python3 build_profile.py > build.log 2>&1
ldd "$ROOT/bench.out" > ldd.txt
python3 verify_libraries.py
'''
 (p/'job.dsub.template').write_text(t,encoding='utf-8',newline='\n')
 for f in p.glob('*.py'):compile(f.read_text(),str(f),'exec')
 files=sorted(f for f in p.rglob('*') if f.is_file());(p/'payload-files.sha256').write_text(''.join(sha(f)+'  '+f.relative_to(p).as_posix()+'\n' for f in files),encoding='utf-8',newline='\n')
 with tarfile.open(ROOT/(name+'.tar'),'w') as tf:
  for f in p.rglob('*'):
   if f.is_file():tf.add(f,arcname=f.relative_to(p).as_posix())
 print(name,nodes,'nodes',len(files),'files')
