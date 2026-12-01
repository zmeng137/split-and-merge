import concurrent.futures,hashlib,json,pathlib,shutil,tarfile
ROOT=pathlib.Path(__file__).resolve().parent
REPO=pathlib.Path('E:/灵晟/SAM-z7-checked-partial-20261109')
OLD=ROOT.parent/'layout-opt-20261109/trajectory-layout-v1'
PROD=ROOT.parent/'chi8192-production-20261109/run-192n-v1'
REMOTE='/home/share/zhoujingren/sam-z7-tfim-20261104/pr32-no-full-svd-validation-20261109'
COMMIT='bf21f5ea76a5039a232de70fc3dc11e1b65c96bd'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8',newline='\n')
BUILD=r'''import concurrent.futures,hashlib,json,pathlib,socket,subprocess
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
b=p.parent.parent/'svd-opt-20261107/product-build-v15';r=json.loads((b/'build-receipt.json').read_text())
def sha(x):return hashlib.sha256(pathlib.Path(x).read_bytes()).hexdigest()
frozen=json.loads((p/'source-manifest.json').read_text())
for n,h in frozen.items():assert sha(p/n)==h,n
assert sha(b/'sam.out')==r['binary_sha256']
for n,h in r['source']['files'].items():assert sha(b/n)==h,n
cwd='/home/share/zhoujingren/sam-z7-tfim-20261104/baseline-build-shanghanshu/source/build/circuit-source'
for name in ['effort_policy_test','reconstruction_check_test']:
 subprocess.run(['mpicxx','-std=c++17','-O2','-Wall','-Wextra','-Wpedantic','-Werror','-I'+str(p/'include'),'-I'+str(b/'include'),str(p/(name+'.cc')),'-o',str(p/(name+'.out'))],check=True)
 subprocess.run([str(p/(name+'.out'))],check=True)
sources=['scalapack_zn_tensor.cc','scalapack_zn_partial_factorization.cc','scalapack_zn_factorization.cc','scalapack_zn_moments.cc','scalapack_zn_swap_runtime.cc','zn_swap_run.cc','sam_product_mpi_main.cc']
def key_for(src):return next(k for k,c in r['compile'].items() if pathlib.Path(c[c.index('-c')+1]).name==src)
keys={key_for(src):src for src in sources};replacements={k+'.o':str(p/(k+'.o')) for k in keys}
reused={x:r['output_objects'][x] for x in r['link'] if x.endswith('.o') and pathlib.Path(x).name not in replacements}
for f,h in reused.items():assert sha(f)==h,f
def compile_one(pair):
 key,src=pair;c=r['compile'][key][:]
 c=[('-DSAM_SOURCE_COMMIT="474a3385ca107992399b04a4f8c51b6014ae7809+checked-test"') if v.startswith('-DSAM_SOURCE_COMMIT=') else v for v in c]
 c[1:1]=['-I'+str(p/'include'),'-I'+str(p),'-I'+str(b/'include')]
 c[c.index('-c')+1]=str(p/src);c[c.index('-o')+1]=str(p/(key+'.o'))
 with (p/('compile-'+key+'.log')).open('w') as out:subprocess.run(c,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,check=True)
 return key,c
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:compiled=dict(pool.map(compile_one,keys.items()))
link=[replacements.get(pathlib.Path(x).name,x) for x in r['link']];link[link.index('-o')+1]=str(p/'bench.out');subprocess.run(link,cwd=cwd,check=True)
(p/'build-receipt.json').write_text(json.dumps(dict(status='PASS',host=socket.gethostname(),base_commit='474a3385ca107992399b04a4f8c51b6014ae7809',binary_sha256=sha(p/'bench.out'),compile=compiled,link=link,reused_objects=reused,source_sha256=frozen,test_interception='only if SAM_ZN_CHECKED_BENCH is set and chi8192 real block rank >=140000'),indent=2)+'\n')
print('PASS benchmark build',sha(p/'bench.out'),flush=True)
'''
REUSE=r'''import hashlib,json,pathlib,shutil,socket
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
old=p.parent/'trajectory-7x4-chi512-v4';r=json.loads((old/'build-receipt.json').read_text())
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(old/'bench.out')==r['binary_sha256']
frozen=json.loads((p/'source-manifest.json').read_text());assert frozen==r['source_sha256']
for n,h in frozen.items():assert sha(p/n)==h,n
shutil.copy2(old/'bench.out',p/'bench.out');r['reuse_verified_on']=socket.gethostname();r['reused_from']=str(old)
(p/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
'''
REPAIR_MAIN=r'''import concurrent.futures,hashlib,json,pathlib,socket,subprocess
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
old=p.parent/'trajectory-7x4-chi512-v4';r=json.loads((old/'build-receipt.json').read_text())
def sha(x):return hashlib.sha256(pathlib.Path(x).read_bytes()).hexdigest()
assert sha(old/'bench.out')==r['binary_sha256']
frozen=json.loads((p/'source-manifest.json').read_text());assert set(frozen)==set(r['source_sha256'])
changed={n for n,h in frozen.items() if h!=r['source_sha256'][n]}
assert changed=={'include/platform/zn_adaptive_partial_svd.h','include/platform/sector_parallel/sector_parallel_algorithm.h','include/local/zn_prefix_truncation.h','include/platform/zn_checked_reconstruction.h','reconstruction_check_test.cc'},changed
for n,h in frozen.items():assert sha(p/n)==h,n
cwd='/home/share/zhoujingren/sam-z7-tfim-20261104/baseline-build-shanghanshu/source/build/circuit-source'
subprocess.run(['mpicxx','-std=c++17','-O2','-Wall','-Wextra','-Wpedantic','-Werror','-I'+str(p/'include'),'-I'+str(p.parent.parent/'svd-opt-20261107/product-build-v15/include'),str(p/'reconstruction_check_test.cc'),'-o',str(p/'reconstruction-check.out')],check=True)
subprocess.run([str(p/'reconstruction-check.out')],check=True)
keys=['sam_product_mpi_main','scalapack_zn_partial_factorization']
def compile_one(key):
 c=r['compile'][key][:]
 c=[('-DSAM_SOURCE_COMMIT="COMMIT_VALUE"') if x.startswith('-DSAM_SOURCE_COMMIT=') else x for x in c]
 c[1:1]=['-I'+str(p/'include'),'-I'+str(p)]
 c[c.index('-c')+1]=str(p/(key+'.cc'));c[c.index('-o')+1]=str(p/(key+'.o'))
 with (p/('compile-'+key+'.log')).open('w') as out:subprocess.run(c,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,check=True)
 return key,c
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:compiled=dict(pool.map(compile_one,keys))
replacements={k+'.o':str(p/(k+'.o')) for k in keys}
link=[replacements.get(pathlib.Path(x).name,x) for x in r['link']]
reused={x:sha(x) for x in link if x.endswith('.o') and x not in replacements.values()}
link[link.index('-o')+1]=str(p/'bench.out');subprocess.run(link,cwd=cwd,check=True)
r.update(source_commit='COMMIT_VALUE',source_sha256=frozen,binary_sha256=sha(p/'bench.out'),parent_binary_sha256=r['binary_sha256'],host=socket.gethostname(),link=link,reused_objects=reused,repair='Changed checked policy and entrypoint rebuilt; all other numerical objects reused and hashed')
r['compile'].update(compiled)
(p/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print('PASS reconstruction policy build',r['binary_sha256'])
'''
def prepare(name,big=False,reuse=False):
 p=ROOT/name;p.mkdir(exist_ok=False)
 for n in ['control.py','binding.py','check_memory.py','probe_binding_mpi.py','verify_libraries.py','measure_launch.py','frozen-ldd.txt']:
  shutil.copy2(PROD/n,p/n)
 shutil.copytree(OLD/'include',p/'include')
 for f in (p/'include').rglob('*'):
  src=REPO/'common/sam'/f.relative_to(p/'include')
  if f.is_file() and src.is_file():shutil.copy2(src,f)
 for rel in ['local/zn_reconstruction_check.h','platform/zn_checked_reconstruction.h']:
  shutil.copy2(REPO/'common/sam'/rel,p/'include'/rel)
 for src in (REPO/'common/sam/platform').glob('zn*.inc'):shutil.copy2(src,p/'include/platform'/src.name)
 for n in ['effort_policy_test.cc','reconstruction_check_test.cc']:
  shutil.copy2(REPO/'circuit/tools/sam_z7_kernel_bench'/n,p/n)
 shutil.copy2(ROOT/'checked_compare.h',p/'checked_compare.h')
 for n in ['scalapack_zn_tensor','scalapack_zn_partial_factorization','scalapack_zn_factorization','scalapack_zn_moments','scalapack_zn_swap_runtime']:
  shutil.copy2(REPO/'common/sam/platform'/(n+'.cc'),p/(n+'.cc'))
 shutil.copy2(REPO/'common/sam_lingsheng/zn_swap_run.cc',p/'zn_swap_run.cc')
 shutil.copy2(ROOT.parent/'chi8192-production-20261109/build-v31/sam_product_mpi_main.cc',p/'sam_product_mpi_main.cc')
 f=p/'scalapack_zn_partial_factorization.cc';t='#include "checked_compare.h"\n'+f.read_text()
 marker='  auto adaptive=sector_parallel::Dispatch(session,inputs,config,workspace_limit,swap_layout);'
 hook='''  if(config.dmax==8192&&inputs.size()==7&&std::min(inputs[0].shape[0],inputs[0].shape[1])>=140000){
    if(const char* file=std::getenv("SAM_ZN_CHECKED_BENCH")){
      checked_compare::Compare(session,inputs,config,workspace_limit,file,7,swap_layout);
      MPI_Finalize();std::exit(0); // Explicit benchmark only: no full-trajectory claim.
    }
  }
'''
 assert marker in t;f.write_text(t.replace(marker,hook+marker),encoding='utf-8',newline='\n')
 save(p/'source-manifest.json',{str(f.relative_to(p)).replace('\\','/'):sha(f) for f in sorted(p.rglob('*')) if f.is_file() and f.suffix in ['.cc','.h','.inc']})
 (p/'build_profile.py').write_text(REUSE if big else REPAIR_MAIN.replace('COMMIT_VALUE',COMMIT),encoding='utf-8',newline='\n')
 nodes=192 if big else 7;grid=[48,64] if big else [8,14]
 req=dict(mode='paired-real8192' if big else 'paired-full-7x4-chi512',job_name='sam-checked-'+name,nodes=nodes,ranks=nodes*16,ranks_per_node=16,grid=grid,memory_gib_per_node=441,threads=16,cores_per_node=256,per_node_required_bytes=421175230464,purpose='One-shot checked partial versus unchanged PR32 numerical acceptance; no new production submission')
 save(p/'run-request.json',req)
 inp=json.loads(((PROD if big else OLD)/'input.json').read_text());inp['numerics']['chi_max']=8192 if big else 512;save(p/'input.json',inp)
 c=json.loads((PROD/'config-template.json').read_text());c.update(grid=grid,rank_order=list(range(nodes*16)),program_path=REMOTE+'/'+name+'/program.json',output_root=REMOTE+'/'+name+'/output',source_commit=COMMIT,source_sha256=sha(p/'source-manifest.json'))
 save(p/'config-template.json',c)
 configure=(OLD/'configure_run.py').read_text().replace("['legacy','layout','boundary']","['legacy','checked','relaxed']")
 (p/'configure_run.py').write_text(configure,encoding='utf-8',newline='\n')
 t=(OLD/'job.dsub.template').read_text();t=t[:t.index('for policy in legacy layout; do')]
 t=t.replace('-x SAM_ZN_SPLIT_DIRECT','-x SAM_ZN_SVD_CUTOFF_MILLI -x SAM_ZN_SVD_CHECKED_NO_FALLBACK -x SAM_ZN_CHECKED_BENCH -x SAM_ZN_SPLIT_DIRECT')
 t=t.replace('export SAM_ZN_SPLIT_DIRECT=0 SAM_ZN_FUSE_SWAP_SVD=0 SAM_ZN_SVD_BOUNDARY_REFINE=0','export SAM_ZN_SPLIT_DIRECT=0 SAM_ZN_FUSE_SWAP_SVD=1 SAM_ZN_SVD_BOUNDARY_REFINE=0\nexport SAM_ZN_SVD_CUTOFF_MILLI=0 SAM_ZN_SVD_CHECKED_NO_FALLBACK=0 SAM_ZN_CHECKED_BENCH=')
 if big:
  t=t.replace('export SAM_ZN_SVD_EARLY_EXIT=0','export SAM_ZN_SVD_EARLY_EXIT=1')
  t+='''export SAM_ZN_CHECKED_BENCH="$ROOT/profile-result.json"
python3 measure_launch.py profile-launch.time "${MPI[@]}" "$binary" zn-swap-run --config "$ROOT/config.json" > profile.stdout 2> profile.stderr
'''
 else:
  t+='''for policy in legacy relaxed; do
  export SAM_ZN_SVD_CHECKED_NO_FALLBACK=0 SAM_ZN_SVD_CUTOFF_MILLI=0
  if [[ "$policy" == relaxed ]]; then export SAM_ZN_SVD_CHECKED_NO_FALLBACK=1 SAM_ZN_SVD_CUTOFF_MILLI=1; fi
  python3 measure_launch.py "profile-$policy.time" "${MPI[@]}" "$binary" zn-swap-run --config "$ROOT/config-$policy.json" > "profile-$policy.stdout" 2> "profile-$policy.stderr"
done
'''
 (p/'job.dsub.template').write_text(t,encoding='utf-8',newline='\n')
 for f in p.glob('*.py'):compile(f.read_text(),str(f),'exec')
 assert len(COMMIT)==40 and all(x in '0123456789abcdef' for x in COMMIT)
 assert req['per_node_required_bytes']==req['ranks_per_node']*(c['total_budget_bytes']+c['input_metadata_budget_bytes']+c['callback_budget_bytes']+(16<<20))+(32<<30)
 files=sorted(f for f in p.rglob('*') if f.is_file())
 (p/'payload-files.sha256').write_text(''.join(sha(f)+'  '+f.relative_to(p).as_posix()+'\n' for f in files),encoding='utf-8',newline='\n')
 with tarfile.open(ROOT/(name+'.tar'),'w') as tf:
  for f in sorted(p.rglob('*')):
   if f.is_file():tf.add(f,arcname=f.relative_to(p).as_posix())
 print(name,len(files),'files',nodes,'nodes')
if __name__=='__main__':
 prepare('trajectory-7x4-chi512-v5',reuse=True)
