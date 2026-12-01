import hashlib,json,pathlib,shutil,tarfile
ROOT=pathlib.Path(__file__).resolve().parent
REPO=pathlib.Path('E:/灵晟/SAM-z7-adaptive-effort-20261109')
PREV=ROOT.parent/'kernel-optimization-20261109'
OLD=ROOT.parent/'svd-opt-20261107'
REMOTE='/home/share/zhoujingren/sam-z7-tfim-20261104/adaptive-effort-20261109'

BUILD='''import hashlib,json,pathlib,socket,subprocess
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
b=p.parent.parent/'svd-opt-20261107/product-build-v15';r=json.loads((b/'build-receipt.json').read_text())
def sha(x):return hashlib.sha256(pathlib.Path(x).read_bytes()).hexdigest()
assert sha(b/'sam.out')==r['binary_sha256']
for n,h in r['source']['files'].items():assert sha(b/n)==h,n
cwd='/home/share/zhoujingren/sam-z7-tfim-20261104/baseline-build-shanghanshu/source/build/circuit-source'
subprocess.run(['mpicxx','-std=c++17','-O2','-Wall','-Wextra','-Wpedantic','-Werror','-I'+str(p/'include'),'-I'+str(b/'include'),str(p/'effort_policy_test.cc'),'-o',str(p/'policy-test.out')],check=True)
subprocess.run([str(p/'policy-test.out')],check=True)
compiled={};replacements={}
for key,src in SOURCES:
 c=r['compile'][key][:];c[1:1]=['-I'+str(p/'include'),'-I'+str(p),'-I'+str(b/'include'),'-g']
 target=p/(key+'.o');c[c.index('-c')+1]=str(p/src);c[c.index('-o')+1]=str(target)
 subprocess.run(c,cwd=cwd,check=True);compiled[key]=c;replacements[key+'.o']=str(target)
link=[replacements.get(pathlib.Path(x).name,x) for x in r['link']];link[link.index('-o')+1]=str(p/'bench.out');subprocess.run(link,cwd=cwd,check=True)
(p/'build-receipt.json').write_text(json.dumps(dict(host=socket.gethostname(),base_binary_sha256=r['binary_sha256'],binary_sha256=sha(p/'bench.out'),compile=compiled,link=link,source_sha256={str(f.relative_to(p)):sha(f) for f in p.rglob('*') if f.suffix in ['.cc','.h','.inc']}),indent=2)+'\\n')
'''

def prepare(name,mode,nodes,grid,reuse=None):
 p=ROOT/name;p.mkdir(exist_ok=False)
 template=PREV/('retry-t16-v2' if mode=='real1024' else 'trajectory-new-v2')
 for n in ['control.py','binding.py','verify_libraries.py','probe_binding_mpi.py','measure_launch.py','frozen-ldd.txt','check_memory.py']:
  shutil.copy2(template/n,p/n)
 shutil.copytree(PREV/'trajectory-new-v2/include',p/'include')
 # Exact current tracked headers, including previous merge/moment improvements.
 for f in (p/'include').rglob('*'):
  source=REPO/'common/sam'/f.relative_to(p/'include')
  if f.is_file() and source.is_file():shutil.copy2(source,f)
 (p/'include/local').mkdir(exist_ok=True)
 for n in ['zn_partial_effort.h','zn_prefix_truncation.h','zn_truncation.h']:
  shutil.copy2(REPO/'common/sam/local'/n,p/'include/local'/n)
 for n in ['effort_compare.h','effort_bench.cc','effort_policy_test.cc']:
  shutil.copy2(REPO/'circuit/tools/sam_z7_kernel_bench'/n,p/n)
 sources=[]
 for key in ['scalapack_zn_tensor','scalapack_zn_partial_factorization','scalapack_zn_moments']:
  shutil.copy2(REPO/'common/sam/platform'/(key+'.cc'),p/(key+'.cc'));sources.append((key,key+'.cc'))
 # Reuse the complete tested runtime integration, with the current tracked file.
 src=REPO/'common/sam/local/zn_swap_run.cc'
 if not src.exists():src=REPO/'common/sam/zn_swap_run.cc'
 if not src.exists():src=next(REPO.glob('common/**/zn_swap_run.cc'))
 shutil.copy2(src,p/'zn_swap_run.cc');sources.append(('zn_swap_run','zn_swap_run.cc'))
 if mode=='real1024':sources.append(('zn_main','effort_bench.cc'))
 else:
  source=(REPO/'common/sam/platform/scalapack_zn_factorization.cc').read_text()
  if mode=='real4096':
   source='#include "effort_compare.h"\n'+source
   marker='  // The adaptive norm/probe helpers operate on complete backing matrices.'
   hook='''  if(inputs.size()==7&&std::min(inputs[0].shape[0],inputs[0].shape[1])>=70000) {
    const char* file=std::getenv("SAM_ZN_EFFORT_RESULT");
    if(!file)throw std::runtime_error("missing test output path");
    effort_bench::ComparePolicies(session,inputs,config,workspace_limit,file,7);
    MPI_Finalize();std::exit(0); // Test-only: leave after this actual split comparison.
  }
'''
   assert marker in source;source=source.replace(marker,hook+marker)
  (p/'scalapack_zn_factorization.cc').write_bytes(source.encode());sources.append(('scalapack_zn_factorization','scalapack_zn_factorization.cc'))
 build=BUILD.replace('SOURCES',repr(sources))
 if reuse:
  build='''import hashlib,json,pathlib,shutil,socket
p=pathlib.Path(__file__).resolve().parent;assert socket.gethostname().split('.')[0].startswith('cn')
old=p.parent/%r;r=json.loads((old/'build-receipt.json').read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(old/'bench.out')==r['binary_sha256']
current={str(f.relative_to(p)):sha(f) for f in p.rglob('*') if f.suffix in ['.cc','.h','.inc']}
assert current==r['source_sha256'],'reused binary must match every current source byte'
shutil.copy2(old/'bench.out',p/'bench.out')
r['reused_binary_from']=str(old);r['reuse_verified_on']=socket.gethostname()
(p/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\\n')
print('PASS exact source and binary reuse',r['binary_sha256'])
'''%reuse
 (p/'build_profile.py').write_bytes(build.encode())
 req=dict(mode=mode,job_name='sam-effort-'+name,nodes=nodes,ranks=nodes*16,ranks_per_node=16,
  grid=grid,memory_gib_per_node=320,threads=16,cores_per_node=256,
  purpose='Preserve numerical acceptance; compare old/early/compact/combined once on identical input and allocation')
 (p/'run-request.json').write_bytes((json.dumps(req,indent=2)+'\n').encode())
 t=(template/'job.dsub.template').read_text()
 if mode=='real1024':
  t=t.replace('capture-v2/real-blocks','capture-all-v5/real-blocks').replace('"$ROOT/profile-result.json" 16','"$ROOT/profile-result.json"')
 else:
  shutil.copy2(template/'configure_run.py',p/'configure_run.py')
  inp=OLD/'sector-groups-real4096-63n-v1-20261108/input.json' if mode=='real4096' else template/'input.json'
  shutil.copy2(inp,p/'input.json')
  config_source=OLD/'sector-groups-real4096-63n-v1-20261108/config-template.json' if mode=='real4096' else template/'config-template.json'
  config=json.loads(config_source.read_text())
  config['grid']=grid;config['rank_order']=list(range(nodes*16));config['program_path']=REMOTE+'/'+name+'/program.json';config['output_root']=REMOTE+'/'+name+'/output'
  config['frame_elements']=16384 if nodes>32 else 65536
  spec=json.loads((p/'input.json').read_text())
  callback_needed=(1<<20)+((1<<spec['grid']['rows'])+1)*spec['numerics']['chi_max']*256+spec['grid']['rows']*16384
  assert config['callback_budget_bytes']>=callback_needed,'callback spectrum admission'
  assert config['frame_elements']*nodes*16*32<2**31,'LP64 transport admission'
  config['source_commit']='a250c018d1277379d40764d8a2d6fdd4b74455b2'
  config['source_sha256']=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(p.rglob('*')) if f.is_file() and f.suffix in ['.cc','.h','.inc'])).hexdigest()
  (p/'config-template.json').write_bytes((json.dumps(config,indent=2)+'\n').encode())
  # Prefix generation is identical to the previous implementation, before interception.
  t=t.replace('export SAM_ZN_SECTOR_GROUPS=7','export SAM_ZN_SVD_EARLY_EXIT=0 SAM_ZN_SVD_COMPACT_WIDTH=0\nexport SAM_ZN_EFFORT_RESULT="$ROOT/profile-result.json"\nexport SAM_ZN_SECTOR_GROUPS=7')
  t=t.replace('-x SAM_ZN_SECTOR_GROUPS','-x SAM_ZN_SVD_EARLY_EXIT -x SAM_ZN_SVD_COMPACT_WIDTH -x SAM_ZN_EFFORT_RESULT -x SAM_ZN_SECTOR_GROUPS')
  if mode in ['trajectory-pair','trajectory-early']:
   configure=(p/'configure_run.py').read_text()+'''
for label in ['legacy','combined','early_only']:
 c=dict(config);c['output_root']=str(root/('output-'+label))
 (root/('config-'+label+'.json')).write_text(json.dumps(c,indent=2)+'\\n')
'''
   (p/'configure_run.py').write_bytes(configure.encode())
   old='python3 measure_launch.py profile-launch.time "${MPI[@]}" "$binary" zn-swap-run --config "$ROOT/config.json" > profile.stdout 2> profile.stderr'
   new='''for policy in legacy combined; do
  if [[ "$policy" == legacy ]]; then
    export SAM_ZN_SVD_EARLY_EXIT=0 SAM_ZN_SVD_COMPACT_WIDTH=0
  elif [[ "$policy" == early_only ]]; then
    export SAM_ZN_SVD_EARLY_EXIT=1 SAM_ZN_SVD_COMPACT_WIDTH=0
  else
    export SAM_ZN_SVD_EARLY_EXIT=1 SAM_ZN_SVD_COMPACT_WIDTH=1
  fi
  python3 measure_launch.py "profile-$policy.time" "${MPI[@]}" "$binary" zn-swap-run --config "$ROOT/config-$policy.json" > "profile-$policy.stdout" 2> "profile-$policy.stderr"
done
'''
   assert old in t;t=t.replace(old,new)
   if mode=='trajectory-early':t=t.replace('for policy in legacy combined; do','for policy in early_only; do')
 (p/'job.dsub.template').write_bytes(t.encode())
 files=sorted(f for f in p.rglob('*') if f.is_file())
 (p/'payload-files.sha256').write_bytes(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(p).as_posix()+'\n' for f in files).encode())
 with tarfile.open(ROOT/(name+'.tar'),'w') as tf:
  for f in sorted(p.rglob('*')):
   if f.is_file():tf.add(f,arcname=f.relative_to(p).as_posix())
 print(name,'files',len(files),'nodes',nodes)

if __name__=='__main__':
 prepare('real1024-v1','real1024',16,[16,16])
 prepare('real4096-v1','real4096',98,[28,56])
