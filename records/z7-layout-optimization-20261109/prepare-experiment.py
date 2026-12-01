import hashlib,json,pathlib,shutil,tarfile,sys
ROOT=pathlib.Path(__file__).resolve().parent
REPO=pathlib.Path('E:/灵晟/SAM-z7-layout-opt-20261109')
PREV=ROOT.parent/'kernel-optimization-20261109'
EFFORT=ROOT.parent/'adaptive-effort-20261109'
REMOTE='/home/share/zhoujingren/sam-z7-tfim-20261104/layout-opt-20261109'
def prepare(name,bench,mode,nodes,grid):
 p=ROOT/name;p.mkdir(exist_ok=False)
 template=PREV/'merge-large-v1'
 for n in ['control.py','binding.py','verify_libraries.py','probe_binding_mpi.py','measure_launch.py','frozen-ldd.txt','check_memory.py']:
  shutil.copy2(template/n,p/n)
 shutil.copytree(EFFORT/'real1024-v1/include',p/'include')
 for f in (p/'include').rglob('*'):
  src=REPO/'common/sam'/f.relative_to(p/'include')
  if f.is_file() and src.is_file():shutil.copy2(src,f)
 for src in (REPO/'common/sam/platform').glob('zn*.inc'):
  shutil.copy2(src,p/'include/platform'/src.name)
 if bench!='trajectory':shutil.copy2(ROOT/(bench+'_bench.cc'),p/(bench+'_bench.cc'))
 for n in ['effort_compare.h','effort_policy_test.cc']:
  shutil.copy2(REPO/'circuit/tools/sam_z7_kernel_bench'/n,p/n)
 sources=[]
 for key in ['scalapack_zn_tensor','scalapack_zn_partial_factorization','scalapack_zn_factorization','scalapack_zn_moments','scalapack_zn_swap_runtime']:
  shutil.copy2(REPO/'common/sam/platform'/(key+'.cc'),p/(key+'.cc'));sources.append((key,key+'.cc'))
 if bench!='trajectory':sources.insert(0,('zn_main',bench+'_bench.cc'))
 else:
  shutil.copy2(REPO/'common/sam_lingsheng/zn_swap_run.cc',p/'zn_swap_run.cc');sources.append(('zn_swap_run','zn_swap_run.cc'))
 build=(template/'build_profile.py').read_text()
 build=build.replace("[('scalapack_zn_tensor','scalapack_zn_tensor.cc'),('zn_main','merge_bench.cc')]",repr(sources))
 build=build.replace(" c=r['compile'][key][:]", " if key not in r['compile']:\n  key=next(k for k,c in r['compile'].items() if pathlib.Path(c[c.index('-c')+1]).name==src)\n c=r['compile'][key][:]")
 marker='compiled={};replacements={}'
 unit="subprocess.run(['mpicxx','-std=c++17','-O2','-Wall','-Wextra','-Wpedantic','-Werror','-I'+str(p/'include'),'-I'+str(b/'include'),str(p/'effort_policy_test.cc'),'-o',str(p/'policy-test.out')],check=True)\nsubprocess.run([str(p/'policy-test.out')],check=True)\n"
 build=build.replace(marker,unit+marker)
 (p/'build_profile.py').write_text(build,encoding='utf-8',newline='\n')
 req=dict(mode=bench+'-'+mode,job_name='sam-layout-'+name,nodes=nodes,ranks=nodes*16,ranks_per_node=16,grid=grid,memory_gib_per_node=320,threads=16,cores_per_node=256,purpose='One-shot old/new paired numerical and runtime comparison; unchanged scientific acceptance')
 (p/'run-request.json').write_text(json.dumps(req,indent=2)+'\n',encoding='utf-8')
 t=(template/'job.dsub.template').read_text().replace('"$binary" large "$ROOT/profile-result.json" 16 28',f'"$binary" {mode} "$ROOT/profile-result.json" {grid[0]} {grid[1]}')
 if bench=='trajectory':
  old=EFFORT/'trajectory-pair-v1'
  shutil.copy2(old/'input.json',p/'input.json')
  config=json.loads((old/'config-template.json').read_text())
  config.update(grid=grid,rank_order=list(range(nodes*16)),program_path=REMOTE+'/'+name+'/program.json',output_root=REMOTE+'/'+name+'/output',frame_elements=16384)
  config['source_commit']='3b447677cebc75a13af2e2b2db4ef43c5e298844+layout-candidate'
  config['source_sha256']=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(p.rglob('*')) if f.is_file() and f.suffix in ['.cc','.h','.inc'])).hexdigest()
  (p/'config-template.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
  c=(old/'configure_run.py').read_text().replace("['legacy','combined']","['legacy','layout','boundary']")
  (p/'configure_run.py').write_text(c,encoding='utf-8',newline='\n')
  t=(old/'job.dsub.template').read_text()
  t=t[:t.index('for policy in legacy combined; do')]
  names='legacy layout' if mode=='paired' else 'boundary'
  t+='''for policy in POLICIES; do
  export SAM_ZN_SPLIT_DIRECT=1 SAM_ZN_FUSE_SWAP_SVD=1 SAM_ZN_SVD_BOUNDARY_REFINE=0
  if [[ "$policy" == legacy ]]; then
    export SAM_ZN_SPLIT_DIRECT=0 SAM_ZN_FUSE_SWAP_SVD=0
  elif [[ "$policy" == boundary ]]; then
    export SAM_ZN_SVD_BOUNDARY_REFINE=1
  fi
  python3 measure_launch.py "profile-$policy.time" "${MPI[@]}" "$binary" zn-swap-run --config "$ROOT/config-$policy.json" > "profile-$policy.stdout" 2> "profile-$policy.stderr"
done
'''.replace('POLICIES',names)
  t=t.replace('export SAM_ZN_SVD_EARLY_EXIT=0','export SAM_ZN_SPLIT_DIRECT=0 SAM_ZN_FUSE_SWAP_SVD=0 SAM_ZN_SVD_BOUNDARY_REFINE=0\nexport SAM_ZN_SVD_EARLY_EXIT=0')
  t=t.replace('-x SAM_ZN_SVD_EARLY_EXIT','-x SAM_ZN_SPLIT_DIRECT -x SAM_ZN_FUSE_SWAP_SVD -x SAM_ZN_SVD_BOUNDARY_REFINE -x SAM_ZN_SVD_EARLY_EXIT')
 (p/'job.dsub.template').write_text(t,encoding='utf-8',newline='\n')
 files=sorted(f for f in p.rglob('*') if f.is_file())
 (p/'payload-files.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(p).as_posix()+'\n' for f in files),encoding='utf-8',newline='\n')
 with tarfile.open(ROOT/(name+'.tar'),'w') as tf:
  for f in sorted(p.rglob('*')):
   if f.is_file():tf.add(f,arcname=f.relative_to(p).as_posix())
 print(name,'files',len(files),'nodes',nodes)
if __name__=='__main__':
 prepare(*[sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),[int(sys.argv[5]),int(sys.argv[6])]])
