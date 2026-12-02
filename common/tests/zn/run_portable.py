"""Compile and run the existing independent Z7 basis/gate and layout checks."""
import argparse, json, os, pathlib, subprocess

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cxx',default='g++')
    parser.add_argument('--build-dir',type=pathlib.Path,required=True)
    args=parser.parse_args()
    root=pathlib.Path(__file__).resolve().parents[3]
    build=args.build_dir.resolve(); build.mkdir(parents=True,exist_ok=False)
    records=[]
    for source,sources in [
        ('zn_column_basis_test.cc',['zn_column_basis.cc']),
        ('zn_tensor_layout_test.cc',['zn_column_basis.cc','zn_tensor_layout.cc']),
        ('zn_prefix_truncation_test.cc',[]),
    ]:
        name=source[:-3]
        exe=build/(name+('.exe' if os.name=='nt' else ''))
        command=[args.cxx,'-std=c++17','-O2','-Wall','-Wextra','-Wpedantic','-Werror',
                 '-I'+str(root/'common/sam'), str(pathlib.Path(__file__).parent/source),
                 *[str(root/'common/sam/symmetry'/s) for s in sources],'-o',exe.name]
        subprocess.run(command,check=True,cwd=build)
        result=subprocess.run([str(exe)],check=True,capture_output=True,text=True)
        print(result.stdout.strip())
        records.append({'test':name,'command':command,'stdout':result.stdout,'stderr':result.stderr,'exit_code':result.returncode})
    (build/'results.json').write_text(json.dumps({'status':'PASS','tests':records},indent=2)+'\n')

if __name__=='__main__': main()
