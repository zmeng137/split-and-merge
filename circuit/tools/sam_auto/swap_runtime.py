"""Launch one native swap process and publish explicit completion or failure."""
import os
from pathlib import Path
import subprocess
import time
from .io import read_json, require, write_json
from .swap_backend import build_swap_mpi_launch


def run_swap(attempt, *, process_runner=subprocess.run):
    from .swap_backend import verify_direct_attempt
    from .swap import validate_publication
    attempt=Path(attempt).resolve()
    # Run-once applies even to failed identity/allocation preparation.
    write_json(attempt/'run-started.json',dict(job_id=os.environ.get('CCS_JOB_ID'),status='run_started'))
    result=dict(schema='sam.auto-result.v1',status='failed',phase='identity',memory_status='NOT_VERIFIED')
    try:
        package,receipt,resources=verify_direct_attempt(attempt)
        result['phase']='environment'
        require(not os.environ.get('SAM_SWAP_ENVIRONMENT_ERROR'),
                'site environment setup failed: '+os.environ.get('SAM_SWAP_ENVIRONMENT_ERROR',''))
        result['phase']='allocation'
        argv,env=build_swap_mpi_launch(package,attempt,read_json(attempt/'scheduler-request.json'),dict(os.environ))
        require(not (attempt/'profile').exists(),'profile directory must be fresh')
        (attempt/'profile').mkdir()
        for name in ('placement','live'):
            (attempt/name).mkdir()
        write_json(attempt/'mpi-command.json',dict(argv=argv,mapping_status='RANK_ENTRY_ENFORCES_PERMITTED_NUMA_AFFINITY',
            placement_root=str(attempt/'placement'),live_root=str(attempt/'live'),
            live_scope='one local-rank-zero observer per node; boundary driven; no library-internal samples'))
        result['phase']='sam'
        started=time.monotonic()
        with (attempt/'sam.log').open('xb') as log:
            process=process_runner(argv,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=attempt,check=False)
        result.update(returncode=process.returncode,sam_launch_wall_seconds=time.monotonic()-started)
        require(process.returncode==0,'SAM MPI process failed with exit '+str(process.returncode))
        result['phase']='publication'
        result.update(validate_publication(package.binary,attempt,receipt,resources))
        result.update(status='completed',phase='completed',profiler_status='BOUNDARY_OBSERVER_ENABLED_NOT_COMPLETENESS_VERIFIED',
                      profile_root=str(attempt/'profile'),native_summary=str(attempt/'result/summary.json'),
                      operations_path=str(attempt/'result/operations.jsonl'))
    except Exception as error:
        result['error']=str(error)
    # Publication errors propagate, never turn into a successful return value.
    write_json(attempt/'result.json',result)
    return 0 if result['status']=='completed' else 1
