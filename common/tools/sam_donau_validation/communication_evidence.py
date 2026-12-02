"""Read-only UCX evidence, collected once per allocated host before MPI exec."""
import json
import os
from pathlib import Path
import re
import subprocess
import time

MAX_OUTPUT = 1 << 20


def selected_environment(environment):
    exact = {'OPAL_PREFIX', 'PATH', 'LD_LIBRARY_PATH', 'CCS_JOB_ID',
             'OMP_NUM_THREADS', 'OMP_PROC_BIND', 'OMP_PLACES', 'OMP_DYNAMIC'}
    prefixes = ('UCX_', 'OMPI_MCA_pml', 'OMPI_MCA_btl', 'OMPI_MCA_coll',
                'OMPI_MCA_routed', 'OMPI_MCA_pmix', 'OMPI_MCA_mpi_')
    return {key: str(value) for key, value in sorted(environment.items())
            if key in exact or key.startswith(prefixes)}


def text(value):
    return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else (value or '')


def capture_node(attempt, environment, host, *, runner=subprocess.run):
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', host) is None:
        raise ValueError('invalid diagnostic hostname')
    directory = Path(attempt)/'communication'
    directory.mkdir(parents=True, exist_ok=True)
    prefix = environment.get('OPAL_PREFIX', '')
    tool = Path(prefix).parent/'hucx/bin/ucx_info' if prefix else None
    result = dict(schema='sam.communication-evidence.v1', host=host,
                  job_id=environment.get('CCS_JOB_ID'), pid=os.getpid(),
                  captured_at=time.time(), environment=selected_environment(environment),
                  tool=str(tool) if tool else None, commands={}, status='tool_unavailable',
                  scope='allocated-host pre-exec environment and installed UCX; not a packet trace')
    if tool is not None and tool.is_file() and os.access(tool, os.X_OK):
        for label, flag in [('version', '-v'), ('config', '-cf'), ('devices', '-d')]:
            command = [str(tool), flag]
            begin = time.monotonic()
            try:
                completed = runner(command, env=dict(environment), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                   errors='replace', timeout=10, check=False)
                output = text(completed.stdout)
                facts = dict(status='passed' if completed.returncode == 0 else 'failed',
                             exit_code=completed.returncode)
            except subprocess.TimeoutExpired as error:
                output = text(error.output)
                facts = dict(status='timed_out', exit_code=None)
            except OSError as error:
                output = str(error)
                facts = dict(status='unavailable', exit_code=None)
            raw = output.encode('utf-8')
            log = directory/(host+'-'+label+'.log')
            with log.open('xb') as stream:
                stream.write(raw[:MAX_OUTPUT])
            facts.update(argv=command, timeout_seconds=10, wall_seconds=time.monotonic()-begin,
                         log=log.name, truncated=len(raw)>MAX_OUTPUT)
            result['commands'][label] = facts
        result['status'] = ('captured' if all(x['status']=='passed' for x in result['commands'].values())
                            else 'partial')
    with (directory/(host+'.json')).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return result
