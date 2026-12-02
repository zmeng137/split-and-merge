"""Independent commands with optional deadlines and retained failure evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def contains_text(path, text):
    wanted = text.encode()
    tail = b''
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(64 << 10), b''):
            data = tail + data
            if wanted in data:
                return True
            tail = data[-len(wanted):]
    return False


def run_step(root, name, argv, timeout, *, refusal_text=None, env=None, cwd=None,
             startup_timeout=None, startup_probe=None):
    """Run once; timeout=None waits for completion without an automatic deadline."""
    if re.fullmatch('[a-z0-9][a-z0-9_-]*', name) is None or (timeout is not None and timeout <= 0):
        raise ValueError('invalid step name or timeout')
    if (startup_timeout is None) != (startup_probe is None) or (startup_timeout is not None and startup_timeout <= 0):
        raise ValueError('startup deadline requires a probe and positive timeout')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    receipt, log = root / (name + '.json'), root / (name + '.log')
    result = {'schema': 'sam.lingsheng-validation-step.v1', 'name': name,
              'argv': [str(arg) for arg in argv], 'timeout_seconds': timeout,
              'status': 'running', 'exit_code': None, 'wall_seconds': None}
    if startup_probe is not None:
        result.update(startup_timeout_seconds=startup_timeout, rank_entry_complete=False)
    write_new(receipt, result)
    begin = time.monotonic()
    with log.open('xb') as output:
        try:
            process = subprocess.Popen(result['argv'], stdout=output, stderr=subprocess.STDOUT,
                                       env=env, cwd=cwd, start_new_session=True)
            try:
                if startup_probe is not None:
                    while True:
                        elapsed = time.monotonic() - begin
                        if not result['rank_entry_complete']:
                            result['rank_entry_complete'] = bool(startup_probe())
                        if process.poll() is not None:
                            break
                        if timeout is not None and elapsed >= timeout:
                            raise subprocess.TimeoutExpired(result['argv'], timeout)
                        if not result['rank_entry_complete'] and elapsed >= startup_timeout:
                            result['status'] = 'startup_timed_out'
                            raise subprocess.TimeoutExpired(result['argv'], startup_timeout)
                        if result['rank_entry_complete']:
                            # Stop metadata polling once all guards have passed.
                            remaining = None if timeout is None else max(.001, timeout-elapsed)
                            process.wait(timeout=remaining)
                            break
                        time.sleep(min(.5, max(.01, startup_timeout-elapsed)))
                result['exit_code'] = process.wait(timeout=timeout if startup_probe is None else None)
                result['status'] = 'passed' if process.returncode == 0 else 'failed'
                if result['status'] == 'passed' and startup_probe is not None and not result['rank_entry_complete']:
                    result['status'] = 'startup_incomplete'
            except subprocess.TimeoutExpired:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=5)
                result['exit_code'] = process.returncode
                if result['status'] != 'startup_timed_out': result['status'] = 'timed_out'
            except (ValueError, OSError) as error:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
                result.update(status='startup_observation_failed', error=str(error), exit_code=process.returncode)
        except OSError as error:
            result['status'] = 'launch_failed'
            result['error'] = str(error)
        except subprocess.TimeoutExpired as error:
            # Even a process that cannot be reaped after KILL must leave a final
            # diagnostic. Scheduler resource release is not inferred here.
            result['status'] = 'termination_unverified'
            result['error'] = str(error)
        output.flush()
    result['wall_seconds'] = time.monotonic() - begin
    if refusal_text is not None:
        if result['status'] == 'failed' and contains_text(log, refusal_text):
            result['status'] = 'expected_refusal'
        elif result['status'] == 'passed':
            result['status'] = 'missing_expected_refusal'
    final = Path(str(receipt) + '.final')
    write_new(final, result)
    os.replace(final, receipt)
    return result
