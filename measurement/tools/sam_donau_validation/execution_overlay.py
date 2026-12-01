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


def run_step(root, name, argv, timeout, *, refusal_text=None, env=None, cwd=None):
    """Run once; timeout=None waits for completion without an automatic deadline."""
    if re.fullmatch('[a-z0-9][a-z0-9_-]*', name) is None or (timeout is not None and timeout <= 0):
        raise ValueError('invalid step name or timeout')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    receipt, log = root / (name + '.json'), root / (name + '.log')
    result = {'schema': 'sam.lingsheng-validation-step.v1', 'name': name,
              'argv': [str(arg) for arg in argv], 'timeout_seconds': timeout,
              'status': 'running', 'exit_code': None, 'wall_seconds': None}
    write_new(receipt, result)
    begin = time.monotonic()
    with log.open('xb') as output:
        try:
            process = subprocess.Popen(result['argv'], stdout=output, stderr=subprocess.STDOUT,
                                       env=env, cwd=cwd, start_new_session=True)
            try:
                result['exit_code'] = process.wait(timeout=timeout)
                result['status'] = 'passed' if process.returncode == 0 else 'failed'
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=5)
                result['exit_code'] = process.returncode
                result['status'] = 'timed_out'
        except OSError as error:
            result['status'] = 'launch_failed'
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
