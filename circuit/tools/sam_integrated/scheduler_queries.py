"""Bounded read-only Donau queries shared by planning and memory admission."""
import re
import subprocess
import time


class TemporaryQueryError(ValueError):
    retryable = True


class EmptyQueueReply(TemporaryQueryError):
    """Known dinfo header without membership rows."""


class MissingQueueReply(TemporaryQueryError):
    """Queue detail confirms identity, but membership is not currently observable."""


class QueryFailed(RuntimeError):
    """Permanent/unknown query errors must escape per-node parse rejection."""


def query_name(argv):
    if list(argv) == ['dnode', '--all', '--long']:
        return 'dnode-all-long'
    if list(argv) == ['dinfo', '-q']:
        return 'dinfo'
    if (len(argv) == 3 and argv[0] in ('dqueue', 'dnode') and argv[1] == '-l'
            and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', argv[2]) and '..' not in argv[2]):
        return argv[0] + '-' + argv[2]
    raise ValueError('unsupported read-only scheduler query')


def query(argv, timeout=15):
    query_name(argv)
    process = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, check=False)
    return dict(argv=list(argv), returncode=process.returncode, stdout=process.stdout,
        stderr=process.stderr, observed_at=time.time())


def check_reply(record):
    raw, stderr, rc = record['stdout'], record['stderr'], record['returncode']
    if len(raw) + len(stderr) > 16 << 20:
        raise QueryFailed('scheduler response exceeds 16 MiB')
    combined = (raw + '\n' + stderr).strip().lower()
    # An explicit access/configuration error never becomes an infinite wait.
    if any(s in combined for s in ('permission denied', 'not authorized', 'authentication failed',
                                  'command not found', 'invalid option', 'unknown option')):
        raise QueryFailed('scheduler query failed: ' + combined[-4000:])
    if re.search(r'(?m)^\s*(?:message\s+)?query limited\s*$', combined):
        raise TemporaryQueryError('scheduler query limited')
    if rc:
        raise QueryFailed('scheduler query failed (exit %s): %s' % (rc, combined[-4000:]))
    if (record['argv'] == ['dinfo', '-q'] and
            [line.split() for line in raw.splitlines() if line.strip()] ==
            [['QUEUE', 'STATE', 'NODES', 'NODELIST']]):
        raise EmptyQueueReply('queue membership unknown: successful header-only dinfo response')
    return raw


def recorded_query(state, argv, invoke, save, *, expected_queue=None):
    name = query_name(argv)
    folder = state/'screen-queries'
    folder.mkdir(exist_ok=True)
    record = dict(argv=list(argv), stdout='', stderr='', returncode=None, observed_at=time.time())
    try:
        try:
            reply = invoke(argv)
        except (TimeoutError, subprocess.TimeoutExpired) as error:
            for field in ('stdout', 'stderr'):
                value = getattr(error, field, '') or ''
                record[field] = value.decode('utf-8', 'replace') if isinstance(value, bytes) else value
            raise TemporaryQueryError('read-only query timed out: ' + str(error)) from error
        if isinstance(reply, str):
            reply = dict(stdout=reply, stderr='', returncode=0)
        record.update(reply)
        record['argv'] = list(argv)
        result = check_reply(record)
        if list(argv) == ['dinfo', '-q'] and expected_queue is not None:
            from tools.sam_auto.discovery import parse_queue, parse_queues
            if expected_queue not in parse_queues(result):
                # Confirm the configured queue still exists before waiting. Do not
                # turn misspelled names, access failures or malformed replies into
                # infinite retries. Never infer hosts from an older snapshot.
                detail = recorded_query(state, ['dqueue', '-l', expected_queue], invoke, save)
                parse_queue(detail, expected_queue)
                record['confirmed_queue'] = expected_queue
                record['queue_confirmation_stdout'] = detail
                raise MissingQueueReply('queue membership unknown: dinfo omits %s; '
                    'dqueue identity confirmed; no nodes reserved' % expected_queue)
    except Exception as error:
        record['error'] = str(error)
        save(folder/(name+'-latest.json'), record)
        if getattr(error, 'retryable', False):
            for suffix in ('retry-first', 'retry-latest'):
                target = folder/(name+'-'+suffix+'.json')
                if suffix != 'retry-first' or not target.exists(): save(target, record)
            if isinstance(error, EmptyQueueReply):
                for suffix in ('empty-first', 'empty-latest'):
                    target = folder/('dinfo-'+suffix+'.json')
                    if suffix != 'empty-first' or not target.exists(): save(target, record)
        raise
    if argv[0] != 'dnode' or name == 'dnode-all-long':
        save(folder/(name+'-latest.json'), record)
    return result
