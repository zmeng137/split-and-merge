"""Bounded public JSON input for an independent saved-MPS submission."""
import argparse
import copy
import json
import math
from pathlib import Path
import re

from .suite import require

LIMIT = 16 << 20
UINT64_MAX = (1 << 64) - 1


def keys(value, allowed, required, name):
    require(type(value) is dict, name + ' must be an object')
    require(not (set(value) - set(allowed)), name + ' contains unknown fields')
    require(set(required) <= set(value), name + ' is missing required fields')


def integer(value, lower, upper, name):
    require(type(value) is int and lower <= value <= upper, name + ' is outside its integer range')
    return value


def read_document(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(LIMIT + 1)
    require(len(raw) <= LIMIT, 'params JSON exceeds 16 MiB')

    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result

    def finite(text):
        value = float(text)
        require(math.isfinite(value), 'nonfinite JSON number')
        return value

    def constant(text):
        raise ValueError('nonfinite JSON constant: ' + text)

    try:
        value = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique,
                           parse_float=finite, parse_constant=constant)
    except RecursionError as error:
        raise ValueError('params JSON nesting exceeds parser limit') from error
    require(type(value) is dict, 'params JSON root must be an object')
    return value, raw


def validate_request(value, checkpoint_sites=None):
    """Validate the existing kernel contract without reordering physical input."""
    keys(value, ('schema', 'site_ids', 'queries', 'shots', 'seed', 'repeats',
                 'modes', 'batch_size', 'result_storage'),
         ('schema', 'site_ids', 'queries', 'shots'), 'request')
    require(value['schema'] == 'sam.saved_mps_benchmark.request.v1', 'unsupported request schema')
    sites = value['site_ids']
    require(type(sites) is list and sites and len(sites) <= 1000000 and
            all(type(s) is int and 0 <= s <= UINT64_MAX for s in sites) and
            sites == sorted(set(sites)), 'invalid site_ids order or identity')
    if checkpoint_sites is not None:
        require(sites == checkpoint_sites, 'request site_ids differ from checkpoint')
    site_set = set(sites)
    shots = integer(value['shots'], 0, 1000000, 'shots')
    require(not shots or 'seed' in value, 'positive shots require seed')
    integer(value.get('seed', 0), 0, UINT64_MAX, 'seed')
    integer(value.get('repeats', 1), 1, 4, 'repeats')
    integer(value.get('batch_size', 0), 0, UINT64_MAX, 'batch_size')
    modes = value.get('modes', ['parallel'])
    require(type(modes) is list and 1 <= len(modes) <= 3 and
            all(type(m) is str and m in ('single', 'batch', 'parallel') for m in modes) and
            len(set(modes)) == len(modes), 'invalid or duplicate modes')
    require(value.get('result_storage', 'shared-rank0') in ('shared-rank0', 'per-rank'),
            'invalid result_storage')
    queries = value['queries']
    require(type(queries) is list and 0 < len(queries) <= 1000000, 'query count outside bound')
    for query in queries:
        require(type(query) is dict, 'query must be an object')
        kind = query.get('kind')
        require(kind in ('amplitude', 'expectation'), 'invalid query kind')
        payload = 'bitstring' if kind == 'amplitude' else 'operators'
        keys(query, ('kind', payload, 'label', 'connected'), ('kind', payload), 'query')
        if 'connected' in query:
            require(type(query['connected']) is bool, 'connected must be a boolean')
            require(kind == 'expectation' and type(query.get('operators')) is list and
                    len(query['operators']) == 2, 'connected requires exactly two operators')
        if 'label' in query:
            require(type(query['label']) is str, 'query label must be a string')
        if kind == 'amplitude':
            bits = query['bitstring']
            require(type(bits) is str and len(bits) == len(sites) and set(bits) <= {'0', '1'},
                    'invalid amplitude bitstring')
        else:
            ops = query['operators']
            require(type(ops) is list and len(ops) <= 2, 'operator list exceeds bound')
            for op in ops:
                require(type(op) is list and len(op) == 2 and type(op[0]) is int and
                        op[0] in site_set and type(op[1]) is str and op[1] in ('Sx', 'Sy', 'Sz'),
                        'invalid operator or site')
    require(queries[0]['kind'] == 'expectation' and queries[0]['operators'] == [],
            'first query must be NORM (expectation with empty operators)')
    result = copy.deepcopy(value)
    for key, default in dict(repeats=1, modes=['parallel'], batch_size=0,
                             result_storage='shared-rank0', seed=0).items():
        result.setdefault(key, default)
    return result


def absolute(value, name):
    require(type(value) is str and value and '\x00' not in value and Path(value).is_absolute(),
            name + ' must be an absolute path')
    return Path(value).resolve()


def load_params(path):
    doc, raw = read_document(path)
    keys(doc, ('schema', 'source_attempt', 'request', 'deployment'),
         ('schema', 'source_attempt', 'request', 'deployment'), 'measurement job')
    require(doc['schema'] == 'sam.measurement.job.v1', 'unsupported measurement job schema')
    request = validate_request(doc['request'])
    dep = doc['deployment']
    defaults = dict(account='common', job_name='sam-measure-bench', min_available_gib=420,
                    memory_wait_seconds=None, memory_poll_seconds=60, exclude_nodes='',
                    resource_plan=None, integrity_index=None, expected_sites=None, expected_layers=None)
    keys(dep, ('state', 'legacy_package', 'queue', *defaults),
         ('state', 'legacy_package', 'queue'), 'deployment')
    options = dict(defaults, **dep)
    for key in ('state', 'legacy_package'):
        options[key] = absolute(options[key], 'deployment.' + key)
    for key in ('resource_plan', 'integrity_index'):
        if options[key] is not None:
            options[key] = absolute(options[key], 'deployment.' + key)
    for key in ('queue', 'account'):
        pattern = r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}' if key == 'queue' else r'[A-Za-z0-9][A-Za-z0-9_.-]*'
        require(type(options[key]) is str and re.fullmatch(pattern, options[key]),
                'invalid deployment.' + key)
    require(type(options['job_name']) is str and
            re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', options['job_name']), 'invalid job_name')
    integer(options['min_available_gib'], 1, UINT64_MAX, 'min_available_gib')
    integer(options['memory_poll_seconds'], 30, 3600, 'memory_poll_seconds')
    for key in ('memory_wait_seconds', 'expected_layers'):
        if options[key] is not None:
            integer(options[key], 0, UINT64_MAX, key)
    if options['expected_sites'] is not None:
        integer(options['expected_sites'], 1, 1000000, 'expected_sites')
    require(type(options['exclude_nodes']) is str, 'exclude_nodes must be a string')
    source = absolute(doc['source_attempt'], 'source_attempt')
    require(options['state'] != source and source not in options['state'].parents,
            'measurement state must be outside the read-only source attempt')
    return argparse.Namespace(**options, source_attempt=source, request=request,
        shots=request['shots'], batch_size=request['batch_size'],
        params_document=doc, params_bytes=raw)
