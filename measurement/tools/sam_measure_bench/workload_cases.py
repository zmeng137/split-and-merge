"""Resolve immutable workload contracts; all cases share one replay runtime."""
import json
from pathlib import Path
import re


def workload_request(base, case=None):
    base=Path(base).resolve()
    config=json.loads((base/'cases/measurement-replay.json').read_text(encoding='utf-8'))
    cases=config.get('cases')
    if cases is None:
        if case not in (None,'default'):
            raise ValueError('this package has no named workload cases')
        name='default'
        reference=config.get('request_file','cases/v10-request.json')
    else:
        name=config.get('default_case') if case is None else case
        if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,47}',name) or name not in cases:
            raise ValueError('unknown workload case: '+str(name))
        reference=cases[name]['request_file']
    if not isinstance(reference,str):
        raise ValueError('invalid workload request path')
    relative=Path(reference)
    path=base/relative
    if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or not path.resolve().is_relative_to(base):
        raise ValueError('unsafe workload request path')
    request=json.loads(path.read_text(encoding='utf-8'))
    return name,request


def request_arguments(request):
    """Forward frozen selections through campaign's existing validated builder."""
    def components(key,pairs=False):
        value=request.get(key)
        if value is None:return None
        return ','.join(':'.join(pair) if pairs else pair for pair in value)
    return dict(shots=request['shots'],batch_size=request.get('batch_size',0),
        query_preset=request.get('query_preset','legacy-v82'),
        vev_sites=None if 'vev_sites' not in request else ','.join(map(str,request['vev_sites'])),
        correlator_pairs=None if 'correlator_pairs' not in request else ','.join(':'.join(map(str,pair)) for pair in request['correlator_pairs']),
        vev_components=components('vev_components'),
        correlator_components=components('correlator_components',True),
        include_amplitudes=request.get('amplitude_entries',4)!=0)
