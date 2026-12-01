"""Bounded saved-MPS requests; timing comparison is not an independent oracle."""
import argparse
import json
import math
from pathlib import Path
import statistics
import struct

def require(ok, message):
    if not ok: raise ValueError(message)

SPIN_COMPONENTS = ('Sx', 'Sy', 'Sz')
SPIN_COMPONENT_PAIRS = tuple((a,b) for a in SPIN_COMPONENTS for b in SPIN_COMPONENTS)
MAX_SITE_ID = (1 << 64) - 1
MAX_OBSERVABLE_VALUES = 1000000

def make_request(sites, shots=10000, seed=20260916, *, vev_sites=None, correlator_pairs=None,
                 vev_components=None, correlator_components=None,
                 query_preset="legacy-v82", include_amplitudes=True):
    require(sites and sites == sorted(set(sites)) and
            all(type(s) is int and 0 <= s <= MAX_SITE_ID for s in sites),
            'invalid site order')
    require(type(shots) is int and 0 <= shots <= 1000000, 'invalid shots')
    require(query_preset in ('legacy-v82','all-components','all-sites','sampling-only'), 'invalid query preset')
    require(type(include_amplitudes) is bool, 'invalid amplitude selection')
    if query_preset == 'sampling-only':
        require(shots>0, 'sampling-only requires positive shots')
        require(vev_sites is None and correlator_pairs is None and
                vev_components is None and correlator_components is None,
                'sampling-only does not accept fixed observable selections')
        # NORM is normalization evidence, not an added physical observable.
        # The benchmark reuses verified checkpoint norm; unknown norm follows
        # the established numerical path instead of assuming normalization.
        return dict(schema='sam.saved_mps_benchmark.request.v1',site_ids=sites,
                    shots=shots,seed=seed,queries=[dict(kind='expectation',operators=[],label='NORM')],
                    repeats=1,modes=['parallel'],batch_size=0,query_preset=query_preset,
                    observable_families=0,observable_values=0,normalization_entries=1,
                    amplitude_entries=0,result_storage='shared-rank0')
    require(include_amplitudes or query_preset=='all-sites',
            'amplitude selection requires all-sites or sampling-only')
    if query_preset == 'legacy-v82':
        require(vev_sites is None and correlator_pairs is None and
                vev_components is None and correlator_components is None,
                'custom selections require a non-legacy query preset')
        queries = [dict(kind='expectation', operators=[])]
        for bitstring in ('0'*len(sites), '1'*len(sites),
                          ''.join(str(i % 2) for i in range(len(sites))), '0'*len(sites)):
            queries.append(dict(kind='amplitude', bitstring=bitstring))
        selected = sorted({sites[0], sites[len(sites)//2], sites[-1]})
        for site in selected:
            for op in SPIN_COMPONENTS:
                queries.append(dict(kind='expectation', operators=[[site,op]]))
        for target in selected:
            for left,right in (('Sz','Sz'),('Sx','Sx'),('Sx','Sy'),('Sy','Sx')):
                queries.append(dict(kind='expectation', operators=[[target,right],[sites[0],left]]))
        return dict(schema='sam.saved_mps_benchmark.request.v1', site_ids=sites,
                    shots=shots, seed=seed, queries=queries, repeats=1,
                    modes=['parallel'], batch_size=0, query_preset=query_preset)
    if query_preset == 'all-sites':
        require(vev_sites is None and correlator_pairs is None,
                'all-sites selects positions from --sites')
        vev = list(SPIN_COMPONENTS if vev_components is None else vev_components)
        component_pairs = list(SPIN_COMPONENT_PAIRS if correlator_components is None else correlator_components)
        require(all(type(op) is str and op in SPIN_COMPONENTS for op in vev) and
                len(set(vev)) == len(vev), 'invalid or duplicate VEV component')
        require(all(isinstance(pair,(list,tuple)) and len(pair)==2 and
                    all(type(op) is str and op in SPIN_COMPONENTS for op in pair)
                    for pair in component_pairs), 'invalid correlator component pair')
        component_pairs = [tuple(pair) for pair in component_pairs]
        require(len(set(component_pairs)) == len(component_pairs),
                'duplicate correlator component pair')
        require(vev or component_pairs, 'no observable families requested')
        count = len(vev)*len(sites) + len(component_pairs)*len(sites)*len(sites)
        require(count <= MAX_OBSERVABLE_VALUES, 'observable request exceeds bound')
        queries = [dict(kind='expectation',operators=[],label='NORM')]
        bitstrings = (('0'*len(sites), '1'*len(sites),
                      ''.join(str(i % 2) for i in range(len(sites))), '0'*len(sites))
                      if include_amplitudes else ())
        for index,bitstring in enumerate(bitstrings):
            queries.append(dict(kind='amplitude',bitstring=bitstring,
                                label='AMPLITUDE['+str(index)+']'))
        for site in sites:
            for op in vev:
                queries.append(dict(kind='expectation',operators=[[site,op]],
                                    label=f'{op}({site})'))
        for left in sites:
            for right in sites:
                for a,b in component_pairs:
                    # Labels are mathematical order; storage is right-to-left.
                    queries.append(dict(kind='expectation',operators=[[right,b],[left,a]],
                                        label=f'{a}({left}){b}({right})'))
        return dict(schema='sam.saved_mps_benchmark.request.v1',site_ids=sites,
                    shots=shots,seed=seed,queries=queries,repeats=1,
                    modes=['parallel'],batch_size=0,vev_components=vev,
                    correlator_components=[list(pair) for pair in component_pairs],
                    observable_families=len(vev)+len(component_pairs),
                    observable_values=count,normalization_entries=1,
                    amplitude_entries=len(bitstrings),query_preset=query_preset,
                    result_storage='shared-rank0')
    require(vev_components is None and correlator_components is None,
            'component selections require --query-preset all-sites')
    selected = [sites[0]] if vev_sites is None else list(vev_sites)
    pairs = ([(sites[0], sites[-1])] if len(sites)>1 else []) if correlator_pairs is None else list(correlator_pairs)
    require(all(type(s) is int and s in sites for s in selected) and
            len(set(selected)) == len(selected), 'invalid or duplicate VEV sites')
    require(all(isinstance(pair,(list,tuple)) and len(pair)==2 and
                all(type(s) is int and s in sites for s in pair) for pair in pairs),
            'invalid correlator pair')
    pairs = [tuple(pair) for pair in pairs]
    require(len(set(pairs)) == len(pairs), 'duplicate correlator pair')
    require(selected or pairs, 'no observable positions requested')
    # Entry zero is normalization metadata, reused from bound checkpoint evidence.
    queries = [dict(kind='expectation', operators=[])]
    for site in selected:
        for op in SPIN_COMPONENTS:
            queries.append(dict(kind='expectation', operators=[[site,op]]))
    for left,right in pairs:
        for a in SPIN_COMPONENTS:
            for b in SPIN_COMPONENTS:
                # The contraction API applies operators from right to left.
                queries.append(dict(kind='expectation', operators=[[right,b],[left,a]]))
    return dict(schema='sam.saved_mps_benchmark.request.v1', site_ids=sites,
                shots=shots, seed=seed, queries=queries, repeats=1,
                modes=['parallel'], batch_size=0, vev_sites=selected,
                correlator_pairs=[list(pair) for pair in pairs],
                observable_families=12, observable_values=3*len(selected)+9*len(pairs),
                normalization_entries=1, query_preset=query_preset)

def connected_records(row, expected_ids=None):
    """Validate normalized connected payload and its rank-independent identity."""
    records=row.get('connected_values',[])
    require(type(records) is list, 'invalid connected values')
    result={}
    fingerprint=1469598103934665603
    for record in records:
        require(type(record) is dict and set(record)=={'query_id','value'},
                'invalid connected record')
        query_id=record['query_id'];value=record['value']
        require(type(query_id) is int and 0<=query_id<=MAX_SITE_ID and query_id not in result,
                'invalid or duplicate connected query ID')
        require(type(value) is list and len(value)==2 and
                all(type(v) in (int,float) and math.isfinite(v) for v in value),
                'nonfinite or invalid connected value')
        result[query_id]=complex(*value)
        for byte in struct.pack('<Qdd',query_id,*value):
            fingerprint=((fingerprint^byte)*1099511628211)&MAX_SITE_ID
    if expected_ids is not None:
        require(list(result)==expected_ids, 'connected query IDs differ')
    if records or 'connected_value_count' in row or 'connected_value_fingerprint' in row:
        require(type(row.get('connected_value_count')) is int and
                row['connected_value_count']==len(records) and
                row.get('connected_value_fingerprint')==str(fingerprint),
                'connected result fingerprint differs')
    return result

def check_results(request, reports, atol=1e-11, rtol=1e-10):
    require(math.isfinite(atol) and math.isfinite(rtol) and atol>0 and rtol>0,
            'invalid tolerance')
    repeats=request.get('repeats',2)
    # Missing modes is the archived v1 request format, not a new campaign.
    modes=request.get('modes',['single','batch','parallel'])
    require(type(repeats) is int and 0 < repeats <= 4, 'invalid repeats')
    require(type(modes) is list and modes and
            all(type(m) is str and m in ('single','batch','parallel') for m in modes) and
            len(set(modes))==len(modes), 'invalid modes')
    require(len(reports)==len(modes)*repeats, 'missing variants')
    keys={(r['repeat'],r['mode']) for r in reports}
    require(keys=={(n,m) for n in range(repeats) for m in modes},
            'missing or duplicate variants')
    reference=next(r for r in reports if r['repeat']==0 and r['mode']==modes[0])
    require(len(reference['values'])==len(request['queries']), 'query count differs')
    connected_ids=[]
    for query_id,query in enumerate(request['queries']):
        require(type(query.get('connected',False)) is bool, 'invalid connected flag')
        if 'connected' in query:
            require(query['kind']=='expectation' and type(query.get('operators')) is list and
                    len(query['operators'])==2, 'connected requires exactly two operators')
        if query.get('connected',False):connected_ids.append(query_id)
    reference_connected=connected_records(reference,connected_ids)
    def sample_identity(row):
        if row.get('sample_file'):
            require(row.get('sample_count')==request['shots'] and request['shots']>0 and
                    not row['samples'] and row.get('sample_format')=='one-bitstring-per-line-v1' and
                    isinstance(row.get('sample_fingerprint'),str) and row['sample_fingerprint'].isdigit(),
                    'invalid streamed sample record')
            return ('stream',row['sample_count'],row['sample_fingerprint'])
        require(len(row['samples'])==request['shots'], 'shot count differs')
        require(all(len(bits)==len(request['site_ids']) and set(bits)<={'0','1'} for bits in row['samples']),
                'invalid sample')
        return ('inline',row['samples'])
    reference_samples=sample_identity(reference)
    norm=complex(*reference['values'][0])
    require(math.isfinite(norm.real) and math.isfinite(norm.imag) and
            norm.real>0 and abs(norm.imag)<=atol+rtol*norm.real, 'invalid norm')
    maximum=0.
    for row in reports:
        actual_connected=connected_records(row,connected_ids)
        for query_id,expected in reference_connected.items():
            error=abs(actual_connected[query_id]-expected)
            require(error<=atol+rtol*abs(expected), 'connected result differs')
            maximum=max(maximum,error)
        require(len(row['values'])==len(reference['values']), 'query count differs')
        require(sample_identity(row)==reference_samples, 'sampling sequence differs')
        require(all(len(s)==len(request['site_ids']) and set(s)<={'0','1'}
                    for s in row['samples']), 'invalid sample')
        for key in ('fixed_seconds','sampling_seconds','environment_seconds'):
            require(math.isfinite(row[key]) and row[key]>=0, 'invalid time')
        for query,actual,expected in zip(request['queries'],row['values'],reference['values']):
            a,b=complex(*actual),complex(*expected)
            require(all(math.isfinite(v) for v in (a.real,a.imag,b.real,b.imag)),
                    'nonfinite contraction')
            scale=math.sqrt(norm.real) if query['kind']=='amplitude' else norm.real
            error=abs(a-b)/scale
            require(error <= atol+rtol*abs(b)/scale, 'contraction differs')
            maximum=max(maximum,error)
    timings={}
    for mode in modes:
        selected=[r for r in reports if r['mode']==mode]
        timings[mode]={k:statistics.median(r[k] for r in selected)
                       for k in ('fixed_seconds','sampling_seconds','environment_seconds')}
    measured=[]
    for query_id,(query,raw) in enumerate(zip(request['queries'],reference['values'])):
        value=complex(*raw)
        if query['kind']=='amplitude':
            measured.append(dict(query=query,probability=abs(value)**2/norm.real))
        else:
            value=reference_connected[query_id] if query.get('connected',False) else value/norm.real
            measured.append(dict(query=query,value=[value.real,value.imag]))
    comparison=len(reports)>1
    scope=('same-state scheduling consistency; not evolution overlap' if comparison else
           'single-run result validity; no scheduling comparison or independent numerical oracle')
    return dict(status='PASS',scope=scope,comparison_performed=comparison,
                measurement_phase='fixed-only' if request['shots']==0 else 'fixed-and-sampling',
                maximum_normalized_difference=maximum if comparison else None,atol=atol,rtol=rtol,
                shots=request['shots'],queries=len(request['queries']),
                sample_outputs=[{k:r[k] for k in ('sample_file','sample_count','sample_format','sample_fingerprint')} for r in reports if r.get('sample_file')],
                median_rank_max_seconds=timings,measurements=measured,
                fixed_speedup={m:timings['single']['fixed_seconds']/timings[m]['fixed_seconds']
                               if timings[m]['fixed_seconds']>0 else None
                               for m in modes if m!='single'} if 'single' in timings else {})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    gen=sub.add_parser('request');gen.add_argument('--sites',required=True)
    gen.add_argument('--shots',type=int,default=10000);gen.add_argument('--output',type=Path,required=True)
    gen.add_argument('--query-preset',choices=('legacy-v82','all-components','all-sites','sampling-only'),default='legacy-v82')
    gen.add_argument('--no-amplitudes',dest='include_amplitudes',action='store_false',
                     help='all-sites: omit the four amplitude probes')
    gen.add_argument('--vev-sites');gen.add_argument('--correlator-pairs')
    gen.add_argument('--vev-components')
    gen.add_argument('--correlator-components')
    check=sub.add_parser('check');check.add_argument('--result',type=Path,required=True)
    check.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='request':
        value=make_request([int(x) for x in a.sites.split(',')],a.shots,
            query_preset=a.query_preset, vev_sites=None if a.vev_sites is None else [int(x) for x in a.vev_sites.split(',') if x],
            correlator_pairs=None if a.correlator_pairs is None else [tuple(int(x) for x in pair.split(':')) for pair in a.correlator_pairs.split(',') if pair],
            vev_components=None if a.vev_components is None else [x for x in a.vev_components.split(',') if x],
            correlator_components=None if a.correlator_components is None else [tuple(pair.split(':')) for pair in a.correlator_components.split(',') if pair],
            include_amplitudes=a.include_amplitudes)
    else:
        result=json.loads(a.result.read_text())
        value=check_results(result['request'],result['variants'])
        value.update(checkpoint=result['checkpoint'],geometry=result['geometry'],
                     recovery_seconds=result['recovery_seconds'],
                     inspection_seconds=result['inspection_seconds'])
    with a.output.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(value,allow_nan=False))

if __name__=='__main__':main()
