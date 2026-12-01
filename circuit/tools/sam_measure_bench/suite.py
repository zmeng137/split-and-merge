"""Bounded saved-MPS requests; timing comparison is not an independent oracle."""
import argparse
import json
import math
from pathlib import Path
import statistics

def require(ok, message):
    if not ok: raise ValueError(message)

SPIN_COMPONENTS = ('Sx', 'Sy', 'Sz')

def make_request(sites, shots=10000, seed=20260916, *, vev_sites=None, correlator_pairs=None, query_preset="legacy-v82"):
    require(sites and sites == sorted(set(sites)) and
            all(type(s) is int and s >= 0 for s in sites), 'invalid site order')
    require(type(shots) is int and 0 <= shots <= 1000000, 'invalid shots')
    require(query_preset in ('legacy-v82','all-components'), 'invalid query preset')
    if query_preset == 'legacy-v82':
        require(vev_sites is None and correlator_pairs is None,
                'custom sites/pairs require --query-preset all-components')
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
    for query,raw in zip(request['queries'],reference['values']):
        value=complex(*raw)
        if query['kind']=='amplitude':
            measured.append(dict(query=query,probability=abs(value)**2/norm.real))
        else:
            value/=norm.real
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
    gen.add_argument('--query-preset',choices=('legacy-v82','all-components'),default='legacy-v82')
    gen.add_argument('--vev-sites');gen.add_argument('--correlator-pairs')
    check=sub.add_parser('check');check.add_argument('--result',type=Path,required=True)
    check.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='request':
        value=make_request([int(x) for x in a.sites.split(',')],a.shots,
            query_preset=a.query_preset, vev_sites=None if a.vev_sites is None else [int(x) for x in a.vev_sites.split(',') if x],
            correlator_pairs=None if a.correlator_pairs is None else [tuple(int(x) for x in pair.split(':')) for pair in a.correlator_pairs.split(',') if pair])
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
