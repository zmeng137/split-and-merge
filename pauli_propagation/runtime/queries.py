"""Selected-site moment coverage; symmetry removes duplicate queries, not terms."""
from collections import Counter
from itertools import combinations
import math


DEFAULT_DEPTHS = (0, 2)


def validate_depths(depths):
    if not isinstance(depths, (list, tuple)) or not depths or any(
            type(depth) is not int or depth < 0 for depth in depths):
        raise ValueError('nonempty sequence of nonnegative integer depths required')
    if len(set(depths)) != len(depths):
        raise ValueError('duplicate backward depth')
    return tuple(sorted(depths))


def selected_queries(rows, columns, sites, *, use_translation=True):
    if any(type(x) is not int or x < 1 for x in (rows, columns)):
        raise ValueError('positive integer geometry required')
    sites = list(range(rows*columns) if sites is None else sites)
    if not sites or any(type(x) is not int or not 0 <= x < rows*columns for x in sites) or len(set(sites)) != len(sites):
        raise ValueError('selected sites must be unique in-range integers')
    sites.sort()
    def representative(term):
        shifts = range(rows) if use_translation else [0]
        return min(tuple(sorted((s//rows)*rows+(s%rows+t)%rows for s in term)) for t in shifts)
    counts = Counter(representative((s,)) for s in sites)
    counts.update(representative(pair) for pair in combinations(sites, 2))
    queries = [dict(id=('z-' if len(term)==1 else 'zz-')+'-'.join(map(str,term)),
                    kind='Z' if len(term)==1 else 'ZZ', sites=list(term), multiplicity=count)
               for term,count in sorted(counts.items(),key=lambda item:(len(item[0]),item[0]))]
    return dict(rows=rows, columns=columns, sites=sites, use_translation=bool(use_translation),
                full_register=len(sites)==rows*columns, queries=queries,
                symmetry_precondition='definite total row-translation charge' if use_translation else None)


def aggregate(plan, records, norm, *, imaginary_tolerance=1e-10):
    expected = selected_queries(plan['rows'],plan['columns'],plan['sites'],use_translation=plan['use_translation'])
    if plan != expected:
        raise ValueError('query plan coverage or multiplicities changed')
    if not math.isfinite(norm) or norm <= 0 or not math.isfinite(imaginary_tolerance) or imaginary_tolerance <= 0:
        raise ValueError('invalid normalization or tolerance')
    by_id = {r['id']:r for r in records}
    if len(by_id) != len(records) or set(by_id) != {q['id'] for q in plan['queries']}:
        raise ValueError('missing, extra, or duplicate measurement')
    sums={'Z':0j,'ZZ':0j}; elapsed=0.
    for query in plan['queries']:
        record=by_id[query['id']];value=record['value'];seconds=record['seconds']
        if record['status']!='PASS' or len(value)!=2 or not all(math.isfinite(x) for x in [*value,seconds]) or seconds<0:
            raise ValueError('failed or nonfinite query result')
        z=complex(*value)
        if abs(z.imag)>imaginary_tolerance*norm:
            raise ValueError('non-Hermitian query residual')
        sums[query['kind']] += query['multiplicity']*z; elapsed+=seconds
    n=len(plan['sites']); mz=sums['Z']/(n*norm); mz2=(n*norm+2*sums['ZZ'])/(n*n*norm)
    if abs(mz.real)>1+imaginary_tolerance or not -imaginary_tolerance<=mz2.real<=1+imaginary_tolerance:
        raise ValueError('moment outside Pauli bounds')
    return dict(status='PASS',sites=plan['sites'],full_register=plan['full_register'],norm2=norm,
                mz=mz.real,mz2=mz2.real,queries=len(records),covered_singles=n,covered_pairs=n*(n-1)//2,
                sum_query_seconds=elapsed,imaginary_residual=[abs(mz.imag),abs(mz2.imag)],
                scope='selected-site moments; backward operator on the existing state, not matched-time equivalence')
