"""Unmeasured binary core candidates, separate from runtime numerical kernels."""
import copy


def binary_core_profiles(profiles):
    """Keep shape/T floors, round grid axes up, and use the common rank density.

    This builds candidates only. The C++ planner still validates CPU, complete
    tensor lifetimes, core workspace and the external node cap. Old measured
    timings cannot be attached to a changed candidate.
    """
    if not profiles:
        raise ValueError('binary core profile table is empty')
    for p in profiles:
        keys=('nodes','ranks','threads','process_rows','process_cols')
        if (any(type(p[k]) is not int or p[k]<=0 for k in keys) or
                p['ranks']!=p['process_rows']*p['process_cols'] or
                p['ranks']%p['nodes']):
            raise ValueError('invalid core candidate geometry')
    maximum_density=max(p['ranks']//p['nodes'] for p in profiles)
    density=1 << (maximum_density.bit_length()-1)
    result=[]
    for original in profiles:
        p=copy.deepcopy(original)
        for axis in ('process_rows','process_cols'):
            p[axis]=1 << (p[axis]-1).bit_length()
        p['ranks']=p['process_rows']*p['process_cols']
        if p['ranks']>2147483647:
            raise ValueError('binary core rank count exceeds MPI integer range')
        p['nodes']=p['ranks']//min(density,p['ranks'])
        if p!=original:
            if p.get('measured_seconds',0):
                raise ValueError('changed measured core candidate requires new timing evidence')
            p['provenance']='unmeasured-candidate:binary-grid-compact-v1:'+original.get('provenance','')
        result.append(p)
    return result
