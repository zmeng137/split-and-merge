"""Bounded metadata-only cold-start costs for outer query/team assignment.

The native per-column predictor still chooses internal cuts/grids and enforces
memory. These scores are work equivalents, never calibrated wall seconds.
"""
import math

from operator_artifact_metadata import require


def matrix_cost(matrix, team):
    m,n,k,repeats = matrix
    pr,pc = team.grid
    tile = team.tile
    require(all(type(v) is int and v > 0 for v in (*matrix,pr,pc,tile)),
            'invalid matrix/team geometry')
    require(pr*pc == len(team.budgets), 'team grid differs from allocation')
    threads = min(b['threads'] for b in team.budgets)
    require(type(threads) is int and threads > 0,'invalid actual thread count')
    # Ceiling block-cyclic owner extent, matching the native ownership bound.
    def local(extent,ranks):
        full,tail=divmod(extent,tile)
        return (full//ranks)*tile + (tile if full%ranks else tail)
    mac=m*n*k*repeats
    compute=local(m,pr)*local(n,pc)*k*repeats/threads
    scan=(local(m,pr)*local(k,pc)+local(k,pr)*local(n,pc)+local(m,pr)*local(n,pc))*repeats
    broadcast=(m*k*(pc-1)+k*n*(pr-1))*repeats
    protocol=repeats*(1+(pr*pc-1).bit_length())
    # Explicit conservative cold priors in common work units. They rank teams,
    # not seconds, and are reported independently from measured native costs.
    score=compute+16*(scan+broadcast/(pr*pc))+256*protocol
    require(math.isfinite(score),'nonfinite outer task cost')
    return dict(gemm_complex_mac=mac,compute_units=compute,scan_elements=scan,
                broadcast_elements=broadcast,protocol_units=protocol,score=score,
                predicted_seconds=None)


def _physical_sizes(rows):
    seen=set();sizes=[0]*rows;mask=(1<<rows)-1
    for word in range(1<<rows):
        if word in seen:continue
        orbit=set();value=word
        while value not in orbit:
            orbit.add(value);value=((value<<1)&mask)|(value>>(rows-1))
        seen.update(orbit)
        for charge in range(rows):
            if charge*len(orbit)%rows==0:sizes[charge]+=1
    return tuple(sizes)


class QueryTeamCost:
    def __init__(self,source,descriptor=None,compiled_cache_bytes=64<<20):
        self.source=source
        require(type(compiled_cache_bytes) is int and compiled_cache_bytes>=0,'invalid compiled cache bound')
        self.compiled_cache_bytes=compiled_cache_bytes
        self.columns=None
        # Single-column charge blocks have an exact metadata reconstruction.
        # Mixed groups use the existing conservative aggregate fallback.
        if descriptor and descriptor.get('charge_bonds') and descriptor.get('groups'):
            charge=descriptor['charge_bonds'];rows=len(charge[0])
            if (1<=rows<=10 and len(charge)==len(source.widths)+1 and
                    all(len(group)==1 for group in descriptor['groups']) and
                    all(width==rows for width in source.widths) and
                    all(len(q)==rows and all(type(d) is int and d>=0 for d in q) and
                        sum(q)==source.bonds[i] for i,q in enumerate(charge))):
                physical=_physical_sizes(rows)
                self.columns=tuple(tuple((ql,p,l,physical[p],right[(ql+p)%rows])
                    for ql,l in enumerate(left) for p in range(rows) if l and right[(ql+p)%rows])
                    for left,right in zip(charge,charge[1:]))

    def evaluate(self,task,team):
        bonds=task.mpo_bonds
        require(len(bonds)==sum(self.source.widths)+1 and
                all(type(v) is int and v>0 for v in bonds),'MPO/source geometry differs')
        fields=('gemm_complex_mac','compute_units','scan_elements','broadcast_elements','protocol_units','score')
        total={name:0 for name in fields};inputs=environment=0;at=0
        prices={}
        def price(matrix):
            if matrix in prices:return prices[matrix]
            value=matrix_cost(matrix,team)
            if len(prices)<1024:prices[matrix]=value
            return value
        if self.columns is None:
            # Does not invent charge-block GEMM counts for unsupported metadata.
            threads=min(b['threads'] for b in team.budgets)
            total['score']=task.work/(len(team.budgets)*threads)
            total['gemm_complex_mac']=None
            return dict(total,geometry='aggregate_fallback',input_elements=0,
                        environment_elements=0,predicted_seconds=None)
        for width,blocks,left,right in zip(self.source.widths,self.columns,self.source.bonds,self.source.bonds[1:]):
            spin=bonds[at:at+width+1];dl,dr=spin[0],spin[-1];at+=width
            physical=1<<width
            coefficient=physical*physical*dl*dr
            scratch=2*physical*max(spin)+4*sum(a*b for a,b in zip(spin,spin[1:]))+physical*width
            compiled=16*(coefficient+scratch)+(width*width*1024)<=self.compiled_cache_bytes
            inputs+=sum(l*p*r for _,_,l,p,r in blocks)
            environment+=dl*left*left+dr*right*right
            bra_by_left={q:[] for q,_,_,_,_ in blocks}
            for qb,pb,bl,bp,br in blocks:bra_by_left[qb].append((bl,bp,br))
            for bra in bra_by_left.values():
                bl=bra[0][0]
                for _,_,kl,kp,kr in blocks:
                    # Whole-panel shapes; native bounded panelization may differ.
                    cost=price((bl*dl,kr,kl,kp))
                    for name in fields:total[name]+=cost[name]
                    if not compiled:
                        factors=[(physical,bl*kr*dl,kp,1)]
                        factors.extend((2*b,(physical//2)*bl*kr,2*a,1) for a,b in zip(spin,spin[1:]))
                        for matrix in factors:
                            cost=price(matrix)
                            for name in fields:total[name]+=cost[name]
                    for _,bp,br in bra:
                        operator=(bp*dr,bl*kr,kp*dl,1) if compiled else (bp,bl*kr*dr,physical,1)
                        for matrix in (operator,(br,dr*kr,bp*bl,1)):
                            cost=price(matrix)
                            for name in fields:total[name]+=cost[name]
        size=len(team.budgets)
        movement=inputs*(size-1)/size+environment*(size-1)/size
        total['score']+=16*movement
        total.update(geometry='charge_blocks',input_elements=inputs,environment_elements=environment,
                     input_output_movement_elements=movement,predicted_seconds=None,
                     representation='budget-bounded column shape prior; native memory admission/fallback authoritative')
        return total
