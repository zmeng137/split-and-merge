"""Choose resident teams from returned native block shapes and physically admitted ranks."""
import math

from operator_artifact_metadata import require
from preparation_resources import matrix_bytes


def _partitions(n,count,shapes,adaptive):
    balanced=[list(range(g*n//count,(g+1)*n//count)) for g in range(count)]
    if adaptive and count>1:
        ordered=sorted(math.isqrt(m*n) for m,n in shapes)
        weights=[max(1,ordered[min(len(ordered)-1,(2*g+1)*len(ordered)//(2*count))])
                 for g in range(count)]
        quantum=max(1,n//(2*count));sizes=[quantum]*count;remaining=n-sum(sizes)
        while remaining:
            group=max(range(count),key=lambda g:(weights[g]/sizes[g],-g))
            amount=min(quantum,remaining);sizes[group]+=amount;remaining-=amount
        begin=0;groups=[]
        for size in sizes:
            groups.append(list(range(begin,begin+size)));begin+=size
        if groups!=balanced:yield groups
    yield balanced


def _host_members(groups,budgets):
    if any('host' not in b for b in budgets):return groups
    bins={}
    for i,budget in enumerate(budgets):bins.setdefault(budget['host'],[]).append(i)
    placed=[None]*len(groups)
    for group in sorted(range(len(groups)),key=lambda g:(-len(groups[g]),g)):
        remaining=len(groups[group]);members=[]
        while remaining:
            fits=[h for h,items in bins.items() if len(items)>=remaining]
            host=(min(fits,key=lambda h:(len(bins[h])-remaining,h)) if fits else
                  max(bins,key=lambda h:(len(bins[h]),h)))
            take=min(remaining,len(bins[host]));require(take>0,'incomplete topology partition')
            members.extend(bins[host][:take]);del bins[host][:take];remaining-=take
        placed[group]=sorted(members)
    return placed


def resident_teams(parent, policy, shapes, rooms, tasks):
    n = len(parent['ranks'])
    tile = parent['tile']
    require(n and shapes and len(rooms) == n and tasks > 0, 'incomplete resident layout/room')
    best_shape = max(shapes, key=lambda shape: shape[0]*shape[1])
    max_teams = min(n, tasks, policy.get('max_teams',n))
    # Retain enough ranks for distributed tiles of a heavy block. One small block can use one rank.
    tiles = math.ceil(best_shape[0]/tile)*math.ceil(best_shape[1]/tile)
    threads = min(b['threads'] for b in parent['budgets'])
    preferred = min(max_teams, max(1, n//max(1, math.isqrt(max(1,tiles//threads)))))
    requested = policy.get('teams')
    adaptive=policy.get('adaptive_teams',False)
    require(type(adaptive) is bool,'adaptive teams must be boolean')
    counts=([len(requested)] if requested is not None else range(max_teams if adaptive else preferred,0,-1))
    candidates=((count,groups) for count in counts for groups in
                ([None] if requested is not None else _partitions(n,count,shapes,adaptive)))
    for count,groups in candidates:
        if adaptive and groups is not None:
            groups=_host_members(groups,parent['budgets'])
        teams = []
        members_seen = []
        for group in range(count):
            override = requested[group] if requested is not None else {}
            members = override.get('parent_members', groups[group] if groups is not None else
                                   list(range(group*n//count, (group+1)*n//count)))
            width = len(members)
            require(width and all(type(i) is int and 0 <= i < n for i in members),'invalid resident members')
            members_seen.extend(members)
            order = override.get('rank_order',list(range(width)))
            if width == n and not override:
                grid,order = parent['grid'],parent['rank_order']
            else:
                grids = [(r,width//r) for r in range(1,width+1) if width%r==0]
                grid = override.get('grid', min(grids,key=lambda g: abs(best_shape[0]*g[1]-best_shape[1]*g[0])))
            team = {k:policy[k] for k in ('backend','reader_limits','cache_bytes','command_bytes','max_batch','measurement')}
            team.update(id=override.get('id','team-'+str(group)), grid=list(grid), rank_order=list(order),
                        ranks=[parent['ranks'][i] for i in members], parent_members=members, tile=tile)
            borrow = (members==list(range(n)) and list(grid)==list(parent['grid']) and
                      list(order)==list(parent['rank_order']))
            fits = True
            for local_rank, i in enumerate(members):
                payload = 0 if borrow else sum(matrix_bytes(shape,tile,grid,order,local_rank) for shape in shapes)
                retained = payload+team['cache_bytes']+2*team['command_bytes']+262144+2048*len(shapes)+256*n
                room = rooms[i]
                stage = 0
                if not borrow:
                    # Replicate holds its native transfer tables across RoutePlan and the route.
                    # RoutePlan can shrink to the baseline frame, preserving the backend safety reserve.
                    minimum = room['route_minimum_bytes']
                    if minimum > parent['distribution_workspace_bytes']:
                        fits = False
                        break
                    stage = room['transfer_metadata_bytes'] + minimum + parent['safety']
                if (retained > room['resident'] or stage > room['workspace'] or
                        retained+stage > room['total']):
                    fits = False
                    break
            if not fits:
                break
            teams.append(team)
        if len(teams)==count and count:
            require(sorted(members_seen)==list(range(n)), 'team layout must partition original allocation')
            return teams
    raise ValueError('no source team layout fits retained payload and finite distribution headroom')
