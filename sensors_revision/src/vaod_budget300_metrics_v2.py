"""Single-trajectory cumulative first-clear-view success under extended budgets."""
from collections import defaultdict

def extended_metrics(episodes, executed_budget):
    if executed_budget not in (100, 200, 300):
        raise ValueError('Expected budget of 100, 200, or 300')
    if not episodes:
        raise ValueError('Empty episodes')
    budgets = [b for b in (30,50,100,200,300) if b <= executed_budget]
    group=defaultdict(list)
    for e in episodes:
        t = e.get('first_discovery_step')
        if t is not None:
            t=int(t)
            if not (0<=t<=executed_budget): raise ValueError('Invalid first-discovery step')
        if bool(e['success']) != (t is not None): raise ValueError('Inconsistent success/first step')
        num=int(str(e['scene']).removeprefix('FloorPlan'))
        if num in range(1,31):room='kitchen'
        elif num in range(201,231):room='living_room'
        elif num in range(301,331):room='bedroom'
        elif num in range(401,431):room='bathroom'
        else:raise ValueError('Unexpected scene '+str(e['scene']))
        group[room].append(t)
    n=len(episodes); all_steps=[e.get('first_discovery_step') for e in episodes]
    out={}
    for b in budgets:
        wins=[int(t) for t in all_steps if t is not None and t<=b]
        out[f'S@{b}']=len(wins)/n
        out[f'PMean@{b}']=(sum(wins)+(n-len(wins))*(b+1))/n
        out[f'successes_at_{b}']=len(wins)
        out[f'mean_discovery_step_success_only_at_{b}']=sum(wins)/len(wins) if wins else None
    out['per_room']={room:{'num_episodes':len(vals),**{f'S@{b}':sum(t is not None and t<=b for t in vals)/len(vals) for b in budgets}} for room,vals in sorted(group.items())}
    return out
