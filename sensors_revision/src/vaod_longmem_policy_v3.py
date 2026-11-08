"""Validation-only v3: same v1 learning components + gated escape when RGB/action history stalls.

No pose, map, ground truth, semantic annotations, future observations, or Unity metadata.
Actions/feedback and live RGB-derived features only. Single new candidate, no hyperparameter sweep.
"""
from __future__ import annotations
import numpy as np
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_longmem_policy_v1 import action_longmem_score

# Preregistered; DO NOT modify after observing validation or test outcomes.
V3={
    'activate_after':110,
    'stationary_actions':20,
    'revisit_threshold':.995,
    'min_old_view_matches':2,
    'cooldown_actions':32,
    'max_escape_actions':7,
    'max_advance_attempts':3,
    'memory_scale':.30,
    'memory_lookback':128,
    'memory_similarity':.995,
    'risk_scale':.35,
    'loop_scale':.18,
}

def _view_matches(current,old,threshold):
    # Excludes near adjacent features, as in v1. Observation-derived only.
    if len(old)<6:return 0
    old=old[max(0,len(old)-128):len(old)-3]
    if not old:return 0
    x=np.asarray(current,dtype=np.float32).reshape(-1)
    x=x/max(float(np.linalg.norm(x)),1e-8)
    y=np.asarray(old,dtype=np.float32)
    y=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-8)
    return int(np.sum(y@x>=threshold))

def _select_rotate(logits,history,feedback):
    # A mildly preference-weighted local scan; no attempt to infer true yaw/position.
    left=ACTIONS.index('RotateLeft');right=ACTIONS.index('RotateRight')
    z=np.asarray(logits,dtype=np.float64)
    if z[left]==z[right]:
        # Alternate the previous lateral choice so the escape is not always clockwise.
        prev=[x for x in history[-30:] if x in ('RotateLeft','RotateRight')]
        return right if prev.count('RotateLeft')>prev.count('RotateRight') else left
    return left if z[left]>z[right] else right

def action_longmem_v3_score(logits, failure_prob, current_feature,
                            seen_features, history, feedback, *, step, state):
    """Return action index and diagnostic; mutate episode-local escape state.
    Normal-mode action is EXACTLY the original v1 score/choice call. No escaping
    before step 110 and no escaping without evidence of stalled progression.
    """
    idx,dbg=action_longmem_score(logits,failure_prob,current_feature,
            seen_features,history,feedback,step=step,
            risk_scale=V3['risk_scale'],loop_scale=V3['loop_scale'],
            memory_scale=V3['memory_scale'],lookback=V3['memory_lookback'],
            threshold=V3['memory_similarity'])
    previous=dict(state)
    last_success_move=max([i+1 for i,(a,ok) in enumerate(zip(history,feedback))
        if a=='MoveAhead' and ok],default=0)
    stationary=step-1-last_success_move
    matches=_view_matches(current_feature,seen_features,V3['revisit_threshold'])
    state.setdefault('mode','normal')
    state.setdefault('escape_actions',0)
    state.setdefault('escape_moves',0)
    state.setdefault('last_exit_step',-9999)
    state.setdefault('turn_index',None)
    state.setdefault('triggers',0)
    triggered=False
    # A valid forward action during escape is enough to return to normal policy.
    if state['mode']=='escape' and history and history[-1]=='MoveAhead' and feedback[-1]:
        state['mode']='normal'
        state['last_exit_step']=step-1
    if state['mode']=='escape' and state['escape_actions']>=V3['max_escape_actions']:
        state['mode']='normal'
        state['last_exit_step']=step-1
    if state['mode']=='normal' and (
        step>=V3['activate_after'] and
        stationary>=V3['stationary_actions'] and
        matches>=V3['min_old_view_matches'] and
        step-state['last_exit_step']>=V3['cooldown_actions']):
        state['mode']='escape'
        state['escape_actions']=0
        state['escape_moves']=0
        state['turn_index']=_select_rotate(logits,history,feedback)
        state['triggers']+=1
        triggered=True
    override=False
    if state['mode']=='escape':
        # First turn, then attempt movement. If blocked, pivot to a different
        # heading and try again. Hard max 7 actions and cooldown prevent loops.
        if state['escape_actions']==0:
            idx=int(state['turn_index'])
        elif history and history[-1]=='MoveAhead' and not feedback[-1]:
            # Last forward failed: pivot opposite to previous turn for variety.
            idx=ACTIONS.index('RotateRight') if state['turn_index']==ACTIONS.index('RotateLeft') else ACTIONS.index('RotateLeft')
            state['turn_index']=idx
        elif state['escape_moves']>=V3['max_advance_attempts']:
            idx=int(state['turn_index'])
            state['escape_moves']=0
        else:
            idx=ACTIONS.index('MoveAhead')
            state['escape_moves']+=1
        state['escape_actions']+=1
        override=(idx!=ACTIONS.index(dbg['selected_action']))
        dbg['selected_action']=ACTIONS[idx]
    dbg.update({'v3_stalled_actions':stationary,'v3_old_view_matches':matches,
        'v3_escape_mode':state['mode'], 'v3_escape_triggered':triggered,
        'v3_override':bool(override),'v3_escapes_so_far':state['triggers']})
    return idx,dbg
