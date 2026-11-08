"""V4: target-conditioned learned policy + action-feedback-inferred relative trace novelty.

NO use of Unity metadata, coordinates, maps, ground-truth target positions, or future frames.
The relative trace starts at the local origin/heading and is reconstructed ONLY from
executed actions and lastActionSuccess. It is a path-history summary, not an
external localization system or environmental occupancy map.
Validation candidate only. Frozen coefficients; no grid search on val/test.
"""
from __future__ import annotations
from collections import Counter
from math import sqrt
import numpy as np
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.navigation_diagnostics_utils import choose_index
from sensors_revision.src.vaod_longmem_policy_v1 import action_longmem_score

V4 = {
    'activate_after_step': 101,
    'recent_success_forward': 20,
    'min_success_forward': 12,
    'revisit_ratio_trigger': 0.75,
    'position_novelty_bonus': 0.55,
    'turn_frontier_bonus': 0.38,
    'new_orientation_bonus': 0.10,
    'new_pitch_bonus': 0.22,
    'risk_scale': 0.35,
    'loop_scale': 0.18,
    'memory_scale': 0.30,
    'lookback': 128,
    'threshold': 0.995,
}

def _forward(cell, yaw):
    dx,dz=((0,1),(1,0),(0,-1),(-1,0))[yaw%4]
    return (cell[0]+dx,cell[1]+dz)

def rebuild_relative_trace(history,feedback):
    """Path-integration using only actions and binary feedback, no true pose."""
    if len(history)!=len(feedback):raise ValueError('actions and feedback lengths mismatch')
    cell=(0,0);yaw=0;pitch=0
    visits=Counter({cell:1});views=Counter({(cell,yaw,pitch):1})
    success_move_repeat=[]
    for a,ok in zip(history,feedback):
        if a not in ACTIONS:raise ValueError('Unknown action in relative trace')
        if ok:
            if a=='MoveAhead':
                cell=_forward(cell,yaw)
                success_move_repeat.append(int(visits[cell]>0))
            elif a=='RotateLeft':yaw=(yaw-1)%4
            elif a=='RotateRight':yaw=(yaw+1)%4
            elif a=='LookUp':pitch-=1
            elif a=='LookDown':pitch+=1
        visits[cell]+=1;views[(cell,yaw,pitch)]+=1
    return cell,yaw,pitch,visits,views,success_move_repeat

def select_v4_action(logits, failure_prob, current_feature,seen_features,
                     history, feedback, *,step):
    idx,dbg=action_longmem_score(
        logits,failure_prob,current_feature,seen_features,history,feedback,step=step,
        risk_scale=V4['risk_scale'],loop_scale=V4['loop_scale'],
        memory_scale=V4['memory_scale'],lookback=V4['lookback'],threshold=V4['threshold'])
    cell,yaw,pitch,visits,views,reps=rebuild_relative_trace(history,feedback)
    revisit_ratio=(sum(reps[-V4['recent_success_forward']:])/
                   max(1,len(reps[-V4['recent_success_forward']:])))
    activated=(step>=V4['activate_after_step'] and
               len(reps)>=V4['min_success_forward'] and
               revisit_ratio>=V4['revisit_ratio_trigger'])
    original=idx
    bonus=np.zeros(5,dtype=np.float64)
    if activated:
        next_cell=_forward(cell,yaw)
        bonus[0]=V4['position_novelty_bonus']/sqrt(1+visits[next_cell])
        for a, turn in [('RotateLeft',-1),('RotateRight',1)]:
            j=ACTIONS.index(a);ny=(yaw+turn)%4
            front=_forward(cell,ny)
            bonus[j]=(V4['turn_frontier_bonus']/sqrt(1+visits[front])+
                      V4['new_orientation_bonus']/sqrt(1+views[(cell,ny,pitch)]))
        bonus[3]=V4['new_pitch_bonus']/sqrt(1+views[(cell,yaw,pitch-1)])
        bonus[4]=V4['new_pitch_bonus']/sqrt(1+views[(cell,yaw,pitch+1)])
        # original rescored_logits are v1's five action scores, rounded 6 decimals.
        values=np.asarray(dbg['rescored_logits'],dtype=np.float64)+bonus
        idx,_=choose_index(values.tolist(),ACTIONS,history,feedback,'suppress_last_failed')
    dbg.update({'selected_action':ACTIONS[idx],
      'v4_active':bool(activated),'v4_overridden':bool(activated and idx!=original),
      'v4_relative_revisit_ratio':round(float(revisit_ratio),5),
      'v4_relative_total_cells':len(visits),'v4_successful_forwards':len(reps),
      'v4_coverage_bonus':[round(float(x),5) for x in bonus],
      'v4_geometry_source':'executed_action_and_feedback_only'})
    return idx,dbg
