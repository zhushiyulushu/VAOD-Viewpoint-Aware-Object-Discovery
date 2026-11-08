"""New, isolated ablation policies. Does not mutate frozen VAOD source or weights.

A1: remove ONLY coverage bonus, same long-memory baseline.
A2: remove RGB long-memory penalty, retain coverage.
A3: remove learned failure-risk term entirely, retain coverage.
A6: rule-based relative-coverage controller (separate control, NOT single-factor ablation).
"""
from collections import Counter
from math import sqrt
import numpy as np
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_coverage_policy_v4 import V4, _forward, rebuild_relative_trace
from sensors_revision.src.vaod_longmem_policy_v1 import action_longmem_score
from sensors_revision.src.navigation_diagnostics_utils import choose_index

VARIANTS = ('A1_no_coverage','A2_no_rgb_longmem','A3_no_feasibility','A6_rule_only')


def coverage_bonus(history, feedback, step, force=False):
    cell, yaw, pitch, visits, views, reps = rebuild_relative_trace(history,feedback)
    recent=reps[-V4['recent_success_forward']:]
    ratio=sum(recent)/max(1,len(recent))
    activated = bool(force or (step >= V4['activate_after_step'] and
                        len(reps) >= V4['min_success_forward'] and
                        ratio >= V4['revisit_ratio_trigger']))
    bonus=np.zeros(len(ACTIONS),dtype=np.float64)
    if activated:
        nf=_forward(cell,yaw)
        bonus[ACTIONS.index('MoveAhead')]=V4['position_novelty_bonus']/sqrt(1+visits[nf])
        for name, turn in [('RotateLeft',-1),('RotateRight',1)]:
            ny=(yaw+turn)%4
            front=_forward(cell,ny)
            bonus[ACTIONS.index(name)]=(V4['turn_frontier_bonus']/sqrt(1+visits[front])+
                              V4['new_orientation_bonus']/sqrt(1+views[(cell,ny,pitch)]))
        bonus[ACTIONS.index('LookUp')]=V4['new_pitch_bonus']/sqrt(1+views[(cell,yaw,pitch-1)])
        bonus[ACTIONS.index('LookDown')]=V4['new_pitch_bonus']/sqrt(1+views[(cell,yaw,pitch+1)])
    return bonus,activated,ratio,len(visits),len(reps)


def select_ablation(variant, logits, failure_prob, current_feature, seen_features,
                    history, feedback, *, step):
    if variant not in VARIANTS:
        raise ValueError('Unknown ablation: '+str(variant))
    if variant=='A6_rule_only':
        # Distinct control: no target-conditioned predictor, no failure-risk MLP,
        # no pretrained RGB encoding. The only controller input is action history
        # and binary execution success. Use coverage novelty from step one to
        # define a COMPLETE deterministic policy, with failed-action suppression.
        b,activated,ratio,cells,success_moves=coverage_bonus(history,feedback,step,force=True)
        idx,_=choose_index(b.tolist(),ACTIONS,history,feedback,'suppress_last_failed')
        return idx,{'selected_action':ACTIONS[idx],
            'ablation_variant':variant, 'v4_active':False, 'v4_overridden':False,
            'rule_coverage_active':activated,'rule_coverage_scores':[round(float(x),6) for x in b],
            'relative_revisit_ratio':round(float(ratio),5), 'relative_total_cells':cells,
            'successful_forwards':success_moves}
    risk_scale=0.0 if variant=='A3_no_feasibility' else V4['risk_scale']
    memory_scale=0.0 if variant=='A2_no_rgb_longmem' else V4['memory_scale']
    idx,dbg=action_longmem_score(logits,failure_prob,current_feature,seen_features,
                  history,feedback,step=step,risk_scale=risk_scale,
                  loop_scale=V4['loop_scale'],memory_scale=memory_scale,
                  lookback=V4['lookback'],threshold=V4['threshold'])
    if variant=='A1_no_coverage':
        dbg.update({'selected_action':ACTIONS[idx], 'ablation_variant':variant,
                    'v4_active':False,'v4_overridden':False})
        return idx,dbg
    b,activated,ratio,cells,success_moves=coverage_bonus(history,feedback,step,force=False)
    original=idx
    if activated:
        # Identical score path to frozen v4 coverage, including six-decimal
        # rescored baseline scores and suppress_last_failed action selection.
        rescored=np.asarray(dbg['rescored_logits'],dtype=np.float64)+b
        idx,_=choose_index(rescored.tolist(),ACTIONS,history,feedback,'suppress_last_failed')
    dbg.update({'selected_action':ACTIONS[idx],'ablation_variant':variant,
      'v4_active':bool(activated),'v4_overridden':bool(activated and idx!=original),
      'v4_relative_revisit_ratio':round(float(ratio),5),
      'v4_relative_total_cells':cells,'v4_successful_forwards':success_moves,
      'v4_coverage_bonus':[round(float(x),5) for x in b]})
    return idx,dbg
