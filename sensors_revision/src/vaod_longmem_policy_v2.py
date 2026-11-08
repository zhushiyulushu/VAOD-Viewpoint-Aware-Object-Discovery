"""LongMem-v2 EXPLORATORY validation-only RGB/action re-ranking.

A: same v1, but additionally penalize actions previously failing at a visually
   matched frame (after step 30 only).
B: same as A, with a slightly broader and stronger v1 long-memory penalty.
Frozen v1 must remain intact. No simulator state, privileged target visibility,
pose, map, oracle, future image, or test result is used by this policy.
"""
from __future__ import annotations
import numpy as np
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.navigation_diagnostics_utils import choose_index
from sensors_revision.src.vaod_longmem_policy_v1 import action_longmem_score

PRESETS = {
    'A': {'memory_scale': .30, 'memory_lookback': 128, 'memory_similarity': .995, 'failure_scale': .24},
    'B': {'memory_scale': .45, 'memory_lookback': 128, 'memory_similarity': .992, 'failure_scale': .24},
}

def action_longmem_v2_score(logits, failure_prob, current_feature, seen_features,
                            history, feedback, *, step, risk_scale=.35,
                            loop_scale=.18, mode='A'):
    if mode not in PRESETS:raise ValueError('Only preregistered exploratory A/B configurations supported')
    preset=PRESETS[mode]
    base_idx, dbg=action_longmem_score(
        logits, failure_prob, current_feature, seen_features, history, feedback,
        step=step,risk_scale=risk_scale,loop_scale=loop_scale,
        memory_scale=preset['memory_scale'],lookback=preset['memory_lookback'],
        threshold=preset['memory_similarity'])
    # Exact same first 30 policy calls; changes start only after step 30.
    if step <= 30:
        return base_idx,{**dbg, 'v2_mode':mode,'v2_failed_similar_action_counts':[0]*len(ACTIONS),
                         'v2_extra_failure_penalties':[0.]*len(ACTIONS)}
    if len(history)!=len(feedback) or len(seen_features)!=len(history):
        raise ValueError('History alignment broken')
    failed_counts=np.zeros(len(ACTIONS),dtype=np.int32)
    if len(seen_features)>=5:
        end=len(seen_features)-3
        start=max(0,end-preset['memory_lookback'])
        if start<end:
            x=np.asarray(current_feature,dtype=np.float32).reshape(-1)
            x=x/max(float(np.linalg.norm(x)),1e-8)
            y=np.asarray(seen_features[start:end],dtype=np.float32)
            y=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-8)
            similarities=y@x
            for j in np.flatnonzero(similarities>=preset['memory_similarity']):
                i=start+int(j)
                if not bool(feedback[i]) and history[i] in ACTIONS:
                    failed_counts[ACTIONS.index(history[i])]+=1
    penalties=preset['failure_scale']*np.minimum(failed_counts,3)/3.
    if not np.any(penalties):
        idx=base_idx
    else:
        # The reference policy reports scores with six decimal places; the
        # tiny quantization here is entirely post-network and only after step30.
        scores=np.asarray(dbg['rescored_logits'],dtype=np.float64)-penalties
        idx,suppressed=choose_index(scores.tolist(),ACTIONS,history,feedback,'suppress_last_failed')
        dbg['rescored_logits']=[round(float(z),6) for z in scores]
        dbg['selected_action']=ACTIONS[idx]
        dbg['suppressed_last_failed_action']=suppressed
    return idx,{**dbg, 'v2_mode':mode,
                'v2_failed_similar_action_counts':[int(z) for z in failed_counts],
                'v2_extra_failure_penalties':[round(float(z),6) for z in penalties]}
