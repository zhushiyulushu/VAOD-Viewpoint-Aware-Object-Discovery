"""Deterministic train-free persistent visual-state/action novelty correction.
No pose/metadata/map/test labels to the policy; only past RGB features and executed actions.
This is an exploratory recovery rule, not a learned future-view value model.
"""
from __future__ import annotations
import numpy as np
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.navigation_diagnostics_utils import choose_index
from sensors_revision.src.vaod_recovery_policy_v1 import rgb_revisit_cosine


def action_longmem_score(logits, failure_prob, current_feature, seen_features,
                         history, feedback, *, step, risk_scale=.35, loop_scale=.18,
                         memory_scale=.30, lookback=128, threshold=.995):
    scores=np.asarray(logits,dtype=np.float64).copy()
    risks=np.asarray(failure_prob,dtype=np.float64)
    if scores.shape!=(5,) or risks.shape!=(5,):raise ValueError('Require five action values')
    if not np.isfinite(scores).all() or not np.isfinite(risks).all() or np.any(risks<0) or np.any(risks>1):
        raise ValueError('Invalid model outputs')
    if len(seen_features)!=len(history) or len(history)!=len(feedback):
        raise ValueError('Feature-action history must align exactly')
    if step!=len(history)+1:raise ValueError('Step counter mismatch')
    if memory_scale<0 or lookback<16 or not (.8<threshold<1.):raise ValueError('Invalid memory settings')
    scores-=risk_scale*risks
    similarity=rgb_revisit_cosine(current_feature, seen_features)
    short_repeat=similarity>=.995
    if short_repeat and history:
        scores[ACTIONS.index(history[-1])]-=loop_scale
    # Not querying future states. Each visit is a pair (observed RGB, executed action).
    # If a visually similar state was previously visited, disfavor repeating the
    # same chosen action. Keep online and training/test firewalls unchanged.
    counts=np.zeros(5,dtype=np.int32)
    matched=0
    if step>30 and len(seen_features)>=5:
        end=len(seen_features)-3
        start=max(0,end-lookback)
        recent=seen_features[start:end]
        if recent:
            x=np.asarray(current_feature,dtype=np.float32).reshape(-1).copy()
            x/=max(float(np.linalg.norm(x)),1e-8)
            y=np.asarray(recent,dtype=np.float32)
            y/=np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-8)
            sims=y@x
            for i in np.flatnonzero(sims>=threshold):
                a=history[start+int(i)]
                if a in ACTIONS:
                    counts[ACTIONS.index(a)]+=1
                    matched+=1
        # A conservative saturating penalty avoids unbounded preference changes.
        scores-=memory_scale*np.minimum(counts,4)/4.
    idx,suppressed=choose_index(scores.tolist(),ACTIONS,history,feedback,'suppress_last_failed')
    info={'learned_failure_probabilities':[round(float(x),5) for x in risks],
          'rescored_logits':[round(float(x),6) for x in scores],
          'revisit_cosine':round(float(similarity),6),'visual_revisit_triggered':bool(short_repeat),
          'longmem_matched_prior_views':int(matched),
          'longmem_action_counts':[int(v) for v in counts],
          'longmem_memory_active':bool(step>30),
          'suppressed_last_failed_action':suppressed,'selected_action':ACTIONS[idx]}
    return idx,info
