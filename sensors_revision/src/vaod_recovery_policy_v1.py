"""Frozen policy-safe action re-ranking, with train-only learned failure risk.

Never reads Unity pose or target metadata. Returns a score for each candidate
primitive action before executing it. Loop signal is from *previous RGBs only*.
"""
from __future__ import annotations
import numpy as np
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.navigation_diagnostics_utils import choose_index


def rgb_revisit_cosine(current, previous, lookback=12):
    """Prior features omit current; exclude immediate predecessor when possible."""
    if len(previous)<3:return 0.0
    old=previous[-lookback:-1]
    if not old:return 0.0
    x=np.asarray(current,np.float32)
    x=x/(max(float(np.linalg.norm(x)),1e-8))
    y=np.asarray(old,np.float32); yn=np.linalg.norm(y,axis=1,keepdims=True).clip(min=1e-8)
    return float(max((y/yn)@x))


def action_recovery_score(logits, failure_prob, current_feature, seen_features,
                          history, feedback, mode='risk_loop', risk_scale=.35,
                          loop_scale=.18, revisit_threshold=.995):
    values=np.asarray(logits,dtype=np.float64).copy()
    risks=np.asarray(failure_prob,dtype=np.float64)
    if values.shape!=(len(ACTIONS),) or risks.shape!=values.shape:
        raise ValueError('Wrong five-action score/feasibility shape')
    if not np.isfinite(values).all() or not np.isfinite(risks).all() or (risks<0).any() or (risks>1).any():
        raise ValueError('Nonfinite/out-of-range policy numbers')
    if mode not in ('risk_only','risk_loop'):raise ValueError('invalid mode')
    if not(len(history)==len(feedback)):raise ValueError('Action history mismatch')
    values-=risk_scale*risks
    similarity=rgb_revisit_cosine(current_feature,seen_features)
    repeat=bool(mode=='risk_loop' and similarity>=revisit_threshold)
    if repeat and history and history[-1] in ACTIONS:
        values[ACTIONS.index(history[-1])]-=loop_scale
    idx,suppressed=choose_index(values.tolist(),ACTIONS,history,feedback,'suppress_last_failed')
    info={'learned_failure_probabilities':[round(float(v),5) for v in risks],
          'rescored_logits':[round(float(v),6) for v in values],
          'revisit_cosine':round(similarity,6),'visual_revisit_triggered':repeat,
          'suppressed_last_failed_action':suppressed,'selected_action':ACTIONS[idx]}
    return idx,info


def load_feasibility(checkpoint,device,torch):
    from sensors_revision.src.train_feasibility_train80_v1 import create_model_class
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if tuple(payload['actions'])!=ACTIONS or payload['feature_dim']!=512 or payload['model_family']!='RGB_action_failure_v1':
        raise ValueError('Unrecognized trained risk model')
    model=create_model_class()(int(payload['hidden'])).to(device).eval()
    model.load_state_dict(payload['model_state'],strict=True)
    return model
