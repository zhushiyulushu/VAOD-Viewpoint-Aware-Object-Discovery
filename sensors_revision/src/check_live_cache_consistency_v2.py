"""Live AI2-THOR vs cached graph: all five actions, fresh teleport for each.

This test is privileged ENVIRONMENT diagnostics only and does not execute or
train a navigation policy. Offline metadata/pose must never enter the policy.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from vaod.teacher.compute_teacher_values import build_transition_table, load_states, state_key
from vaod.utils.io import load_config
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.check_live_cache_consistency import event_pose
from vaod.thor.controller import make_controller, teleport_full


def angular_error(a, b):
    return abs((float(a)-float(b)+180.) % 360. - 180.)


def pose_error(live, expected):
    return max(abs(live['x']-float(expected.x)), abs(live['y']-float(expected.y)),
               abs(live['z']-float(expected.z))), angular_error(live['yaw'], expected.yaw), abs(live['horizon']-float(expected.horizon))


def select_rows(states, num_states, seed):
    rows = list(states.itertuples(index=False))
    rng = random.Random(seed)
    rng.shuffle(rows)
    chosen = []
    # Ensure all camera horizon boundaries are checked, when present.
    for h in sorted(set(int(x.horizon) for x in rows)):
        for r in rows:
            if int(r.horizon) == h and state_key(r) not in {state_key(x) for x in chosen}:
                chosen.append(r)
                break
    for row in rows:
        if len(chosen) >= num_states:
            break
        if state_key(row) not in {state_key(x) for x in chosen}:
            chosen.append(row)
    return chosen[:num_states]


def run(args):
    cfg = load_config(args.config)
    if set(cfg['task']['actions']) != set(ACTIONS):
        raise ValueError('Action definitions differ from policy')
    states = load_states(Path(args.viewpoint_dir)/args.scene)
    transitions = build_transition_table(states, cfg)
    key_to_row = {state_key(row): row for row in states.itertuples(index=False)}
    sampled = select_rows(states, args.num_states, args.seed)
    controller = make_controller(cfg, args.scene)
    results = []
    teleport_failures = 0
    try:
        for row in sampled:
            key = state_key(row)
            for action in ACTIONS:
                if len(results) >= args.max_checks:
                    break
                tp = teleport_full(controller, {'x':float(row.x), 'y':float(row.y), 'z':float(row.z)}, float(row.yaw), float(row.horizon))
                if not bool(tp.metadata.get('lastActionSuccess', False)):
                    teleport_failures += 1
                    results.append({'state_id':str(row.state_id), 'action':action, 'teleport_ok':False,
                                    'error':tp.metadata.get('errorMessage','')})
                    continue
                tp_err = pose_error(event_pose(tp), row)
                if tp_err[0] > args.position_tol or tp_err[1] > args.angle_tol or tp_err[2] > args.angle_tol:
                    teleport_failures += 1
                    results.append({'state_id':str(row.state_id), 'action':action,
                         'teleport_ok':False, 'error':'Teleport resulting pose differs from specified start pose',
                         'teleport_pose_error':tp_err})
                    continue
                nxt, cached_failed = transitions[key][action]
                evt = controller.step(action=action)
                live_failed = not bool(evt.metadata.get('lastActionSuccess', False))
                expected = key_to_row[nxt]
                err = pose_error(event_pose(evt), expected)
                pose_match = err[0] <= args.position_tol and err[1] <= args.angle_tol and err[2] <= args.angle_tol
                match = (cached_failed == live_failed) and pose_match
                results.append({'state_id':str(row.state_id), 'state_key':list(key), 'action':action,
                    'teleport_ok':True, 'cached_failed':cached_failed, 'live_failed':live_failed,
                    'cached_next':list(nxt), 'live_pose':event_pose(evt), 'pose_errors':err,
                    'pose_match':pose_match, 'action_success_match':cached_failed==live_failed,
                    'full_match':match, 'error':evt.metadata.get('errorMessage','')})
            if len(results) >= args.max_checks:
                break
    finally:
        controller.stop()
    valid = [r for r in results if r.get('teleport_ok')]
    mismatches = [r for r in valid if not r['full_match']]
    summary = {
        'purpose':'PRIVILEGED_LIVE_ENVIRONMENT_TRANSITION_DIAGNOSTIC',
        'scene':args.scene, 'config':args.config, 'num_samples':len(sampled),
        'attempted':len(results), 'teleport_failures':teleport_failures,
        'valid_action_checks':len(valid), 'full_match_count':len(valid)-len(mismatches),
        'full_match_rate':(len(valid)-len(mismatches))/len(valid) if valid else None,
        'action_success_match_rate':sum(r['action_success_match'] for r in valid)/len(valid) if valid else None,
        'mismatches':len(mismatches),
        'per_action':{a:{'checks':sum(r['action']==a for r in valid),
                         'mismatches':sum(r['action']==a for r in mismatches)} for a in ACTIONS},
        'records':results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}, ensure_ascii=False, indent=2))
    if args.strict and (not valid or mismatches or teleport_failures):
        raise SystemExit('LIVE_CACHE_GATE_FAILED (details saved to file)')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--viewpoint_dir', required=True)
    p.add_argument('--scene', default='FloorPlan21')
    p.add_argument('--num_states',type=int,default=16)
    p.add_argument('--max_checks',type=int,default=80)
    p.add_argument('--width',type=int,default=300)
    p.add_argument('--height',type=int,default=300)
    p.add_argument('--platform',default='CloudRendering')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--position_tol',type=float,default=0.01)
    p.add_argument('--angle_tol',type=float,default=1.0)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--out',required=True)
    run(p.parse_args())

if __name__ == '__main__':
    main()
