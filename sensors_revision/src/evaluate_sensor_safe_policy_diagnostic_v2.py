"""Cached validation-only diagnostic with rich traces and opt-in action suppression.

The original evaluator and checkpoints are deliberately untouched.
Only sensor-safe history changes diagnostic action selection. Cache keys and
clear-visible truth are used strictly by the environment and trace, not policy.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from sensors_revision.src import evaluate_sensor_safe_policy as old
from sensors_revision.src.navigation_diagnostics_utils import choose_index
from sensors_revision.src.sensor_policy_interface import ACTIONS, PolicyObservation
from sensors_revision.src.train_clear_view_preference import history_vector
from vaod.teacher.compute_teacher_values import build_transition_table, load_states, state_key
from vaod.utils.io import load_config


def predict(torch, model, vocab, device, obs, feat, length, selection):
    if obs.target_type not in vocab:
        raise ValueError(f'Target {obs.target_type!r} missing from checkpoint vocabulary')
    inp = obs.to_model_inputs(history_length=length)
    a = torch.as_tensor(np.asarray(feat, dtype=np.float32).reshape(1, -1), device=device)
    t = torch.tensor([vocab.index(inp['target_type'])], device=device, dtype=torch.long)
    h = torch.as_tensor(history_vector(inp['recent_actions'], inp['recent_action_success'], length).reshape(1, -1), device=device)
    p = torch.tensor([[inp['progress']]], device=device, dtype=torch.float32)
    with torch.no_grad():
        logits, evidence = model(a, t, h, p)
        raw = logits[0].detach().cpu().tolist()
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
    ix, suppressed = choose_index(raw, ACTIONS, inp['recent_actions'], inp['recent_action_success'], selection)
    return ACTIONS[ix], suppressed, [round(x, 6) for x in raw], [round(x, 6) for x in probs]


def run(args):
    if args.split_name != 'val' or 'test' in str(args.episodes).lower():
        raise ValueError('Development diagnostic is limited to validation episodes')
    cfg = load_config(args.config)
    if set(cfg['task']['actions']) != set(ACTIONS):
        raise ValueError('Config actions do not match checkpoint policy action names')
    features = old.pd.read_parquet(args.features)
    feat_cols = old.feature_columns(features)
    feat_by_id = old.feature_by_key(features)
    feat_by_pose = old.state_id_by_pose(features)
    torch, model, vocab, device = old.load_policy(args.checkpoint, features, args.history_length, args.device)
    episodes = old.select_episodes(args.episodes, args.split_name)
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
    grouped = defaultdict(list)
    for ep in episodes:
        grouped[str(ep['scene'])].append(ep)
    episode_results, step_results = [], []
    for scene, eps in grouped.items():
        states = load_states(Path(args.viewpoint_dir) / scene)
        transitions = build_transition_table(states, cfg)
        clears = old.clear_targets_by_key(states)
        key_ids = old.state_id_by_key(states)
        for ep in eps:
            key = old.start_key_from_episode(ep, states)
            actions, feedback = [], []
            counts = Counter()
            counts[key] = 1
            first = 0 if ep['target_type'] in clears.get(key, set()) else None
            failed_streak = 0
            step_results.append({'episode_id': ep['episode_id'], 'step': 0, 'action': 'START',
                                 'state_key_before': list(key), 'state_key_after': list(key),
                                 'lastActionSuccess': True, 'clear_visible': first is not None})
            if first is None:
                for step in range(1, args.max_steps + 1):
                    before = key
                    sid = feat_by_pose.get((scene, json.dumps(list(key))))
                    if sid is None or (scene, sid) not in feat_by_id:
                        raise KeyError(f'Missing feature for {scene} pose {key}')
                    frow = feat_by_id[(scene, sid)]
                    feat = [float(getattr(frow, c)) for c in feat_cols]
                    obs = PolicyObservation(target_type=ep['target_type'], step_index=step,
                                            max_steps=args.max_steps, current_rgb_feature=tuple(feat),
                                            action_history=tuple(actions), action_success_history=tuple(feedback),
                                            safe_metadata={'source': 'cached_rgb_feature'})
                    action, suppressed, raw, probabilities = predict(torch, model, vocab, device, obs, feat, args.history_length, args.selection)
                    next_key, is_failed = transitions[before][action]
                    if next_key not in transitions:
                        raise AssertionError(f'Graph transition outside cache: {next_key}')
                    key = next_key
                    success = not is_failed
                    actions.append(action)
                    feedback.append(success)
                    failed_streak = (failed_streak + 1) if is_failed else 0
                    counts[key] += 1
                    is_clear = ep['target_type'] in clears.get(key, set())
                    step_results.append({'episode_id': ep['episode_id'], 'step': step,
                        'target_type': ep['target_type'], 'action': action, 'lastActionSuccess': success,
                        'state_key_before': list(before), 'state_key_after': list(key),
                        'state_id_before': key_ids[before], 'state_id_after': key_ids[key],
                        'logits': raw, 'probabilities': probabilities,
                        'suppressed_last_failed_action': suppressed,
                        'recent_actions': actions[-args.history_length:],
                        'recent_success': feedback[-args.history_length:],
                        'state_visit_count': counts[key], 'failed_streak': failed_streak,
                        'clear_visible': is_clear})
                    if is_clear:
                        first = step
                        break
            episode_results.append({'episode_id': ep['episode_id'], 'scene': scene,
                'target_type': ep['target_type'], 'success': first is not None,
                'first_discovery_step': first, 'max_steps': args.max_steps,
                'unique_graph_states_visited': len(counts), 'total_actions': len(actions),
                'failed_actions': sum(not x for x in feedback)})
    summary = old.summarize(episode_results, step_results)
    # Explicitly report the actually executed action budget, not only fixed legacy horizons.
    budget_success = [e for e in episode_results if e['success'] and e['first_discovery_step'] <= args.max_steps]
    summary[f'S@{args.max_steps}'] = len(budget_success) / max(1, len(episode_results))
    summary[f'PMean@{args.max_steps}'] = sum((e['first_discovery_step'] if e['success'] else args.max_steps + 1) for e in episode_results) / max(1, len(episode_results))
    summary.update({'selection': args.selection, 'config': args.config, 'executed_max_steps': args.max_steps,
                    'total_unique_state_visits_mean': sum(e['unique_graph_states_visited'] for e in episode_results)/max(1,len(episode_results))})
    out = old.ensure_revision_output_path(Path(args.out_dir) / 'dummy').parent
    for name, rows in (('episode_results.jsonl', episode_results), ('step_results.jsonl', step_results)):
        (out/name).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+'\n', encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--episodes', required=True)
    p.add_argument('--split_name', default='val')
    p.add_argument('--viewpoint_dir', required=True)
    p.add_argument('--features', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--history_length', type=int, default=8)
    p.add_argument('--max_steps', type=int, default=30)
    p.add_argument('--max_episodes', type=int, default=None)
    p.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    p.add_argument('--selection', choices=('argmax','suppress_last_failed'), default='argmax')
    run(p.parse_args())

if __name__ == '__main__':
    main()
