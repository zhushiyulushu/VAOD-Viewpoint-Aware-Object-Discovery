"""Independent privileged OFFLINE cached-graph oracle diagnostic.

No training and no policy inference. Do not use privileged shortest paths as
online policy inputs or present oracle results as deployable model performance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vaod.teacher.compute_teacher_values import (
    INF, build_transition_table, load_states, shortest_distances_to_success, state_key
)
from vaod.utils.io import load_config
from sensors_revision.src.evaluate_sensor_safe_policy import start_key_from_episode, read_jsonl
from sensors_revision.src.build_preference_labels import parse_json_list


def run(args):
    cfg = load_config(args.config)
    episodes = read_jsonl(args.episodes)
    if any(e.get('split') == 'test' for e in episodes):
        raise ValueError('Test episodes prohibited in development oracle diagnosis')
    results = []
    for scene in sorted({str(e['scene']) for e in episodes}):
        states = load_states(Path(args.viewpoint_dir) / scene)
        transitions = build_transition_table(states, cfg)
        goal_states = {}
        for row in states.itertuples(index=False):
            for target in parse_json_list(row.clear_visible_targets_json):
                goal_states.setdefault(str(target), set()).add(state_key(row))
        cache = {}
        for ep in (e for e in episodes if e['scene'] == scene):
            target = str(ep['target_type'])
            start = start_key_from_episode(ep, states)
            goals = goal_states.get(target, set())
            if target not in cache:
                cache[target] = shortest_distances_to_success(transitions, goals) if goals else {}
            dist = cache[target].get(start, INF)
            path = []
            state = start
            if dist < INF:
                for _ in range(int(dist)):
                    current = cache[target][state]
                    valid = [(a, nxt) for a, (nxt, fail) in transitions[state].items()
                             if not fail and cache[target].get(nxt, INF) == current - 1]
                    if not valid:
                        raise AssertionError(f'No decreasing oracle action from {scene}:{state}:{target}')
                    action, nxt = valid[0]
                    path.append({'before': list(state), 'action': action, 'after': list(nxt)})
                    state = nxt
                assert state in goals
            results.append({
                'episode_id': ep['episode_id'], 'scene': scene, 'target': target,
                'num_clear_states': len(goals), 'start': list(start),
                'oracle_reachable': dist < INF, 'oracle_shortest_steps': int(dist) if dist < INF else None,
                'oracle_success_within_budget': bool(dist <= args.max_steps),
                'first_actions': path[:min(len(path), 12)],
            })
    report = {
        'label': 'PRIVILEGED_OFFLINE_DIAGNOSTIC_NOT_POLICY',
        'config': args.config, 'episodes': args.episodes, 'max_steps': args.max_steps,
        'num_episodes': len(results),
        'has_clear_states': sum(x['num_clear_states'] > 0 for x in results),
        'oracle_reachable_from_start': sum(x['oracle_reachable'] for x in results),
        'oracle_success_within_budget': sum(x['oracle_success_within_budget'] for x in results),
        'results': results,
    }
    out = Path(args.out)
    if 'test' in str(out).lower():
        raise ValueError('Refusing to write development diagnostic to test path')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--viewpoint_dir', required=True)
    p.add_argument('--episodes', required=True)
    p.add_argument('--max_steps', type=int, default=30)
    p.add_argument('--out', required=True)
    run(p.parse_args())

if __name__ == '__main__':
    main()
