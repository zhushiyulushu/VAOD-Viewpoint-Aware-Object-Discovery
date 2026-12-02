#!/usr/bin/env python3
"""Read-only consistency checks for the VAOD paper-aligned CSVs.

These checks verify that summary tables match available *released* VAOD run
summaries, OOD400 source summaries, and the frozen OOD task digest. They do
NOT reproduce original simulator experiments or missing baseline triplicates.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(name: str):
    path = ROOT / 'results' / 'paper' / name
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def require_close(actual, expected, tolerance=.0100001, description='metric'):
    if not math.isfinite(float(actual)) or abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError(f'{description}: expected {expected}, found {actual}')


def read_json(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def validate():
    main = {r['method']: r for r in table('ithor_test800_table2.csv')}
    assert len(main) == 7, 'Expected seven Table II methods'
    assert main['VAOD (ours)']['evaluation_repeats'] == '3'
    results = [read_json(f'results/ithor/main/seed_{seed}/summary.json') for seed in (7, 42, 99)]
    for k, header, sd_header in [('S@50','s50_mean_pct','s50_sd_pp'),('S@100','s100_mean_pct','s100_sd_pp'),('S@200','s200_mean_pct','s200_sd_pp'),('S@300','s300_mean_pct','s300_sd_pp')]:
        data = [100 * float(r[k]) for r in results]
        require_close(statistics.mean(data), main['VAOD (ours)'][header], description=f'VAOD {k} mean')
        require_close(statistics.stdev(data), main['VAOD (ours)'][sd_header], description=f'VAOD {k} sd')
    costs = [float(r['PMean@300']) for r in results]
    require_close(statistics.mean(costs), main['VAOD (ours)']['pmean300_mean_actions'], description='VAOD PMean mean')
    require_close(statistics.stdev(costs), main['VAOD (ours)']['pmean300_sd_actions'], description='VAOD PMean sd')

    ood = {r['method']: r for r in table('procthor_ood400_table3.csv')}
    mapping = {
        'VAOD (ours)':'vaod.json', 'Random Feedback':'random_feedback.json',
        'Scan-and-Advance':'scan_advance.json', 'PanoNav-inspired':'panonav_inspired.json',
        'EmbCLIP-adapted':'embclip_ported.json',
        'CLIP-Nav-adapted':'clipnav_ported.json',
        'CoW-adapted':'cow_fbe_ported.json',
    }
    assert set(ood) == set(mapping)
    for name, path in mapping.items():
        rec = read_json('results/procthor_ood400/' + path)
        for metric, column in [('S@100','s100_pct'),('S@200','s200_pct'),('S@300','s300_pct')]:
            require_close(100 * float(rec[metric]), ood[name][column], description=f'{name} {metric}')

    val = {r['variant']:r for r in table('val760_ablation_table4.csv')}
    aval = {
        'A1_no_coverage':'A1_no_coverage.json',
        'A2_no_rgb_longmem':'A2_no_rgb_longmem.json',
        'A3_no_feasibility':'A3_no_feasibility.json',
        'A4_no_action_feedback':'A4_no_action_feedback.json',
        'A5_rule_only':'A5_rule_only_internal_A6.json',
        'Full_VAOD':'full.json',
    }
    assert set(val) == set(aval)
    for name, path in aval.items():
        rec = read_json('results/ithor/ablations/' + path)
        for metric, column in [('S@50','s50_pct'),('S@100','s100_pct'),('S@300','s300_pct')]:
            require_close(100 * float(rec[metric]), val[name][column], description=f'{name} {metric}')
        require_close(100 * float(rec['failed_action_rate']), val[name]['failed_action_pct'], description=f'{name} failed action')

    p = ROOT / 'data/procthor_ood400/episodes.jsonl'
    assert p.is_file(), 'Frozen ProcTHOR task list missing'
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = 'aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec'
    assert digest == expected, f'OOD task manifest digest mismatch: {digest}'
    episodes = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(episodes) == 400
    assert len({int(r['house_index']) for r in episodes}) == 40
    assert len({r['target_type'] for r in episodes}) == 16

    cff = (ROOT / 'CITATION.cff').read_text(encoding='utf-8')
    assert 'given-names: Yuchen' in cff and 'family-names: Li' in cff
    print('VAOD_PAPER_ALIGNED_TABLES_PASS')
    print('NOTE: Validates released primary/OOD/ablation records; not missing baseline triplicate raw runs or human-rater data.')


if __name__ == '__main__':
    validate()
