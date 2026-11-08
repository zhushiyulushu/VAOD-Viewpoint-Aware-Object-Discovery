#!/usr/bin/env python3
"""Read-only artifact-integrity checks for the frozen VAOD paper release.

Does not run any experiments, overwrite results, or claim complete reproduction.
"""
from __future__ import annotations
import argparse, hashlib, json, math, statistics, sys
from pathlib import Path

TASK_SHA='aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec'
SEEDS={42:.79375,7:.77,99:.81125}
BUDGETS=(30,50,100,200,300)
OOD={
    'vaod':(.5425,.6450,.7000),
    'random_feedback':(.3400,.4325,.5025),
    'scan_advance':(.2850,.3975,.4700),
    'panonav_inspired':(.3725,.4025,.4025),
    'embclip_ported':(.16,.16,.16),
    'clipnav_ported':(.3125,.3225,.3225),
    'cow_fbe_ported':(.2525,.2575,.2575),
}

def load(p:Path)->dict:
    if not p.is_file():raise RuntimeError('MISSING_FILE '+str(p))
    value=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(value,dict):raise RuntimeError('BAD_JSON_OBJECT '+str(p))
    return value

def approx(actual,expected,tol=.0001):
    try:
        value=float(actual)
        if value>1: value/=100
        return math.isclose(value,expected,rel_tol=0,abs_tol=tol)
    except (ValueError,TypeError):return False

def check(condition,label):
    if not condition: raise RuntimeError('FAIL '+label)
    print('PASS',label)

def verify(repo:Path,figure_optional=False):
    check((repo/'README.md').is_file(),'README_exists')
    for p in ('sensors_revision/src/vaod_coverage_policy_v4.py',
              'sensors_revision/src/evaluate_live_rgb_longmem_v4_test_frozen.py',
              'sensors_revision/src/train_clear_view_preference_v40.py',
              'sensors_revision/src/train_feasibility_train80_v1.py'):
        check((repo/p).is_file(),'VAOD_CODE_'+Path(p).name)
    rates={}
    for seed,expected in SEEDS.items():
        path=repo/f'results/ithor/main/seed_{seed}/summary.json'
        d=load(path)
        check(d.get('status')=='COMPLETE' and int(d.get('num_episodes',-1))==800 and int(d.get('seed',-1))==seed and approx(d.get('S@300'),expected), f'iTHOR_seed_{seed}')
        values=[float(d[f'S@{budget}']) for budget in BUDGETS]
        check(all(0 <= v <= 1 for v in values) and values==sorted(values),f'iTHOR_seed_{seed}_budgets_monotone')
        rates[seed]=d
        check((repo/f'results/training/seed_{seed}/loss_curve.csv').is_file(),f'training_loss_seed_{seed}')
    mean=statistics.mean(rates[s]['S@300']*100 for s in SEEDS)
    sd=statistics.stdev(rates[s]['S@300']*100 for s in SEEDS)
    check(abs(mean-79.16667)<.01 and abs(sd-2.0704)<.02,'iTHOR_three_seed_79.17_pm_2.07')
    a4=load(repo/'results/ithor/ablations/A4_no_action_feedback.json')
    check(a4.get('status')=='COMPLETE' and int(a4.get('num_episodes',-1))==760
          and approx(a4.get('S@300'),568/760),'A4_val760_S@300_74.74')
    ep=repo/'data/procthor_ood400/episodes.jsonl'
    check(ep.is_file() and hashlib.sha256(ep.read_bytes()).hexdigest()==TASK_SHA,'ProcTHOR_frozen_task_digest')
    for method,expected in OOD.items():
        d=load(repo/f'results/procthor_ood400/{method}.json')
        digest=d.get('master_task_sha256') or d.get('master_tasks_sha256')
        ok=(d.get('status')=='COMPLETE' and int(d.get('num_episodes',-1))==400 and digest==TASK_SHA and
            all(approx(d.get(f'S@{b}'), val) for b,val in zip((100,200,300),expected)))
        check(ok, 'ProcTHOR_400_'+method)
    if figure_optional:
        for name in ('fig3_final_loss_lines_success_bars_28pt.pdf', 'fig3_final_loss_lines_success_bars_28pt.png', 'fig3_final_data_provenance.json'):
            check((repo/'figures/outputs'/name).is_file(),'Fig3_'+name)
        record=load(repo/'figures/outputs/fig3_final_data_provenance.json')
        for rel,h in record.get('files',{}).items():
            p=repo/rel
            check(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h,'Fig3_provenance_'+rel)
    print('GITHUB_ARTIFACT_DATA_CHECK_PASS')
    print('NOTE: This does not verify redistribution permissions or complete install/runtime reproducibility.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--check-figure',action='store_true')
    args=parser.parse_args()
    try:verify(args.repo.resolve(),args.check_figure)
    except Exception as exc:
        print('STOP_PUBLICATION_CHECK',type(exc).__name__,str(exc),file=sys.stderr)
        raise SystemExit(2)
