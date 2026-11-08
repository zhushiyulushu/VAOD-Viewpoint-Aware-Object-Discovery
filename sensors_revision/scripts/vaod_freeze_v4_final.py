#!/usr/bin/env python3
"""Create/verify a read-only evidence manifest for frozen VAOD LongMem-v4.

Only writes a new manifest in sensors_revision/outputs/checks/ on --freeze.
Never modifies method, models, input episodes or experiment outputs.
Run from /root/autodl-tmp/VAOD1/work, with any Python >=3.8.
"""
import argparse
import ast
import collections
import datetime
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path.cwd()
PREFIX = pathlib.Path('sensors_revision')
VAL_DIR = PREFIX / 'outputs/runs_val/v4_relative_coverage_full_s42_w2_20261018'
OLD_DIR = PREFIX / 'outputs/runs_val/train80_longmem_unseen19_b300_s42_v1'
OLD_FREEZE = PREFIX / 'outputs/checks/longmem_frozen_protocol_v1.json'
FROZEN = PREFIX / 'outputs/checks/vaod_v4_frozen_protocol_20261018.json'
TEST_DIR_V1 = PREFIX / 'outputs/runs_test/train80_longmem_test800_b300_s42_v1'
V4_SOURCE_SHA256 = {'sensors_revision/scripts/vaod_v4_compare.py': '74d4dd37044f79e26cf082c4562bac9086ddef8afc59b19e04d911c55eab99d5', 'sensors_revision/scripts/vaod_v4_merge_shards.py': '54b6c8d2dd59969789e19bc5736d6bac8f5d7f337641814df1a9924d92b0a51b', 'sensors_revision/scripts/vaod_v4_preflight.py': 'b902600869909b71e794e5b94792c58d16cffb20685bb8e2f6be2603ca851210', 'sensors_revision/scripts/vaod_v4_run.sh': '892194b9dd6c2ae5f4229443a4a438fd2d437255c18d83f5201af89f0b9b5d03', 'sensors_revision/scripts/vaod_v4_shard_tasks.py': '8de0f258f6662e20c369d9ac4f1c3e2d9319bc4f4500af34277badd1e8f2e0b6', 'sensors_revision/src/evaluate_live_rgb_longmem_v4.py': '189babfd0259f76b25559ebc8c123b0e2cafadb53b3d9b6d4dd712152565a4ad', 'sensors_revision/src/vaod_coverage_policy_v4.py': '5223ec99c31d2fd56bf6edc8bf41bfc4568d22ca53334fc3b2eb1ce2326fcc6b', 'sensors_revision/tests/test_vaod_v4_policy.py': '352614f0a18ecf29d327201e02d7de9da3f603df1cc90c9e0fc894850f674045'}
V4_PRESET = {
    'activate_after_step':101, 'recent_success_forward':20, 'min_success_forward':12,
    'revisit_ratio_trigger':0.75, 'position_novelty_bonus':0.55,
    'turn_frontier_bonus':0.38, 'new_orientation_bonus':0.10,
    'new_pitch_bonus':0.22, 'risk_scale':0.35,'loop_scale':0.18,
    'memory_scale':0.30,'lookback':128,'threshold':0.995,
}
EXPECTED_SUCC = {30:368, 50:456, 100:544, 200:600, 300:615}
V1_SUCC = {30:366, 50:460, 100:531, 200:576, 300:602}
EXPECTED_ROOM_300 = {'kitchen':126, 'living_room':162, 'bedroom':140, 'bathroom':187}
COMMON_FILES = [
    'data/splits/scene_split.json',
    'data/episodes/test_episodes.jsonl',
    'sensors_revision/configs/heldout_val_v1/unseen19_s20261014.jsonl',
    'sensors_revision/configs/vaod_cloud_pilot.yaml',
    'sensors_revision/outputs/models/train80_pref_only_s42_v1/checkpoint.pt',
    'sensors_revision/outputs/models/train80_feasibility_s42_v1/checkpoint.pt',
    'sensors_revision/src/evaluate_live_rgb_multibudget_v2.py',
    'sensors_revision/src/vaod_longmem_policy_v1.py',
    'sensors_revision/src/vaod_recovery_policy_v1.py',
    'sensors_revision/src/vaod_budget300_metrics_v2.py',
    'sensors_revision/src/sensor_policy_interface.py',
    'sensors_revision/src/navigation_diagnostics_utils.py',
    'sensors_revision/src/train_clear_view_preference_v40.py',
    'src/vaod/thor/controller.py',
    'src/vaod/thor/visibility.py',
]

def require(condition, message):
    if not condition:
        raise RuntimeError('V4_FREEZE_FAIL: '+message)

def get(path):
    p=ROOT/pathlib.Path(path)
    require(p.is_file(), 'missing file: '+str(path))
    return p

def sha(path):
    h=hashlib.sha256()
    with get(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(get(path).read_text(encoding='utf-8'))

def jsonl(path):
    return [json.loads(line) for line in get(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def frozen_preset():
    p=get('sensors_revision/src/vaod_coverage_policy_v4.py')
    tree=ast.parse(p.read_text(encoding='utf-8'))
    items=[node for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='V4' for x in node.targets)]
    require(len(items)==1,'v4 preset is not one top-level V4 assignment')
    result=ast.literal_eval(items[0].value)
    require(result == V4_PRESET,'v4 preset has been modified')
    return result

def verify_full():
    require((ROOT/'sensors_revision').is_dir(),'run from experiment work root')
    original=load(OLD_FREEZE)
    require(original.get('status')=='FROZEN','v1 frozen status invalid')
    for name,want in original.get('files_sha256',{}).items():
        require(sha(name)==want, 'v1 frozen file has changed: '+name)
    for name,want in V4_SOURCE_SHA256.items():
        require(sha(name)==want, 'v4 source does not match accepted uploaded code: '+name)
    frozen_preset()
    for name in COMMON_FILES:
        get(name)
    rows=jsonl('sensors_revision/configs/heldout_val_v1/unseen19_s20261014.jsonl')
    require(len(rows)==760 and len({x['episode_id'] for x in rows})==760,'validation task size/IDs')
    require(len({x['scene'] for x in rows})==19,'validation scene count')
    require(all(x.get('split')=='val' and x.get('max_steps')==30 for x in rows),'validation episode metadata')
    test=jsonl('data/episodes/test_episodes.jsonl')
    require(len(test)==800 and len({x['episode_id'] for x in test})==800,'test must have 800 unique IDs')
    require(len({x['scene'] for x in test})==20,'test must have 20 scenes')
    require(all(v==40 for v in collections.Counter(x['scene'] for x in test).values()),'test must have 40 episodes per scene')
    summary=load(VAL_DIR/'summary.json')
    require(summary['status']=='COMPLETE' and summary['evaluation_split']=='val' and summary['num_episodes']==760,'v4 merged summary status')
    require(summary['policy_mode']=='risk_loop_longmem_v4_relative_coverage','v4 policy mode changed')
    require(summary['workers']==2 and summary['shard_sizes']==[400,360] and summary['mode']=='full','v4 workers/shards changed')
    for k,number in EXPECTED_SUCC.items():
        require(summary.get('successes_at_'+str(k))==number,'v4 success count mismatch at '+str(k))
        require(abs(summary['S@'+str(k)]-number/760)<1e-12,'v4 rate mismatch at '+str(k))
    require(summary['successes']==615 and summary.get('v4_active_actions')==14912 and summary.get('v4_overridden_actions')==3727,'v4 key summary')
    rooms={'kitchen':160,'living_room':200,'bedroom':200,'bathroom':200}
    for name,n in rooms.items():
        r=summary['per_room'][name]
        require(r['num_episodes']==n and round(r['S@300']*n)==EXPECTED_ROOM_300[name], 'room mismatch '+name)
    old=load(OLD_DIR/'summary.json')
    require(old.get('num_episodes')==760,'v1 summary episode count')
    for k,number in V1_SUCC.items():
        require(old.get('successes_at_'+str(k))==number,'v1 success count at '+str(k))
    manifest=load(VAL_DIR/'manifest.json')
    require(manifest.get('count')==760 and manifest.get('workers')==2 and manifest.get('shard_sizes')==[400,360],'v4 shard manifest invalid')
    require(manifest.get('master_tasks_sha256')==sha('sensors_revision/configs/heldout_val_v1/unseen19_s20261014.jsonl'),'task hash in v4 manifest')
    combined=[]
    result_files=[str(VAL_DIR/'summary.json'),str(VAL_DIR/'manifest.json')]
    for i in range(2):
        d=VAL_DIR/'workers'/('shard_%02d'%i)
        task=VAL_DIR/('tasks_%02d.jsonl'%i)
        eps=d/'episode_results.jsonl'
        steps=d/'step_results.jsonl'
        worker_sum=d/'summary.json'
        get(steps)
        get(worker_sum)
        ep_rows=jsonl(eps)
        task_rows=jsonl(task)
        require(len(ep_rows)==[400,360][i] and len(ep_rows)==len(task_rows),'v4 worker episode counts')
        require([x['episode_id'] for x in ep_rows]==[x['episode_id'] for x in task_rows],'worker task order mismatch')
        sw=load(worker_sum)
        require(sw['status']=='COMPLETE' and sw['evaluation_split']=='val' and sw['policy_mode']=='risk_loop_longmem_v4_relative_coverage','worker invalid')
        require(sw.get('v4_preset')==V4_PRESET,'worker preset inconsistent')
        require(sw.get('executed_max_steps')==300 and sw.get('training_progress_denominator')==30,'worker budget/denominator')
        require(sw.get('privileged_simulator_metadata_to_policy') is False,'worker policy inputs flagged privileged')
        combined.extend(ep_rows)
        result_files.extend([str(task),str(eps),str(steps),str(worker_sum)])
    ids={e['episode_id'] for e in combined}
    require(len(combined)==760 and len(ids)==760 and ids=={e['episode_id'] for e in rows},'merged unique episode IDs')
    by_budget={k:sum(e.get('success',False) and (e.get('first_discovery_step') is not None) and e['first_discovery_step']<=k for e in combined) for k in EXPECTED_SUCC}
    require(by_budget==EXPECTED_SUCC,'raw episodes do not reproduce cumulative success counts')
    old_eps=jsonl(OLD_DIR/'episode_results.jsonl')
    require(len(old_eps)==760 and {x['episode_id'] for x in old_eps}==ids,'v1 episode list mismatch')
    a={x['episode_id']:bool(x['success']) for x in old_eps}
    b={x['episode_id']:bool(x['success']) for x in combined}
    paired=collections.Counter('both' if a[k] and b[k] else 'old_only' if a[k] else 'new_only' if b[k] else 'neither' for k in ids)
    require(dict(paired)=={'both':583,'old_only':19,'new_only':32,'neither':126}, 'paired audit mismatch')
    for f in ('v4_paired_vs_v1.json','v4_paired_vs_v1.csv'):
        if get(VAL_DIR/f):
            result_files.append(str(VAL_DIR/f))
    # Include old test artifacts only as an explicitly separate historical v1 reference.
    test_ref=None
    if (ROOT/TEST_DIR_V1/'summary.json').is_file():
        t=load(TEST_DIR_V1/'summary.json')
        require(t.get('num_episodes')==800 and t.get('successes_at_300')==616,'historical v1 test reference inconsistent')
        test_ref={'policy':'LongMem-v1, NOT v4','episodes':800,'successes_at_300':616,'S@300':0.77}
    tracked=sorted(set(COMMON_FILES + list(original['files_sha256']) + list(V4_SOURCE_SHA256) +
                       [str(OLD_FREEZE),str(OLD_DIR/'summary.json'),str(OLD_DIR/'episode_results.jsonl'),
                        'sensors_revision/scripts/vaod_freeze_v4_final.py'] + result_files))
    hashes={name:sha(name) for name in tracked}
    return {
        'version':'VAOD_V4_FINAL_FREEZE_20261018',
        'status':'FROZEN',
        'scope':'METHOD_CODE_WEIGHTS_DATA_PROTOCOL_VALIDATION_REFERENCE',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'method_name':'VAOD LongMem-v4 Relative Coverage',
        'method_note':'Train80 learned target-conditional preference + learned feasibility + rule-based action-feedback integrated relative coverage',
        'new_trainable_network_in_v4':False,
        'first_v4_coverage_step':101,
        'relative_trace_warning':'Uses action-feedback inferred relative orientation/location trace; no Unity pose or map provided to policy; do not describe as no odometry/pose estimate.',
        'preset':V4_PRESET,
        'checkpoints':{
            'preference':'sensors_revision/outputs/models/train80_pref_only_s42_v1/checkpoint.pt',
            'feasibility':'sensors_revision/outputs/models/train80_feasibility_s42_v1/checkpoint.pt'},
        'protocol':{
            'environment':'AI2-THOR iTHOR single-room',
            'policy_observations':'live_RGB_target_category_past_actions_success_feedback_own_relative_trace',
            'actions':['MoveAhead','RotateLeft','RotateRight','LookUp','LookDown'],
            'success':'evaluator-private target metadata-visible AND valid 2D instance bbox',
            'max_steps':300,'progress_denominator':30,
            'validation_episodes':760,'validation_scenes':19,
            'test_episodes':800,'test_scenes':20,
            'val_task_manifest':'sensors_revision/configs/heldout_val_v1/unseen19_s20261014.jsonl',
            'test_task_manifest':'data/episodes/test_episodes.jsonl',
            'test_unseen_outcome_for_v4':True,
            'test_history_caveat':'v1 was evaluated on historical test scenes; new v4 must not present that as first-ever untouched test',
        },
        'validation':{'path':str(VAL_DIR),'seed':42,'workers':2,'successes_at':{str(k):v for k,v in EXPECTED_SUCC.items()},
                      'PMean_at_300':91.15,'per_room_successes_at_300':EXPECTED_ROOM_300,
                      'v4_active_actions':14912,'v4_overridden_actions':3727,
                      'v1_successes_at_300':602,'v4_new_only':32,'v1_only':19,'both':583,'both_fail':126},
        'previous_v1_test_for_context_only':test_ref,
        'sha256':hashes,
        'frozen_output_path':str(FROZEN),
        'do_not_reuse_v1_test_as_v4_test':True,
        'do_not_modify_code_or_weights_after_freeze':True,
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    require(a.freeze!=a.verify,'choose exactly one of --freeze or --verify')
    if a.freeze:
        require(not (ROOT/FROZEN).exists(),'freeze manifest already exists; use --verify')
        report=verify_full()
        get(FROZEN.parent/'longmem_frozen_protocol_v1.json')
        target=ROOT/FROZEN
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x',encoding='utf-8') as fp:
            json.dump(report,fp,indent=2,ensure_ascii=False)
            fp.write('\n')
        print('VAOD_V4_FINAL_FREEZE_PASS',target,'files',len(report['sha256']),flush=True)
    else:
        recorded=load(FROZEN)
        require(recorded.get('status')=='FROZEN' and recorded.get('version')=='VAOD_V4_FINAL_FREEZE_20261018','v4 frozen manifest status/version')
        for name,want in recorded.get('sha256',{}).items():
            require(sha(name)==want,'FROZEN_SHA256_CHANGED '+name)
        actual=verify_full()
        for field in ('preset','checkpoints','validation','protocol','new_trainable_network_in_v4'):
            require(actual[field]==recorded[field],'frozen field changed: '+field)
        print('VAOD_V4_FINAL_VERIFY_PASS',ROOT/FROZEN,'files',len(recorded['sha256']),flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('VAOD_V4_FINAL_FREEZE_BLOCKED',str(exc),file=sys.stderr)
        sys.exit(2)
