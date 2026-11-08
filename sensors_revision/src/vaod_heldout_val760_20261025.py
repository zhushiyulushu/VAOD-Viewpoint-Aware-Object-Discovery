"""Read-only audit of the actual pre-registered 19-scene Val760.

The GENERIC data/episodes/val_episodes.jsonl is intentionally NOT the task
source here: it is a different episode generation and cannot be used to
validate the heldout19 episode IDs. This module never selects by success.
"""
from __future__ import annotations
import collections
import hashlib
import json
from pathlib import Path

DEFAULT_ROOT = Path('/root/autodl-tmp/VAOD1/work')
SOURCE = 'sensors_revision/configs/heldout_val_v1/unseen19_s20261014.jsonl'
MANIFEST = 'sensors_revision/configs/heldout_val_v1/unseen19_s20261014.manifest.json'
GENERIC = 'data/episodes/val_episodes.jsonl'
SPLIT = 'data/splits/scene_split.json'
TEST = 'data/episodes/test_episodes.jsonl'
FREEZE = 'sensors_revision/outputs/checks/vaod_v4_frozen_protocol_20261018.json'
A1 = 'sensors_revision/outputs/runs_ablation/A1_no_coverage_val760_s42_w2_20261018'
SHARDS = (A1 + '/tasks_00.jsonl', A1 + '/tasks_01.jsonl')
FIELDS = ('episode_id','scene','target_type','initial_position','initial_rotation_y','initial_camera_horizon')

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):h.update(b)
    return h.hexdigest()

def jsonl(path: Path):
    if not path.is_file():raise RuntimeError(f'REQUIRED_SOURCE_MISSING: {path}')
    out=[]
    with path.open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: obj=json.loads(line)
                except ValueError as e:raise RuntimeError(f'INVALID_JSONL:{path}:{n}') from e
                if not isinstance(obj,dict):raise RuntimeError(f'NOT_JSON_OBJECT:{path}:{n}')
                out.append(obj)
    return out

def jsonfile(path: Path):
    if not path.is_file():raise RuntimeError(f'REQUIRED_MANIFEST_MISSING: {path}')
    return json.loads(path.read_text(encoding='utf-8'))

def fail(code,*parts):
    raise RuntimeError(code+':'+':'.join(map(str,parts)))

def get_canonical_val760(episodes_arg: str=SOURCE, root: Path | None=None):
    root = Path(root or DEFAULT_ROOT)
    if Path(episodes_arg).as_posix()!=SOURCE:
        fail('CANONICAL_VAL760_SOURCE_REQUIRED',episodes_arg)
    source = root/SOURCE
    items = jsonl(source)
    if len(items)!=760:fail('HELDOUT19_NOT_760',len(items))
    ids = [r.get('episode_id') for r in items]
    if len(set(ids))!=760 or None in ids:fail('HELDOUT19_DUPLICATE_OR_MISSING_ID')
    required = FIELDS + ('room_type','split','max_steps','initial_target_clear_visible')
    for k,row in enumerate(items):
        if not all(f in row for f in required):fail('HELDOUT_MISSING_FIELD',k)
        if row['split']!='val':fail('NON_VAL_SOURCE',k,row['split'])
        if row['max_steps']!=30:fail('BAD_ORIGINAL_BUDGET',k,row['max_steps'])
        if row['initial_target_clear_visible'] is not False:fail('CLEAR_START_IN_VALIDATION',k)
        if not isinstance(row['initial_position'],dict) or not all(x in row['initial_position'] for x in ('x','y','z')):
            fail('INVALID_POSE',k)
    rooms = collections.Counter(str(r['scene']) for r in items)
    if len(rooms)!=19 or set(rooms.values())!={40}:fail('HELDOUT_SCENE_COUNTS',dict(rooms))
    manifest = jsonfile(root/MANIFEST)
    checks = {'status':'PASS','scope':'unseen19','seed':20261014,'num_scenes':19,
              'episodes_per_scene':40,'total_episodes':760,
              'starts_are_not_already_clear':True,'does_not_prescreen_oracle_reachable':True,
              'source_split':SPLIT}
    for field,value in checks.items():
        if manifest.get(field)!=value:fail('UNEXPECTED_HELDOUT_MANIFEST',field,manifest.get(field),value)
    if set(manifest.get('scenes',[]))!=set(rooms) or len(manifest.get('scenes',[]))!=19:
        fail('MANIFEST_SCENE_MISMATCH')
    stats = {r['scene']:r for r in manifest.get('scene_stats',[])}
    if set(stats)!=set(rooms):fail('MANIFEST_STAT_SCENE_MISMATCH')
    for scene in rooms:
        rows=[x for x in items if x['scene']==scene]
        if stats[scene]['num_episodes']!=40:fail('MANIFEST_BAD_SCENE_COUNT',scene)
        if collections.Counter(x['target_type'] for x in rows)!=stats[scene]['sampled_target_counts']:
            fail('MANIFEST_GOAL_FREQUENCIES_DIFFER',scene)
        if {x['room_type'] for x in rows}!={stats[scene]['room_type']}:
            fail('MANIFEST_ROOM_TYPE_DIFFER',scene)
    # This scene split is independent of episode ID and prevents train/test leakage.
    split=jsonfile(root/SPLIT)
    splitmap=split.get('splits',{})
    if not all(k in splitmap for k in ('train','val','test')):fail('SPLIT_SCHEMA_NOT_RECOGNIZED')
    scenes=lambda name: {x['scene'] for x in splitmap[name]}
    val_scenes=scenes('val')
    train_scenes=scenes('train');test_scenes=scenes('test')
    if len(val_scenes)!=20 or val_scenes-set(rooms)!={'FloorPlan21'}:
        fail('HELDOUT_NOT_CANONICAL_19_VAL_SCENES',sorted(val_scenes-set(rooms)))
    if set(rooms)&(train_scenes|test_scenes):fail('HELDOUT_TRAIN_TEST_SCENE_LEAKAGE')
    # Test master must still match its freeze manifest; it is never modified.
    test=jsonl(root/TEST)
    if len(test)!=800 or len({x.get('episode_id') for x in test})!=800:
        fail('TEST_MASTER_INVALID')
    tf=jsonfile(root/FREEZE)
    if tf.get('sha256',{}).get(TEST)!=sha(root/TEST):fail('FROZEN_TEST_MASTER_HASH_CHANGED')
    if set(rooms)&{x.get('scene') for x in test}:fail('VALIDATION_TEST_SCENE_OVERLAP')
    if set(ids)&{x.get('episode_id') for x in test}:fail('VALIDATION_TEST_ID_OVERLAP')
    # A1's task shards are independent evidence of actual prior Val760.
    ablation=[]
    for path in SHARDS:ablation.extend(jsonl(root/path))
    if len(ablation)!=760 or len({x.get('episode_id') for x in ablation})!=760:
        fail('A1_TASKS_NOT_760_UNIQUE',len(ablation))
    idx={r['episode_id']:r for r in items}
    for k,row in enumerate(ablation):
        rid=row['episode_id']
        if rid not in idx:fail('A1_ID_NOT_IN_PRE_REGISTERED_HELDOUT',rid)
        ref=idx[rid]
        for field in FIELDS:
            if row.get(field)!=ref.get(field):fail('A1_HELDOUT_FIELD_DIFFERS',k,rid,field)
    if set(idx)!=set(x['episode_id'] for x in ablation):fail('A1_SUBSET_MISMATCH')
    # Report the difference that caused the previous (incorrect) guard to fail.
    generic=root/GENERIC
    common=None;generic_count=None;generic_hash=None
    if generic.is_file():
        generic_rows=jsonl(generic)
        generic_count=len(generic_rows)
        generic_hash=sha(generic)
        common=len(set(ids)&{r.get('episode_id') for r in generic_rows})
    return items, {
        'source':'pre_registered_unseen19_heldout_val_v1',
        'heldout_jsonl':SOURCE,'heldout_jsonl_sha256':sha(source),
        'heldout_manifest':MANIFEST,'heldout_manifest_sha256':sha(root/MANIFEST),
        'scenes':19,'episodes_per_scene':40,'total':760,
        'matching_previous_A1_tasks':760,
        'a1_shard_hashes':{p:sha(root/p) for p in SHARDS},
        'generic_val_master_count':generic_count,
        'generic_val_master_sha256':generic_hash,
        'generic_val_master_episode_id_overlap':common,
        'generic_master_is_not_validation_source':True,
        'test_master_sha256':sha(root/TEST),
    }

if __name__=='__main__':
    tasks, report = get_canonical_val760()
    print('CANONICAL_HELDOUT_VAL760_VERIFIED',json.dumps(report,ensure_ascii=False,sort_keys=True),flush=True)
