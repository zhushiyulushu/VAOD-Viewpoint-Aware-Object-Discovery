"""Test-only immutable task audit against the completed VAOD v4 freeze manifest.
This module never modifies model/policy or frozen data; failure means STOP.
"""
from __future__ import annotations
import collections, hashlib, json
from pathlib import Path

ROOT = Path.cwd()
FROZEN = Path('sensors_revision/outputs/checks/vaod_v4_frozen_protocol_20261018.json')
MASTER = Path('data/episodes/test_episodes.jsonl')
STEPS=(30,50,100,200,300)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): digest.update(b)
    return digest.hexdigest()

def readjson(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def jsonlines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
def require(ok,message):
    if not ok:raise RuntimeError('V4_TEST_PROTOCOL_BLOCKED: '+str(message))

def verify_master():
    require(FROZEN.is_file(),'frozen manifest absent')
    m=readjson(FROZEN)
    require(m.get('status')=='FROZEN' and m.get('version')=='VAOD_V4_FINAL_FREEZE_20261018','freeze header changed')
    require(m.get('protocol',{}).get('test_episodes')==800,'frozen test count changed')
    require(m.get('protocol',{}).get('max_steps')==300 and m.get('protocol',{}).get('progress_denominator')==30,'frozen horizon changed')
    require(sha(MASTER)==m['sha256'][str(MASTER)],'master Test file SHA256 differs from frozen test')
    rows=jsonlines(MASTER)
    require(len(rows)==800 and len({e['episode_id'] for e in rows})==800,'expected 800 distinct test tasks')
    scenes=collections.Counter(str(e['scene']) for e in rows)
    require(len(scenes)==20 and set(scenes.values())=={40},'expected 20 test scenes x 40 tasks')
    require(all(e.get('split','test')=='test' for e in rows),'not all master Test tasks are test split')
    required=('episode_id','scene','target_type','initial_position','initial_rotation_y','initial_camera_horizon')
    require(all(all(k in e for k in required) for e in rows),'Test episode initial-state schema differs from validated v4 evaluator')
    return m,rows

def verify_shard(path):
    m,master=verify_master()
    subset=jsonlines(path)
    ref={e['episode_id']:e for e in master}
    ids=[e['episode_id'] for e in subset]
    require(len(subset)>0 and len(ids)==len(set(ids)),'shard empty or duplicate IDs')
    require(all(e['episode_id'] in ref and e==ref[e['episode_id']] for e in subset),'shard differs from frozen master episode')
    scenes={e['scene'] for e in subset}
    require(all(sum(e['scene']==s for e in subset)==40 for s in scenes),'shard must contain whole scenes')
    return subset
