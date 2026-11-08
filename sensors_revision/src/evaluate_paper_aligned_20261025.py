"""Controlled validation/test evaluator for TWO *nonofficial* paper-inspired RGB-only adaptations.
Automatically resumes ONLY at fully logged episode boundaries; never modifies VAOD.
No test-set tuning or source-policy changes after looking at results.
"""
from __future__ import annotations
import argparse,json,hashlib,collections
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from sensors_revision.src import evaluate_live_rgb_multibudget_v2 as ev
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_budget300_metrics_v2 import extended_metrics
from sensors_revision.src.vaod_v4_test_protocol_20261018 import verify_shard
from sensors_revision.src.vaod_literature_adapted_policies_20261024 import (CLIPSemanticEncoder,OwlDetector)
from sensors_revision.src.paper_aligned_policies_20261025 import make_paper_policy

METHODS=('cow_gaze_v2','seq_clipnav_v2')
TYPES={'cow_gaze_v2':'AUTHOR_ADAPTED_OWLVIT_LOCALIZATION_WITH_VALID_GAZE_NOT_OFFICIAL_COW',
       'seq_clipnav_v2':'AUTHOR_ADAPTED_SEQ_CLIPNAV_GROUNDING_BACKTRACK_NOT_OFFICIAL_CLIPNAV'}

def jsonl(p):
    if not p.is_file():return []
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def log_lines(p,items):
    with p.open('a',encoding='utf-8') as f:
        for x in items:f.write(json.dumps(x,ensure_ascii=False)+'\n')
        f.flush()
def run(a):
    if a.method not in METHODS:raise ValueError(a.method)
    if a.max_steps!=300:raise ValueError('Frozen 300 actions only')
    source=Path(a.episodes)
    if a.split=='test':
        if a.limit:raise RuntimeError('Forbidden test subset evaluation')
        tasks=verify_shard(source)
    else:
        from sensors_revision.src.vaod_heldout_val760_20261025 import get_canonical_val760
        tasks, val_provenance = get_canonical_val760(a.episodes)
        if a.limit and a.limit != 2:
            raise RuntimeError('Validation debugging limit must be exactly 2')
        print('VALIDATION_PROVENANCE_PASS', json.dumps(val_provenance, sort_keys=True), flush=True)
    if not tasks:raise RuntimeError('No test episodes')
    if a.limit:
        if a.split!='val': raise RuntimeError('Subset evaluation only on Val760')
        tasks=tasks[:a.limit]
    root=Path(a.out_dir);summ=root/'summary.json'
    if summ.exists():raise FileExistsError('This output already complete, never overwrite: '+str(summ))
    if root.exists() and not a.resume:raise FileExistsError('Existing partial results: use --resume after review')
    if not root.exists():root.mkdir(parents=True)
    epfile=root/'episode_results.jsonl';stepfile=root/'step_results.jsonl'
    past=jsonl(epfile)
    want=[x['episode_id'] for x in tasks];have=[x['episode_id'] for x in past]
    if len(past)>len(tasks) or have!=want[:len(past)]:raise RuntimeError('Partial episode prefix mismatch: refuse resume')
    # A fully appended episode always implies its steps were committed first.
    step_rows=jsonl(stepfile)
    completed_step_ids={r['episode_id'] for r in step_rows if r.get('step')==0}
    if not all(r['episode_id'] in completed_step_ids for r in past):raise RuntimeError('Partial step trace corrupt')
    if step_rows:
        completed={e['episode_id'] for e in past}
        kept=[r for r in step_rows if r['episode_id'] in completed]
        if len(kept)!=len(step_rows):
            # Backup only the unfinished episode's traces (append-only evidence).
            orphan=step_rows[len(kept):]
            n=0
            while (root/f'orphan_steps_resume_{n:03d}.jsonl').exists():n+=1
            backup=root/f'orphan_steps_resume_{n:03d}.jsonl'
            backup.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in orphan),encoding='utf-8')
            stepfile.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept),encoding='utf-8')
    cfg=ev.load_config(a.config)
    if tuple(cfg['task']['actions'])!=tuple(ACTIONS):raise RuntimeError('Frozen action mismatch')
    if a.method=='cow_gaze_v2':
        model=OwlDetector(a.owl_dir,a.device)
    else:model=CLIPSemanticEncoder(a.clip_dir,a.device,local_only=True)
    ctrl=None;scene_previous=None
    try:
        for i,task in enumerate(tasks[len(past):],len(past)+1):
            scene=str(task['scene']);goal=str(task['target_type'])
            if scene!=scene_previous:
                if ctrl is not None:ctrl.stop()
                ctrl=ev.make_controller(cfg,scene);scene_previous=scene
            event=ev.teleport_full(ctrl,task['initial_position'],float(task['initial_rotation_y']),float(task['initial_camera_horizon']))
            if not event.metadata.get('lastActionSuccess'):raise RuntimeError('Invalid TeleportFull '+task['episode_id'])
            ev.verify_start(event,task)
            current,_a,*_b=ev.is_clear_visible(event,goal,cfg)
            if current:raise RuntimeError('Frozen start unexpectedly clear '+task['episode_id'])
            policy=make_paper_policy(a.method,goal,model)
            episode_trace=[{'episode_id':task['episode_id'],'step':0,'action':'START','lastActionSuccess':True,
                             'clear_visible':False,'evaluator_only_pose':ev.evaluator_pose(event)}]
            first=None
            for step in range(1,301):
                # The policy receives ONLY the RGB pixels, goal text, and its own interaction history.
                action=policy.choose(np.asarray(event.frame))
                if action not in ACTIONS:raise RuntimeError('Disallowed action '+str(action))
                event=ctrl.step(action=action)
                ok=bool(event.metadata.get('lastActionSuccess',False))
                policy.update(action,ok)
                clear,_,_,_,reason=ev.is_clear_visible(event,goal,cfg)
                episode_trace.append({'episode_id':task['episode_id'],'step':step,'action':action,
                   'lastActionSuccess':ok,'clear_visible':bool(clear),
                   'evaluator_only_clear_reason':reason,'evaluator_only_pose':ev.evaluator_pose(event)})
                if clear:first=step;break
            er={'episode_id':task['episode_id'],'scene':scene,'target_type':goal,'success':first is not None,
                'first_discovery_step':first,'max_steps':300,'executed_actions':len(policy.completed),
                'failed_actions':sum(not x[1] for x in policy.completed)}
            log_lines(stepfile,episode_trace);log_lines(epfile,[er])
            past.append(er)
            print('ADAPTED_EPI',a.method,i,'/',len(tasks),'scene',scene,'goal',goal,'first',first,flush=True)
    finally:
        if ctrl is not None:ctrl.stop()
    if len(past)!=len(tasks):raise RuntimeError('Incomplete run')
    records=jsonl(stepfile)
    stats=ev.result_summary(past,records,300)
    stats.update(extended_metrics(past,300))
    if a.split=="val":stats["validation_task_provenance"]=val_provenance
    stats.update({'status':'COMPLETE','method':a.method,'type':TYPES[a.method],
       'split':'val_smoke' if a.limit else a.split,'num_episodes':len(past),'max_steps':300,
       'policy_inputs':['current_rgb','target_text','own_action_feedback'],
       'privileged_simulator_metadata_to_policy':False,
       'evaluation_success':'EVALUATOR_PRIVATE_clear_bbox',
       'created_utc':datetime.now(timezone.utc).isoformat()})
    summ.write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('ADAPTED_SHARD_COMPLETE',a.method,'episodes',len(past),'S@300',stats['S@300'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--episodes',required=True);p.add_argument('--out_dir',required=True)
    p.add_argument('--max_steps',type=int,default=300);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--split',choices=('val','test'),required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--clip_dir',default='/root/autodl-tmp/VAOD1/panonav_clip_local')
    p.add_argument('--owl_dir',default='/root/autodl-tmp/VAOD1/work/sensors_revision/external_weights/CoW_OWLViT')
    p.add_argument('--config',default='sensors_revision/configs/vaod_cloud_pilot.yaml')
    run(p.parse_args())
if __name__=='__main__':main()
