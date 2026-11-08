"""Unified fresh-AI2THOR val/test scorer for fixed action-feedback baselines.

Never passes target, RGB, simulator pose, metadata or clear_bbox to policy.
The evaluator alone accesses metadata to check task success.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from datetime import datetime,timezone
from sensors_revision.src import evaluate_live_rgb_multibudget_v2 as orig
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_budget300_metrics_v2 import extended_metrics
from sensors_revision.src.vaod_classic_control_policy_20261019 import ClassicControl, CONTROL_NAMES
from sensors_revision.src.vaod_v4_test_protocol_20261018 import verify_shard


def run(a):
    out=Path(a.out_dir)
    if out.exists():raise FileExistsError('Existing output '+str(out))
    if a.max_steps!=300 or a.split_name not in ('val','test'):
        raise ValueError('Frozen budget/split violation')
    if a.split_name=='test':
        eps=verify_shard(a.episodes)
    else:
        if 'test' in str(a.episodes).lower() or 'test' in str(out).lower():
            raise ValueError('Validation using test names/paths')
        eps=[dict(e) for e in orig.iter_jsonl(a.episodes)]
        if not eps or any(e.get('split')!='val' or int(e.get('max_steps',-1))!=30 for e in eps):
            raise RuntimeError('Unexpected val task set')
        orig.validate_val_scene_split(eps,Path(a.scene_split))
    cfg=orig.load_config(a.config)
    if tuple(cfg['task']['actions'])!=tuple(ACTIONS):raise ValueError('Action mismatch')
    if a.control not in CONTROL_NAMES:raise ValueError('Unknown control')
    out.mkdir(parents=True)
    eps_out=[];all_step=[];controller=None;prev_scene=None
    try:
        with (out/'episode_results.jsonl').open('w',encoding='utf-8') as efile, (out/'step_results.jsonl').open('w',encoding='utf-8') as sfile:
            for i,e in enumerate(eps,1):
                scene=str(e['scene']);goal=str(e['target_type'])
                if prev_scene!=scene:
                    if controller is not None:controller.stop()
                    controller=orig.make_controller(cfg,scene);prev_scene=scene
                event=orig.teleport_full(controller,e['initial_position'],float(e['initial_rotation_y']),float(e['initial_camera_horizon']))
                if not event.metadata.get('lastActionSuccess',False):raise RuntimeError('Teleport failed '+e['episode_id'])
                orig.verify_start(event,e)
                policy=ClassicControl(a.control,str(e['episode_id']))
                clear,*_=orig.is_clear_visible(event,goal,cfg)
                first=0 if clear else None
                rec={'episode_id':e['episode_id'],'step':0,'action':'START','lastActionSuccess':True,'clear_visible':bool(clear),'evaluator_only_pose':orig.evaluator_pose(event)}
                sfile.write(json.dumps(rec,ensure_ascii=False)+'\n');all_step.append(rec)
                if first is None:
                    for step in range(1,301):
                        # Policy sees only its own previous actions and success feedback.
                        action=policy.choose()
                        event=controller.step(action=action)
                        ok=bool(event.metadata.get('lastActionSuccess',False))
                        policy.update(action,ok)
                        clear,_,_,_,reason=orig.is_clear_visible(event,goal,cfg)
                        rec={'episode_id':e['episode_id'],'step':step,'action':action,'lastActionSuccess':ok,
                             'clear_visible':bool(clear),'evaluator_only_clear_reason':reason,'evaluator_only_pose':orig.evaluator_pose(event)}
                        sfile.write(json.dumps(rec,ensure_ascii=False)+'\n');all_step.append(rec)
                        if clear:first=step;break
                er={'episode_id':e['episode_id'],'scene':scene,'target_type':goal,'success':first is not None,
                    'first_discovery_step':first,'max_steps':300,'executed_actions':len(policy.completed),
                    'failed_actions':sum(not s for _,s in policy.completed)}
                efile.write(json.dumps(er,ensure_ascii=False)+'\n');efile.flush();sfile.flush();eps_out.append(er)
                print(f'[{i}/{len(eps)}] {scene} {goal} success={er["success"]} step={first}',flush=True)
    finally:
        if controller is not None:controller.stop()
    summ=orig.result_summary(eps_out,all_step,300)
    summ.update(extended_metrics(eps_out,300))
    summ.update({'status':'COMPLETE','method':a.control,'type':'AUTHOR_IMPLEMENTED_CLASSICAL_CONTROL_NOT_LITERATURE',
        'split':a.split_name,'num_episodes':len(eps_out),'evaluation_split':a.split_name,
        'privileged_simulator_metadata_to_policy':False,
        'policy_inputs':['executed_action_history','action_success_feedback'],
        'evaluation_success':'EVALUATOR_PRIVATE_clear_bbox','max_steps':300,
        'created_utc':datetime.now(timezone.utc).isoformat()})
    (out/'summary.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2)+'\n')
    print('CLASSIC_CONTROL_SHARD_PASS',a.control,a.split_name,len(eps_out),summ['S@300'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--control',required=True,choices=CONTROL_NAMES)
    p.add_argument('--split_name',required=True,choices=['val','test'])
    p.add_argument('--episodes',required=True)
    p.add_argument('--out_dir',required=True)
    p.add_argument('--max_steps',type=int,default=300)
    p.add_argument('--config',default='sensors_revision/configs/vaod_cloud_pilot.yaml')
    p.add_argument('--scene_split',default='data/splits/scene_split.json')
    run(p.parse_args())
if __name__=='__main__':main()
