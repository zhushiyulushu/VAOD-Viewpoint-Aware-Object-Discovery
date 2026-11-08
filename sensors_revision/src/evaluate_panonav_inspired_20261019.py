"""Fresh-RGB Test800 evaluator for *Panorama-Memory CLIP inspired* nonofficial baseline.

No oracle metadata goes to policy. Extra yaw/pitch views cost simulator actions.
"""
from __future__ import annotations
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from sensors_revision.src import evaluate_live_rgb_multibudget_v2 as orig
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_budget300_metrics_v2 import extended_metrics
from sensors_revision.src.vaod_v4_test_protocol_20261018 import verify_shard
from sensors_revision.src.vaod_panonav_inspired_20261019 import CLIPSemanticEncoder,PanoInspiredControl

def run(a):
    if a.max_steps!=300:raise ValueError('Only frozen 300-step protocol')
    eps=verify_shard(a.episodes)
    if not eps:raise RuntimeError('empty frozen shard')
    out=Path(a.out_dir)
    if out.exists():raise FileExistsError(str(out))
    cfg=orig.load_config(a.config)
    if tuple(cfg['task']['actions'])!=tuple(ACTIONS):raise RuntimeError('Frozen action mismatch')
    encoder=CLIPSemanticEncoder(a.model,a.device,local_only=True)
    out.mkdir(parents=True,exist_ok=False)
    all_ep=[];steps=[];ctrl=None;active_scene=None
    try:
        with (out/'episode_results.jsonl').open('w') as ef,(out/'step_results.jsonl').open('w') as sf:
            for index,ep in enumerate(eps,1):
                scene,goal=str(ep['scene']),str(ep['target_type'])
                if active_scene!=scene:
                    if ctrl is not None:ctrl.stop()
                    ctrl=orig.make_controller(cfg,scene);active_scene=scene
                event=orig.teleport_full(ctrl,ep['initial_position'],float(ep['initial_rotation_y']),float(ep['initial_camera_horizon']))
                if not event.metadata.get('lastActionSuccess',False):raise RuntimeError('Teleport failed '+str(ep['episode_id']))
                orig.verify_start(event,ep)
                agent=PanoInspiredControl(goal,encoder)
                clear,*_=orig.is_clear_visible(event,goal,cfg)
                first=0 if clear else None
                r={'episode_id':ep['episode_id'],'step':0,'action':'START','lastActionSuccess':True,'clear_visible':bool(clear),'evaluator_only_pose':orig.evaluator_pose(event)}
                sf.write(json.dumps(r)+'\n');steps.append(r)
                for step in range(1,301) if first is None else []:
                    frame=np.asarray(event.frame) # Only this RGB observation goes to agent
                    action=agent.choose(frame)
                    event=ctrl.step(action=action)
                    ok=bool(event.metadata.get('lastActionSuccess',False))
                    agent.update(action,ok)
                    clear,_,_,_,reason=orig.is_clear_visible(event,goal,cfg)
                    r={'episode_id':ep['episode_id'],'step':step,'action':action,'lastActionSuccess':ok,
                       'clear_visible':bool(clear),'evaluator_only_clear_reason':reason,'evaluator_only_pose':orig.evaluator_pose(event),
                       'policy_debug':agent.last_debug}
                    sf.write(json.dumps(r,ensure_ascii=False)+'\n');steps.append(r)
                    if clear:first=step;break
                e={'episode_id':ep['episode_id'],'scene':scene,'target_type':goal,'success':first is not None,
                   'first_discovery_step':first,'max_steps':300,'executed_actions':len(agent.completed),
                   'failed_actions':sum(not ok for _,ok in agent.completed)}
                ef.write(json.dumps(e,ensure_ascii=False)+'\n');ef.flush();sf.flush();all_ep.append(e)
                print('PANOMEM_EPI',index,len(eps),scene,goal,first,flush=True)
    finally:
        if ctrl is not None:ctrl.stop()
    metrics=orig.result_summary(all_ep,steps,300)
    metrics.update(extended_metrics(all_ep,300))
    metrics.update({'status':'COMPLETE','method':'PanoNav-inspired CLIP 4-view bounded-memory',
       'type':'AUTHOR_REIMPLEMENTATION_NONOFFICIAL_NOT_ORIGINAL_PANONAV',
       'split':'test','num_episodes':len(all_ep),'max_steps':300,
       'policy_inputs':['current_rgb','goal_text','own_action_feedback','bounded_rgb_memory'],
       'panorama': '4x90-degree real RotateRight actions; charged to budget',
       'semantic_encoder':a.model,'privileged_simulator_metadata_to_policy':False,
       'evaluation_success':'EVALUATOR_PRIVATE_clear_bbox',
       'created_utc':datetime.now(timezone.utc).isoformat()})
    (out/'summary.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
    print('PANOMEM_SHARD_PASS',len(all_ep),metrics['S@300'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',required=True);p.add_argument('--out_dir',required=True)
    p.add_argument('--model',default='openai/clip-vit-base-patch32')
    p.add_argument('--max_steps',type=int,default=300)
    p.add_argument('--device',default='cuda')
    p.add_argument('--config',default='sensors_revision/configs/vaod_cloud_pilot.yaml')
    run(p.parse_args())
if __name__=='__main__':main()
