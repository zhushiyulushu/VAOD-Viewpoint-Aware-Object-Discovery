"""Frozen test-only LIVE RGB learned-feasibility plus long-history rollout.

Reuses the existing, validated AI2THOR online evaluator components, preserving
its observer/evaluator metadata firewall, episode tasks, scoring and horizon.
No model access to Unity metadata, poses, graph states or future observations.
"""
from __future__ import annotations
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
import torch
from sensors_revision.src import evaluate_live_rgb_multibudget_v2 as orig
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_recovery_policy_v1 import load_feasibility
from sensors_revision.src.vaod_longmem_policy_v1 import action_longmem_score
from sensors_revision.src.vaod_budget300_metrics_v2 import extended_metrics


def run(args):
    if args.split_name!='test' or 'test' not in Path(args.episodes).name.lower() or 'runs_test' not in str(args.out_dir):
        raise ValueError('Frozen test-only runner requires test episode file and runs_test output')
    from sensors_revision.scripts.vaod_freeze_protocol_v1 import verify_frozen, validate_test_episodes
    verify_frozen(args.freeze_manifest)
    out=Path(args.out_dir)
    if out.exists():raise FileExistsError(f'Output directory exists: {out}')
    eps=[dict(ep) for ep in orig.iter_jsonl(args.episodes)]
    validate_test_episodes(eps,Path(args.scene_split))
    if not eps:raise ValueError('Empty task list')
    if any(int(ep.get('max_steps',30)) not in (30,300) for ep in eps):raise ValueError('Unsupported task max_steps; stop and audit test episode format')
    if args.max_steps not in (100,200,300) or args.progress_denominator!=30:raise ValueError('Requires 100/200/300 rollout and frozen 30-step progress')
    # Test scene split is checked by validate_test_episodes; no validation scenes allowed
    cfg=orig.load_config(args.config)
    if tuple(cfg['task']['actions'])!=ACTIONS:raise ValueError('Actions not frozen')
    torch,model,vocab,dev,ck_args=orig.load_model(args.checkpoint,args.device,args.progress_denominator,args.history_length)
    encoder,transform,weights=orig.load_encoder(dev,torch)
    risk=load_feasibility(args.feasibility_checkpoint,dev,torch)
    out.mkdir(parents=True)
    steps=[]; ep_results=[]; controller=None; prev_scene=None
    try:
        with (out/'step_results.jsonl').open('w',encoding='utf-8') as sf, (out/'episode_results.jsonl').open('w',encoding='utf-8') as ef:
            for ei,ep in enumerate(eps,1):
                scene=str(ep['scene']);goal=str(ep['target_type'])
                if prev_scene!=scene:
                    if controller is not None:controller.stop()
                    controller=orig.make_controller(cfg,scene);prev_scene=scene
                event=orig.teleport_full(controller,ep['initial_position'],float(ep['initial_rotation_y']),float(ep['initial_camera_horizon']))
                if not event.metadata.get('lastActionSuccess',False):raise RuntimeError(f'Teleport failed: {ep["episode_id"]}')
                orig.verify_start(event,ep)
                history=[];feedback=[];seen=[];first=None
                clear,*_=orig.is_clear_visible(event,goal,cfg)
                if clear:first=0
                start={'episode_id':ep['episode_id'],'step':0,'action':'START','lastActionSuccess':True,
                       'clear_visible':bool(clear),'evaluator_only_pose':orig.evaluator_pose(event)}
                sf.write(json.dumps(start)+'\n');steps.append(start)
                if first is None:
                    for step in range(1,args.max_steps+1):
                        feature=orig.encode_live_frame(event,encoder,transform,dev,torch)
                        _,base_dbg=orig.choose_live_action(torch,model,vocab,dev,goal,feature,step,
                            args.progress_denominator,history,feedback,args.history_length,'argmax')
                        with torch.inference_mode():
                            fprob=torch.sigmoid(risk(torch.from_numpy(feature.reshape(1,-1)).to(dev)))[0].cpu().numpy()
                        idx,dbg=action_longmem_score(base_dbg['logits'],fprob,feature,seen,history,feedback,
                            step=step,risk_scale=args.risk_scale,loop_scale=args.loop_scale,
                            memory_scale=args.memory_scale,lookback=args.memory_lookback,threshold=args.memory_similarity)
                        seen.append(feature)
                        action=ACTIONS[idx]
                        event=controller.step(action=action)
                        ok=bool(event.metadata.get('lastActionSuccess',False))
                        history.append(action);feedback.append(ok)
                        clear,_,_,_,reason=orig.is_clear_visible(event,goal,cfg)
                        rec={'episode_id':ep['episode_id'],'step':step,'action':action,'lastActionSuccess':ok,
                             'clear_visible':bool(clear),'evaluator_only_pose':orig.evaluator_pose(event),
                             'evaluator_only_clear_reason':reason,**base_dbg,**dbg}
                        sf.write(json.dumps(rec,ensure_ascii=False)+'\n');steps.append(rec)
                        if clear:first=step;break
                er={'episode_id':ep['episode_id'],'scene':scene,'target_type':goal,'success':first is not None,
                    'first_discovery_step':first,'max_steps':args.max_steps,'executed_actions':len(history),
                    'failed_actions':sum(not x for x in feedback)}
                ef.write(json.dumps(er,ensure_ascii=False)+'\n');ef.flush();sf.flush();ep_results.append(er)
                print(f'[{ei}/{len(eps)}] {scene} {goal} success={er["success"]} step={first} failures={er["failed_actions"]}',flush=True)
    finally:
        if controller is not None:controller.stop()
    summary=orig.result_summary(ep_results,steps,args.max_steps)
    summary.update(extended_metrics(ep_results,args.max_steps))
    summary.update({'status':'COMPLETE','protocol':'LIVE_AI2THOR_FRESH_RGB_ONLY',
        'method':'TRAIN80_RGB_long_history_state_action_exploration_candidate_v1' ,
        'policy_mode':'risk_loop_longmem','risk_scale':args.risk_scale,'loop_scale':args.loop_scale,
        'selection':'suppress_last_failed_plus_learned_risk_plus_longRGB_action_memory',
        'memory_scale':args.memory_scale,'memory_lookback':args.memory_lookback,'memory_similarity':args.memory_similarity,
        'evaluation_split':'test','checkpoint':args.checkpoint,'feasibility_checkpoint':args.feasibility_checkpoint,
        'num_episodes':len(ep_results),'executed_max_steps':args.max_steps,'training_progress_denominator':args.progress_denominator,
        'policy_inputs':['current_live_rgb_resnet18','goal_category','executed_action_history','action_success_history','recent_RGB_features','historical_RGB_action_pairs','progress_clamped'],
        'privileged_simulator_metadata_to_policy':False,'evaluation_success':'EVALUATOR_PRIVATE_clear_bbox',
        'created_utc':datetime.now(timezone.utc).isoformat()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['S@30','S@50','S@100',f'S@{args.max_steps}','failed_action_rate','num_episodes','status']}),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='sensors_revision/configs/vaod_cloud_pilot.yaml')
    p.add_argument('--checkpoint',default='sensors_revision/outputs/models/train80_pref_only_s42_v1/checkpoint.pt')
    p.add_argument('--feasibility_checkpoint',default='sensors_revision/outputs/models/train80_feasibility_s42_v1/checkpoint.pt')
    p.add_argument('--episodes',default='data/episodes/test_episodes.jsonl')
    p.add_argument('--scene_split',default='data/splits/scene_split.json')
    p.add_argument('--split_name',default='test',choices=('test',))
    p.add_argument('--out_dir',required=True)
    p.add_argument('--max_steps',type=int,default=100)
    p.add_argument('--progress_denominator',type=int,default=30)
    p.add_argument('--history_length',type=int,default=8)
    p.add_argument('--freeze_manifest',default='sensors_revision/outputs/checks/longmem_frozen_protocol_v1.json')
    p.add_argument('--memory_scale',type=float,default=.30)
    p.add_argument('--memory_lookback',type=int,default=128)
    p.add_argument('--memory_similarity',type=float,default=.995)
    p.add_argument('--risk_scale',type=float,default=.35)
    p.add_argument('--loop_scale',type=float,default=.18)
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cuda')
    a=p.parse_args()
    if (a.risk_scale,a.loop_scale,a.memory_scale,a.memory_lookback,a.memory_similarity)!=(.35,.18,.30,128,.995):raise ValueError('Frozen final parameters mismatch')
    if a.max_steps!=300 or a.progress_denominator!=30 or a.history_length!=8:raise ValueError('Frozen action budget/progress/history mismatch')
    if Path(a.episodes).as_posix()!='data/episodes/test_episodes.jsonl':raise ValueError('Frozen test episode path mismatch')
    if Path(a.scene_split).as_posix()!='data/splits/scene_split.json':raise ValueError('Frozen split file mismatch')
    if a.checkpoint!='sensors_revision/outputs/models/train80_pref_only_s42_v1/checkpoint.pt' or a.feasibility_checkpoint!='sensors_revision/outputs/models/train80_feasibility_s42_v1/checkpoint.pt':raise ValueError('Frozen model paths mismatch')
    run(a)
if __name__=='__main__':main()
