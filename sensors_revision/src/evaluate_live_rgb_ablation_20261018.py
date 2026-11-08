"""Isolated final-method A1/A2/A3/A6 ablations, frozen iTHOR Val760 protocol.

Reuses production live AI2-THOR evaluator functions. The policy NEVER gets
Unity metadata, true pose, target coordinates or privileged occupancy.
"""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
import torch
from sensors_revision.src import evaluate_live_rgb_multibudget_v2 as orig
from sensors_revision.src.sensor_policy_interface import ACTIONS
from sensors_revision.src.vaod_recovery_policy_v1 import load_feasibility
from sensors_revision.src.vaod_coverage_policy_v4 import V4
from sensors_revision.src.vaod_ablation_policy_20261018 import VARIANTS,select_ablation
from sensors_revision.src.vaod_budget300_metrics_v2 import extended_metrics


def run(args):
    if args.split_name != 'val':
        raise ValueError('Ablation validation only. Test split disallowed.')
    if 'test' in args.episodes.lower() or 'test' in args.out_dir.lower():
        raise ValueError('Test input/output disallowed')
    out=Path(args.out_dir)
    if out.exists():raise FileExistsError('Do not overwrite previous ablation: '+str(out))
    eps=[dict(ep) for ep in orig.iter_jsonl(args.episodes) if ep.get('split',args.split_name)==args.split_name]
    if not eps or any(int(ep.get('max_steps',-1))!=30 for ep in eps):
        raise ValueError('Unexpected validation task list')
    if args.max_steps!=300 or args.progress_denominator!=30 or args.history_length!=8:
        raise ValueError('Frozen budget/history configuration mismatch')
    orig.validate_val_scene_split(eps,Path(args.scene_split))
    cfg=orig.load_config(args.config)
    if tuple(cfg['task']['actions'])!=ACTIONS:
        raise ValueError('Frozen action list mismatch')
    variant=args.variant
    if variant not in VARIANTS:raise ValueError('Unknown variant')
    dev=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    # For rule-only, do not load or execute any pretrained neural network.
    model=vocab=encoder=transform=risk=None
    if variant!='A6_rule_only':
        torch_module,model,vocab,dev,ck_args=orig.load_model(args.checkpoint,args.device,30,8)
        encoder,transform,_=orig.load_encoder(dev,torch_module)
        if variant!='A3_no_feasibility':
            risk=load_feasibility(args.feasibility_checkpoint,dev,torch_module)
    out.mkdir(parents=True)
    steps=[];results=[];controller=None;prev_scene=None
    try:
        with (out/'step_results.jsonl').open('w',encoding='utf-8') as sf, (out/'episode_results.jsonl').open('w',encoding='utf-8') as ef:
            for i,ep in enumerate(eps,1):
                scene=str(ep['scene']);goal=str(ep['target_type'])
                if prev_scene!=scene:
                    if controller is not None:controller.stop()
                    controller=orig.make_controller(cfg,scene);prev_scene=scene
                event=orig.teleport_full(controller,ep['initial_position'],float(ep['initial_rotation_y']),float(ep['initial_camera_horizon']))
                if not event.metadata.get('lastActionSuccess',False):
                    raise RuntimeError('Teleport failed: '+str(ep['episode_id']))
                orig.verify_start(event,ep)
                history=[];feedback=[];seen=[];first=None
                clear,*_=orig.is_clear_visible(event,goal,cfg)
                if clear:first=0
                start={'episode_id':ep['episode_id'],'step':0,'action':'START','lastActionSuccess':True,
                       'clear_visible':bool(clear),'evaluator_only_pose':orig.evaluator_pose(event)}
                sf.write(json.dumps(start)+'\n');steps.append(start)
                if first is None:
                    for step in range(1,args.max_steps+1):
                        base_dbg={}
                        if variant=='A6_rule_only':
                            feature=fprob=logits=None
                        else:
                            feature=orig.encode_live_frame(event,encoder,transform,dev,torch)
                            _,base_dbg=orig.choose_live_action(torch,model,vocab,dev,goal,feature,
                                 step,args.progress_denominator,history,feedback,args.history_length,'argmax')
                            logits=base_dbg['logits']
                            if risk is None:
                                # A3 removes both the risk model and its penalty.
                                fprob=[0.0]*len(ACTIONS)
                            else:
                                with torch.inference_mode():
                                    fprob=torch.sigmoid(risk(torch.from_numpy(feature.reshape(1,-1)).to(dev)))[0].cpu().numpy()
                        idx,dbg=select_ablation(variant,logits,fprob,feature,seen,history,feedback,step=step)
                        if feature is not None:seen.append(feature)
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
                ef.write(json.dumps(er,ensure_ascii=False)+'\n');ef.flush();sf.flush();results.append(er)
                print(f'[{i}/{len(eps)}] {scene} {goal} success={er["success"]} step={first}',flush=True)
    finally:
        if controller is not None:controller.stop()
    summary=orig.result_summary(results,steps,args.max_steps)
    summary.update(extended_metrics(results,args.max_steps))
    summary.update({'status':'COMPLETE','protocol':'LIVE_AI2THOR_FRESH_RGB_ONLY' if variant!='A6_rule_only' else 'AI2THOR_ACTION_FEEDBACK_ONLY',
        'method':'VAOD_FINAL_ABLATION','policy_mode':'final_ablation_'+variant,
        'ablation_variant':variant,'reference_v4_preset':V4,'evaluation_split':'val',
        'checkpoint':args.checkpoint if variant!='A6_rule_only' else None,
        'feasibility_checkpoint':args.feasibility_checkpoint if risk is not None else None,
        'num_episodes':len(results),'executed_max_steps':args.max_steps,
        'training_progress_denominator':args.progress_denominator,
        'policy_inputs':(['executed_actions','binary_action_feedback'] if variant=='A6_rule_only' else
             ['current_RGB_resnet18','goal_category','action_history','action_feedback','relative_trace']),
        'privileged_simulator_metadata_to_policy':False,'evaluation_success':'EVALUATOR_PRIVATE_clear_bbox',
        'v4_active_actions':sum(int(r.get('v4_active',False)) for r in steps),
        'v4_overridden_actions':sum(int(r.get('v4_overridden',False)) for r in steps),
        'created_utc':datetime.now(timezone.utc).isoformat()})
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ABLATION_SHARD_COMPLETE',variant,'episodes',len(results),'S@300',summary['S@300'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variant',required=True,choices=VARIANTS)
    p.add_argument('--config',default='sensors_revision/configs/vaod_cloud_pilot.yaml')
    p.add_argument('--checkpoint',default='sensors_revision/outputs/models/train80_pref_only_s42_v1/checkpoint.pt')
    p.add_argument('--feasibility_checkpoint',default='sensors_revision/outputs/models/train80_feasibility_s42_v1/checkpoint.pt')
    p.add_argument('--episodes',required=True)
    p.add_argument('--scene_split',default='data/splits/scene_split.json')
    p.add_argument('--split_name',default='val',choices=['val'])
    p.add_argument('--out_dir',required=True)
    p.add_argument('--max_steps',type=int,default=300)
    p.add_argument('--progress_denominator',type=int,default=30)
    p.add_argument('--history_length',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cuda')
    run(p.parse_args())
if __name__=='__main__': main()
