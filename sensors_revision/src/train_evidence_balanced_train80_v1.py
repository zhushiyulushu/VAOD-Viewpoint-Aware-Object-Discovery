#!/usr/bin/env python3
"""TRAIN80 variant of balanced auxiliary-evidence supervision; unchanged model architecture.

Action preference samples remain identical to v40. Evidence RGB/goal pairs
come from independently sampled *train-only* success/non-success viewpoints.
The evidence task is TRAIN-only auxiliary regularization; its logits are NOT
used directly for navigation decisions in current evaluation code.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
from . import train_clear_view_preference_v40 as base
from .sensor_policy_interface import ACTIONS


def train(a):
    torch, DataLoader, _ = base.require_torch()
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    vocab = base.load_target_vocab(a.targets)
    feats = pd.read_parquet(a.features)
    labels = base.read_jsonl(a.labels)
    trajectories = base.read_jsonl(a.trajectories)
    samples, stats = base.build_samples_and_stats(features=feats,labels=labels,trajectories=trajectories,
        target_vocab=vocab, history_length=a.history_length, max_samples=None,strict_join=True,
        progress_denominator=a.progress_denominator)
    if len(samples) != 35610 or any(stats['strict_join_missing_counts'].values()):
        raise RuntimeError(f'Unrecognized preference dataset or missing join: {len(samples)}, {stats}')
    evidence = np.load(a.evidence_npz,allow_pickle=False)
    if evidence['target_vocab'].tolist() != vocab or int(evidence['scene_count'][0]) != 80:
        raise RuntimeError('Evidence target vocabulary or train scene count mismatch')
    evfeat = evidence['feature']; evgoal=evidence['target_index']; evvis=evidence['visible']; evclear=evidence['clear']
    n=len(evfeat)
    if evfeat.shape!=(n,512) or evgoal.shape!=(n,) or evvis.shape!=(n,) or evclear.shape!=(n,):
        raise RuntimeError('Bad evidence sample shapes')
    if not np.isfinite(evfeat).all() or np.any((evgoal<0)|(evgoal>=len(vocab))):
        raise RuntimeError('Bad evidence feature/goal values')
    if not np.all(np.isin(evvis,[0,1])) or not np.all(np.isin(evclear,[0,1])) or np.any(evclear>evvis):
        raise RuntimeError('Bad evidence binary targets')
    if not (100 <= evclear.sum() < n) or not (0.05 <= float(evclear.mean()) <= .9):
        raise RuntimeError('Missing/unbalanced clear-positive evidence')
    e_tensor = torch.utils.data.TensorDataset(
        torch.from_numpy(evfeat.copy()).float(),torch.from_numpy(evgoal.copy()).long(),
        torch.from_numpy(evvis.copy()).float().unsqueeze(1),torch.from_numpy(evclear.copy()).float().unsqueeze(1))
    pref_loader=DataLoader(base.make_dataset_class()(samples),batch_size=a.batch_size,shuffle=True)
    ev_loader=DataLoader(e_tensor,batch_size=a.batch_size,shuffle=True,drop_last=False)
    model=base.make_model_class()(512,len(vocab),a.history_length*(len(ACTIONS)+1),a.hidden_dim,'preference_aux').to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    out=base.ensure_revision_output_path(Path(a.out_dir)/'dummy').parent
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output exists and nonempty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for epoch in range(1,a.epochs+1):
        model.train(); sums={'loss':0.0,'pref':0.0,'evidence':0.0}; steps=0
        ev_iter=iter(ev_loader)
        for pb in pref_loader:
            try:
                xb,tb,vb,cb=next(ev_iter)
            except StopIteration:
                ev_iter=iter(ev_loader)
                xb,tb,vb,cb=next(ev_iter)
            pb={k:v.to(dev) for k,v in pb.items()}
            logits,_ = model(pb['feature'],pb['target_index'],pb['history'],pb['progress'])
            per_item=-(pb['preference']*torch.log_softmax(logits,dim=1)).sum(dim=1)
            w=pb['preference_weight'].clamp(min=0)
            pref_loss=(per_item*w).sum()/w.sum().clamp(min=1)
            xb=xb.to(dev);tb=tb.to(dev); vb=vb.to(dev); cb=cb.to(dev)
            zero_history=torch.zeros((len(xb),a.history_length*(len(ACTIONS)+1)),device=dev)
            zero_progress=torch.zeros((len(xb),1),device=dev)
            _,e_logits=model(xb,tb,zero_history,zero_progress)
            evidence_target=torch.cat([vb,cb],dim=1)
            evidence_loss=torch.nn.functional.binary_cross_entropy_with_logits(e_logits,evidence_target)
            loss=pref_loss+a.lambda_evidence*evidence_loss
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at epoch {epoch}')
            opt.zero_grad();loss.backward();opt.step()
            steps+=1
            for k,val in [('loss',loss),('pref',pref_loss),('evidence',evidence_loss)]:sums[k]+=float(val.detach().cpu())
        row={'epoch':epoch,**{k:v/steps for k,v in sums.items()}}
        rows.append(row)
        print('EPOCH',epoch,'PREF',round(row['pref'],6),'EVI',round(row['evidence'],6),'TOTAL',round(row['loss'],6),flush=True)
    with (out/'loss_curve.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','loss','pref','evidence']);writer.writeheader();writer.writerows(rows)
    ckpt=out/'checkpoint.pt'
    torch.save({'model_state':model.state_dict(),'target_vocab':vocab,'args':vars(a),'actions':ACTIONS},ckpt)
    try:
        payload=torch.load(ckpt,map_location='cpu',weights_only=True)
    except TypeError:
        payload=torch.load(ckpt,map_location='cpu')
    clone=base.make_model_class()(512,len(vocab),a.history_length*(len(ACTIONS)+1),a.hidden_dim,'preference_aux')
    clone.load_state_dict(payload['model_state'],strict=True)
    report={'status':'PASS','training_type':'action_preference_plus_balanced_evidence_auxiliary',
            'seed':a.seed,'num_samples':len(samples),'preference_count':len(samples),
            'evidence_count':n,'evidence_clear_positive_count':int(evclear.sum()),
            'evidence_visible_positive_count':int(evvis.sum()),'progress_denominator':a.progress_denominator,
            'model_type':'preference_aux','checkpoint_reloaded':True,
            'loss_first':rows[0]['loss'],'loss_last':rows[-1]['loss'],
            'lambda_evidence':a.lambda_evidence,'history_length':a.history_length,
            'evidence_supervision_uses_blank_history':True,
            'evidence_head_used_for_action_selection':False,
            'strict_join_missing_counts':stats['strict_join_missing_counts'],
            'checkpoint':str(ckpt),'created_utc':datetime.now(timezone.utc).isoformat(),
            'note':'Single-room per episode; all 80 scenes are TRAIN ONLY. No validation/test labels used for training.'}
    (out/'train_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('TRAIN80_EVIDENCE_PASS',json.dumps({k:report[k] for k in ['num_samples','evidence_count','evidence_clear_positive_count','checkpoint_reloaded']}),flush=True)


def main():
    p=argparse.ArgumentParser()
    c='sensors_revision/outputs/compiled/train80_v1'
    p.add_argument('--features',default=c+'/features.parquet')
    p.add_argument('--labels',default=c+'/labels.jsonl')
    p.add_argument('--trajectories',default=c+'/trajectories.jsonl')
    p.add_argument('--evidence_npz',default='sensors_revision/outputs/compiled/evidence_train80_v1.npz')
    p.add_argument('--targets',default='data/raw/target_types.json')
    p.add_argument('--out_dir',default='sensors_revision/outputs/models/train80_aux_balanced_s42_v1')
    p.add_argument('--model_type',default='preference_aux',choices=['preference_aux'])
    p.add_argument('--history_length',type=int,default=8)
    p.add_argument('--progress_denominator',type=int,default=30)
    p.add_argument('--hidden_dim',type=int,default=128)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch_size',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--weight_decay',type=float,default=0.0001)
    p.add_argument('--lambda_evidence',type=float,default=0.2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=p.parse_args()
    if args.progress_denominator != 30: raise ValueError('This 30-step frozen protocol requires 30')
    if args.epochs<1 or args.lambda_evidence<=0:raise ValueError('Invalid epochs or evidence loss weight')
    train(args)

if __name__=='__main__': main()
