"""Train-only, RGB-only 5-action physical failure prediction for iTHOR single-room VAOD.

No validation/test states or future metadata are used for training. Graph-derived
failed_actions_json is a TRAIN label, never a policy input.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import numpy as np

from sensors_revision.src.sensor_policy_interface import ACTIONS


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def create_model_class():
    import torch
    class FeasibilityNet(torch.nn.Module):
        def __init__(self, hidden=128):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.LayerNorm(512),
                torch.nn.Linear(512, hidden), torch.nn.ReLU(),
                torch.nn.Linear(hidden, hidden//2), torch.nn.ReLU(),
                torch.nn.Linear(hidden//2, len(ACTIONS)))
        def forward(self, x): return self.net(x)
    return FeasibilityNet


def collect_pairs(features, labels, fcols):
    """Match state features; deduplicate targets, assert equal failure mask at state."""
    from sensors_revision.src.train_clear_view_preference_v40 import infer_feature_by_offline_key
    pose_to_id = infer_feature_by_offline_key(features)
    states = {(str(r.scene), str(r.state_id)): r for r in features.itertuples(index=False)}
    pairs = {}
    missing = Counter()
    total = 0
    for rec in labels:
        total+=1
        if rec.get('split') != 'train': raise ValueError('Non-train label in TRAIN-only feasibility')
        scene=str(rec['scene']); key=(scene,json.dumps(rec['offline_state_key']))
        sid=pose_to_id.get(key)
        if sid is None:
            missing['missing_pose']+=1; continue
        feat=states.get((scene,sid))
        if feat is None:
            missing['missing_row']+=1;continue
        failed = json.loads(rec['failed_actions_json'])
        if any(a not in ACTIONS for a in failed): raise ValueError('unknown action label')
        mask=np.array([int(a in failed) for a in ACTIONS],np.float32)
        if key in pairs:
            if not np.array_equal(pairs[key][1],mask): raise ValueError('Inconsistent failure mask across targets at '+str(key))
        else:
            pairs[key]=(np.array([getattr(feat,c) for c in fcols],dtype=np.float32),mask,scene)
    if missing or not pairs: raise RuntimeError(f'Feature join failed {missing}, pairs {len(pairs)}')
    return pairs, total


def classwise_stats(p,y):
    result={}
    for i,a in enumerate(ACTIONS):
        truth=y[:,i]>.5;pred=p[:,i]>=.5
        tp=int((truth&pred).sum());fp=int((~truth&pred).sum());fn=int((truth&~pred).sum())
        result[a]={'positives':int(truth.sum()),'precision_at_05':tp/max(tp+fp,1),
                   'recall_at_05':tp/max(tp+fn,1),'false_positive':fp}
    return result


def train(args):
    import torch
    import pandas as pd
    from sensors_revision.src.train_clear_view_preference_v40 import feature_columns
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    features=pd.read_parquet(args.features);labels=list(read_jsonl(args.labels))
    pairs,total=collect_pairs(features,labels,feature_columns(features))
    scenes=sorted({v[2] for v in pairs.values()})
    if len(scenes)!=80: raise ValueError(f'Expected 80 TRAIN scenes, got {len(scenes)}')
    scene_split=json.loads(Path(args.scene_split).read_text(encoding='utf-8'))['splits']
    allowed={r['scene'] if isinstance(r,dict) else r for r in scene_split['train']}
    assert set(scenes)==allowed, 'Train scene coverage mismatch'
    rng=random.Random(args.seed); rng.shuffle(scenes)
    held=set(scenes[:8]); train_s=set(scenes[8:]);
    rows=list(pairs.values()); x=np.stack([r[0] for r in rows]);y=np.stack([r[1] for r in rows])
    sc=np.array([r[2] for r in rows]); mask=np.array([s in held for s in sc]);
    if not np.isfinite(x).all() or not np.isin(y,[0.,1.]).all(): raise ValueError('bad values')
    tr_x=torch.from_numpy(x[~mask]);tr_y=torch.from_numpy(y[~mask]);
    va_x=torch.from_numpy(x[mask]);va_y=torch.from_numpy(y[mask]);
    if not len(va_x) or not len(tr_x): raise ValueError('bad group split')
    pos=tr_y.sum(0);neg=len(tr_y)-pos
    if int(pos.sum())==0: raise ValueError('No invalid-action positive examples in TRAIN labels')
    # Some actions (especially RotateLeft/RotateRight) can be valid at all sampled poses.
    # That is a legitimate all-negative class, not a reason to fail training.
    weights=(neg/pos.clamp(min=1)).clamp(min=1,max=15)
    model=create_model_class()(args.hidden).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    dl=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tr_x,tr_y),batch_size=args.batch_size,shuffle=True)
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train();loss_total=0;count=0
        for xb,yb in dl:
            xb=xb.to(args.device);yb=yb.to(args.device)
            logits=model(xb)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,yb,pos_weight=weights.to(args.device))
            opt.zero_grad();loss.backward();opt.step()
            loss_total+=loss.item()*len(xb);count+=len(xb)
        model.eval()
        with torch.inference_mode():
            v_log=model(va_x.to(args.device));v_loss=torch.nn.functional.binary_cross_entropy_with_logits(v_log,va_y.to(args.device),pos_weight=weights.to(args.device)).item()
        history.append({'epoch':epoch,'train_loss':loss_total/count,'holdout_train_scene_loss':v_loss})
        print('EPOCH',epoch,'TRAIN',round(loss_total/count,5),'HOLDOUT_TRAIN_SCENE',round(v_loss,5),flush=True)
    with torch.inference_mode(): p=torch.sigmoid(model(va_x.to(args.device))).cpu().numpy()
    m=classwise_stats(p,va_y.numpy())
    out=Path(args.out_dir)
    if out.exists(): raise FileExistsError(f'Output already exists: {out}')
    out.mkdir(parents=True)
    ckpt=out/'checkpoint.pt'
    torch.save({'model_state':model.cpu().state_dict(),'hidden':args.hidden,'actions':tuple(ACTIONS),'feature_dim':512,'model_family':'RGB_action_failure_v1'},ckpt)
    payload=torch.load(ckpt,map_location='cpu',weights_only=True)
    clone=create_model_class()(args.hidden);clone.load_state_dict(payload['model_state'],strict=True)
    manifest={'status':'PASS','version':'train80_feasibility_v1','train_only':True,'source_labels':str(args.labels),
        'source_features':str(args.features),'num_raw_label_rows':total,'unique_train_states':len(pairs),
        'train_states':len(tr_x),'heldout_train_scene_states':len(va_x),
        'train_scenes':sorted(train_s),'heldout_train_scenes':sorted(held),
        'label_definition':'offline cached physical invalidity for each action, not goal distance',
        'classwise_heldout_train_scene':m,'history':history,
        'rgb_only_features':True,'checkpoint_reloaded':True,'created_utc':datetime.now(timezone.utc).isoformat()}
    (out/'train_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('TRAIN80_ACTION_FEASIBILITY_PASS',json.dumps({'unique_states':len(pairs),'classwise':m}),flush=True)


def main():
    p=argparse.ArgumentParser()
    c='sensors_revision/outputs/compiled/train80_v1'
    p.add_argument('--features',default=c+'/features.parquet')
    p.add_argument('--labels',default=c+'/labels.jsonl')
    p.add_argument('--scene_split',default='data/splits/scene_split.json')
    p.add_argument('--out_dir',default='sensors_revision/outputs/models/train80_feasibility_s42_v1')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--batch_size',type=int,default=512)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.epochs<1:raise ValueError('epochs must be >=1')
    train(args)
if __name__=='__main__':main()
