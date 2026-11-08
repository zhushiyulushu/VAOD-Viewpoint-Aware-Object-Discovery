"""Three original RGB-only ADAPTATIONS of published ideas, NOT official reproductions.
Frozen hand-specified rules. No online labels, simulator pose, depth, map, future view,
or evaluator metadata are permitted inside these policy classes.

EmbCLIP-feature: CLIP image/text features + reactive visual-potential heuristic.
CLIP-Nav-inspired: charged four-heading semantic scan + a short goal-directed advance.
CoW-RGB-inspired: OWL-ViT target localization + reactive map-free search.
None uses the original authors' published navigation controller.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from PIL import Image

ACTIONS=('MoveAhead','RotateLeft','RotateRight','LookUp','LookDown')

# Standalone, standard frozen CLIP encoder. No PanoNav/VAOD policy code is imported.
class CLIPSemanticEncoder:
    def __init__(self, model_path='openai/clip-vit-base-patch32',device='cuda',local_only=True):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch=torch
        self.dev=torch.device(device)
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
        self.processor=CLIPProcessor.from_pretrained(model_path,local_files_only=local_only)
        self.model=CLIPModel.from_pretrained(model_path,local_files_only=local_only).to(self.dev).eval()
        self.model_path=model_path
    def goal(self,target:str):
        txt='a clear photo of a '+target.replace('_',' ').lower()
        args=self.processor(text=[txt],return_tensors='pt',padding=True)
        with self.torch.inference_mode():
            v=self.model.get_text_features(**{k:x.to(self.dev) for k,x in args.items()})
            v=self.torch.nn.functional.normalize(v.float(),dim=-1)[0]
        return v.detach().cpu().numpy().astype(np.float32)
    def image(self,frame:np.ndarray):
        if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[-1]!=3 or frame.std()<.5:
            raise ValueError('Invalid live RGB image')
        args=self.processor(images=Image.fromarray(frame),return_tensors='pt')
        with self.torch.inference_mode():
            v=self.model.get_image_features(pixel_values=args['pixel_values'].to(self.dev))
            v=self.torch.nn.functional.normalize(v.float(),dim=-1)[0]
        return v.detach().cpu().numpy().astype(np.float32)


class BasePolicy:
    def __init__(self):
        self.completed=[];self.last_debug={}
    def update(self,action,ok):
        assert action in ACTIONS
        self.completed.append((action,bool(ok)))
    @property
    def num_steps(self):return len(self.completed)
    @property
    def failed_forward(self):return bool(self.completed and self.completed[-1][0]=='MoveAhead' and not self.completed[-1][1])

class EmbCLIPFeatureControl(BasePolicy):
    """Frozen CLIP feature reactive policy, not the trained EmbCLIP network."""
    def __init__(self,goal,encoder):
        super().__init__();self.encoder=encoder;self.goal_vec=encoder.goal(goal)
        self.last_score=None;self.stalled=0;self.forward_since_turn=0
        self.down=False;self.scan_cycle=0
    def choose(self,frame):
        sim=float(np.dot(self.encoder.image(frame),self.goal_vec))
        if self.last_score is not None:
            if sim <= self.last_score+0.002:self.stalled+=1
            else:self.stalled=max(0,self.stalled-1)
        self.last_score=sim
        if self.failed_forward:
            self.stalled+=2;self.forward_since_turn=0
            action='RotateRight'
        elif self.stalled>=3 or self.forward_since_turn>=5:
            self.stalled=0;self.forward_since_turn=0;self.scan_cycle+=1
            action='RotateLeft' if self.scan_cycle%2 else 'RotateRight'
        elif self.num_steps>0 and self.num_steps%27==0 and not self.down:
            self.down=True;action='LookDown'
        elif self.down and self.num_steps%27==1:
            self.down=False;action='LookUp'
        else:
            self.forward_since_turn+=1;action='MoveAhead'
        self.last_debug={'image_text_similarity':round(sim,6),'rule':'frozen_clip_feature_reactive','stalled':self.stalled}
        return action

class CLIPNavViewControl(BasePolicy):
    """Map-free language-target scan; unlike PanoNav no visual memory/novelty scoring."""
    def __init__(self,goal,encoder):
        super().__init__();self.encoder=encoder;self.goal_vec=encoder.goal(goal)
        self.phase='scan';self.sims=[];self.turns_pending=0;self.advance_remaining=0
        self.last_blocked_heading=None;self.heading_index=0
    def choose(self,frame):
        if self.phase=='scan':
            sim=float(np.dot(self.encoder.image(frame),self.goal_vec))
            self.sims.append(sim)
            if len(self.sims)<4:
                self.last_debug={'phase':'scan','similarity':round(sim,6)}
                return 'RotateRight'
            scores=np.asarray(self.sims,float)
            if self.last_blocked_heading is not None:scores[self.last_blocked_heading]-=0.10
            best=int(np.argmax(scores))
            self.sims=[];self.phase='align';self.turns_pending=best
            self.advance_remaining=2;self.heading_index=best
            self.last_debug={'phase':'select','best_heading':best,'similarity':round(sim,6)}
            return 'RotateRight'  # charged fourth heading, return to start orientation
        if self.phase=='align':
            if self.turns_pending>0:
                self.turns_pending-=1
                self.last_debug={'phase':'align','remaining':self.turns_pending}
                return 'RotateRight'
            self.phase='advance'
        if self.phase=='advance':
            if self.failed_forward:
                self.last_blocked_heading=self.heading_index
                self.phase='scan';return self.choose(frame)
            if self.advance_remaining>0:
                self.advance_remaining-=1;self.last_debug={'phase':'advance'}
                return 'MoveAhead'
            self.phase='scan';self.last_blocked_heading=None
            return self.choose(frame)
        raise RuntimeError(self.phase)

class OwlDetector:
    def __init__(self,folder,device='cuda'):
        import torch
        from transformers import OwlViTProcessor,OwlViTForObjectDetection
        self.torch=torch;self.dev=torch.device(device)
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
        self.proc=OwlViTProcessor.from_pretrained(folder,local_files_only=True)
        self.net=OwlViTForObjectDetection.from_pretrained(folder,local_files_only=True).to(self.dev).eval()
    def detect(self,frame,goal):
        if not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3:raise ValueError('RGB expected')
        phrase='a photo of a '+goal.replace('_',' ').lower()
        p=self.proc(text=[[phrase]],images=Image.fromarray(frame.astype('uint8')),return_tensors='pt')
        with self.torch.inference_mode():
            out=self.net(**{k:v.to(self.dev) for k,v in p.items()})
        post=self.proc.post_process_object_detection(out,threshold=0.18,target_sizes=self.torch.tensor([frame.shape[:2]]))[0]
        scores=post['scores'].detach().cpu().float().numpy()
        if not len(scores):return None
        j=int(scores.argmax());box=post['boxes'][j].detach().cpu().float().numpy()
        return {'confidence':float(scores[j]),'bbox':box.tolist(),
                'area_ratio':float(max(0,box[2]-box[0])*max(0,box[3]-box[1])/(frame.shape[0]*frame.shape[1]))}

class CoWRGBControl(BasePolicy):
    """OWL-ViT target localization + RGB-only reactive search; no FBE/depth/map."""
    def __init__(self,goal,detector):
        super().__init__();self.goal=goal;self.detector=detector
        self.last_detection=None;self.since_detection=99;self.search_phase=0;self.move_count=0
    def choose(self,frame):
        if self.num_steps%3==0 or self.since_detection<=2:
            self.last_detection=self.detector.detect(frame,self.goal)
            self.since_detection=0 if self.last_detection else self.since_detection+1
        if self.last_detection:
            det=self.last_detection;box=det['bbox'];width=frame.shape[1]
            cx=(box[0]+box[2])/(2*width)
            if cx<0.38:action='RotateLeft'
            elif cx>0.62:action='RotateRight'
            elif self.failed_forward:action='RotateRight'
            elif det['area_ratio']<0.10:action='MoveAhead'
            else:action='LookDown' if self.num_steps%2 else 'MoveAhead'
            self.last_debug={'phase':'owl_detection','confidence':round(det['confidence'],5),'bbox':box}
            return action
        if self.failed_forward:
            self.move_count=0;action='RotateRight'
        elif self.move_count<2:
            self.move_count+=1;action='MoveAhead'
        else:
            self.move_count=0;self.search_phase+=1
            action='RotateRight' if self.search_phase%3 else 'LookDown'
        self.last_debug={'phase':'no_detection_search'}
        return action

def make_policy(method,goal,model):
    if method=='embclip_feature':return EmbCLIPFeatureControl(goal,model)
    if method=='clipnav_view':return CLIPNavViewControl(goal,model)
    if method=='cow_rgb':return CoWRGBControl(goal,model)
    raise ValueError(method)
