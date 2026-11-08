"""Panorama+CLIP+bounded-memory *inspired control*, NOT original PanoNav.

Image-only inputs (plus target string and own executed-action feedback).
Four real RotateRight 90-degree actions per panorama, all charged to step budget.
No Unity metadata, pose, map, target coordinates, depth, detector or oracle.
"""
from __future__ import annotations
import collections
from typing import Iterable
import numpy as np
from PIL import Image

ACTIONS=('MoveAhead','RotateLeft','RotateRight','LookUp','LookDown')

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

class PanoInspiredControl:
    """Four-heading panorama, CLIP goal-matching, novelty penalized bounded memory.

    Scans four 90deg views and returns to same orientation with 4x real RotateRight.
    Then turns to most informative direction, moves 1..3 steps, scans again.
    Occasional downward look: charged LookDown and LookUp actions.
    """
    def __init__(self,goal:str,encoder,memory_capacity:int=48):
        self.encoder=encoder
        self.goal_vector=encoder.goal(goal)
        self.memory=collections.deque(maxlen=memory_capacity)
        self.state='scan'
        self.scanned=[]
        self.scan_cycles=0
        self.pending_turn=0
        self.move_budget=0
        self.completed=[]
        self.tilt_down=False
        self.last_move_failed=False
        self.failed_direction=None
        self.last_selected=None
        self.last_debug={}
    def _capture(self,frame):
        v=self.encoder.image(frame)
        similarity=float(np.dot(v,self.goal_vector))
        recent=list(self.memory)
        novelty=1-max(float(np.dot(v,r)) for r in recent) if recent else 1.0
        # fixed, disclosed coefficients, no validation fitting
        index=len(self.scanned)
        blocked=(index==self.failed_direction)
        score=similarity+0.15*novelty-(0.12 if blocked else 0.0)
        self.scanned.append((v,similarity,novelty,score))
    def choose(self,frame:np.ndarray):
        if self.state=='scan':
            self._capture(frame)
            if len(self.scanned)<4:
                self.last_debug={'phase':'scan','views':len(self.scanned)}
                return 'RotateRight'
            # image at 4th heading is included; final rotation returns to scan origin
            best=int(np.argmax([q[3] for q in self.scanned]))
            self.last_selected=best
            self.last_debug={'phase':'scan_complete','selected_heading':best,
                'goal_similarities':[round(x[1],5) for x in self.scanned],
                'direction_scores':[round(x[3],5) for x in self.scanned]}
            for q in self.scanned:self.memory.append(q[0])
            self.scanned=[]
            self.pending_turn=best
            self.move_budget=3
            self.state='route'
            self.scan_cycles+=1
            return 'RotateRight'
        if self.state=='route':
            if self.pending_turn>0:
                self.pending_turn-=1
                self.last_debug={'phase':'align','pending':self.pending_turn}
                return 'RotateRight'
            if self.move_budget<=0 or self.last_move_failed:
                self.state='reset';return self.choose(frame)
            self.move_budget-=1
            self.last_debug={'phase':'advance','steps_left':self.move_budget}
            return 'MoveAhead'
        if self.state=='reset':
            self.state='scan';self.failed_direction=self.last_selected if self.last_move_failed else None
            self.last_move_failed=False
            # Scan lower shelf/floor in one of every three cycles, charged actions.
            desired_down=(self.scan_cycles%3==2)
            if desired_down and not self.tilt_down:
                self.tilt_down=True
                self.last_debug={'phase':'tilt_down'}
                return 'LookDown'
            if not desired_down and self.tilt_down:
                self.tilt_down=False
                self.last_debug={'phase':'tilt_up'}
                return 'LookUp'
            return self.choose(frame)
        raise ValueError(self.state)
    def update(self,action:str,success:bool):
        if action not in ACTIONS:raise ValueError(action)
        self.completed.append((action,bool(success)))
        if action=='MoveAhead' and not success:
            self.last_move_failed=True

