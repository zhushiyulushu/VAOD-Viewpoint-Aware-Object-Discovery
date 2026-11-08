"""Two preregistered NON-LITERATURE action-feedback-only exploration controls.
Does not inspect target, observation pixels, simulator state or privileged metadata.
"""
import hashlib
import random

ACTIONS=('MoveAhead','RotateLeft','RotateRight','LookUp','LookDown')
CONTROL_NAMES=('random_feedback','scan_advance')
# Fixed once before any evaluation. No val/test tuning.
RANDOM_WEIGHTS=(.4,.2,.2,.1,.1)
# 4 headings at level 0, 4 at lower tilt, 4 higher. Two forward moves.
SWEEP=('RotateRight',)*4+('LookDown',)+('RotateRight',)*4+('LookUp','LookUp')+('RotateRight',)*4+('LookDown',)+('MoveAhead','MoveAhead')

class ClassicControl:
    def __init__(self, name:str, episode_id:str):
        if name not in CONTROL_NAMES:raise ValueError(name)
        self.name=name
        salt=int.from_bytes(hashlib.sha256(('VAOD_control_20261019|'+str(episode_id)).encode()).digest()[:8],'big')
        self.rng=random.Random(salt)
        self.pointer=0
        self.completed=[]
    def choose(self):
        if self.name=='random_feedback':
            acts=list(ACTIONS);weights=list(RANDOM_WEIGHTS)
            if self.completed and not self.completed[-1][1]:
                prev=self.completed[-1][0]
                weights[acts.index(prev)]*=0.1
            # This is independent of target, RGB or true pose.
            return self.rng.choices(acts,weights=weights,k=1)[0]
        a=SWEEP[self.pointer%len(SWEEP)]
        self.pointer+=1
        # On collision avoid moving into the same obstacle again.
        if a=='MoveAhead' and self.completed and self.completed[-1]==('MoveAhead',False):
            return 'RotateLeft'
        return a
    def update(self,action:str,success:bool):
        if action not in ACTIONS:raise ValueError(action)
        self.completed.append((action,bool(success)))
