"""Two self-contained RGB-only modifications of PREVIOUS AUTHOR ADAPTATIONS.

Not official reproductions. These use no VAOD policy, value, risk, memory or coverage.
* cow_gaze_v2: keeps OWL-ViT localisation, removes logically invalid repeated pitch.
* seq_clipnav_v2: target-phrase CLIP panoramic grounding with sequence-score
  backtracking after observed score decreases (adapted from Seq-CLIP-Nav).

Only current RGB, target phrase, previously selected actions, their binary outcomes.
No simulator state, map, depth, target coordinates, predicted future images.
"""
from __future__ import annotations
import numpy as np
from sensors_revision.src.vaod_literature_adapted_policies_20261024 import BasePolicy

class CoWGazeFixed(BasePolicy):
    """Detector-guided gaze alignment; RGB-only *adaptation* of CoW.

    No FBE, depth map or projective detector registration: do NOT label official CoW.
    No hard-coded repeated LookDown on high confidence target.
    """
    def __init__(self, goal, detector):
        super().__init__()
        self.goal=goal
        self.detector=detector
        self.last_det=None
        self.search_index=0
        self.no_detection_moves=0
        self.pending_action=None
        self.blocked_pitch=set()
        self.history=[]
    def update(self,action,ok):
        super().update(action,ok)
        self.history.append((action,bool(ok)))
        if not ok and action in ('LookUp','LookDown'):
            self.blocked_pitch.add(action)
        # A successful inverse pitch action may make a previously blocked
        # direction feasible; clear the blocked gate only then.
        if ok and action=='LookUp':self.blocked_pitch.discard('LookDown')
        if ok and action=='LookDown':self.blocked_pitch.discard('LookUp')
    def _look(self,action):
        return action if action not in self.blocked_pitch else None
    def choose(self, frame):
        h,w=frame.shape[:2]
        # Predict only on the current rendered image. Every step is a real view.
        # Preserve former compute budget: check every third step without
        # a detection, and each step while a target detection is active.
        if self.num_steps%3==0 or self.last_det is not None:
            det=self.detector.detect(frame,self.goal)
        else:
            det=None
        self.last_det=det
        if det is not None:
            x0,y0,x1,y1=det['bbox']
            cx=(x0+x1)/(2*w)
            cy=(y0+y1)/(2*h)
            if cx<0.38: a='RotateLeft'
            elif cx>0.62:a='RotateRight'
            elif cy>0.75 and self._look('LookDown'):
                a='LookDown'
            elif cy<0.23 and self._look('LookUp'):
                a='LookUp'
            elif self.failed_forward:
                a='RotateRight'
            else:a='MoveAhead'
            self.last_debug={'phase':'owl_object_localization',
                 'confidence':round(float(det['confidence']),4),'center':(round(cx,3),round(cy,3))}
            return a
        # No detection: predeclared deterministic object-search behaviour.
        # This is NOT CoW's FBE exploration; no extra geometric state added.
        if self.failed_forward:
            self.no_detection_moves=0
            a='RotateRight'
        elif self.no_detection_moves<2:
            self.no_detection_moves+=1
            a='MoveAhead'
        else:
            self.no_detection_moves=0
            self.search_index+=1
            a='RotateRight'
        self.last_debug={'phase':'no_detection_reactive_search'}
        return a

class SeqCLIPNavAdapted(BasePolicy):
    """Charged 4-heading CLIP grounding plus score-triggered *single-edge* backtracking.

    Seq-CLIP-Nav inspired. An object category replaces the source paper's
    multi-keyphrase REVERIE instructions; no navigable graph nodes are given.
    Every yaw action and attempted translation is charged.
    """
    def __init__(self,goal,encoder):
        super().__init__()
        self.goal_vec=encoder.goal(goal)
        self.encoder=encoder
        self.phase='scan'
        self.sims=[]
        self.align_remaining=0
        self.advance_remaining=0
        self.current_best_heading=0
        self.last_forward_score=None
        self.last_selected_score=None
        self.backtrack_queue=[]
        self.last_scan_scores=None
        self.avoid_heading=None
    def _sim(self,frame):
        return float(np.dot(self.encoder.image(frame),self.goal_vec))
    def _choose_scan(self,frame):
        val=self._sim(frame)
        self.sims.append(val)
        if len(self.sims)<4:
            self.last_debug={'phase':'panorama','heading':len(self.sims)-1,'score':val}
            return 'RotateRight'
        scores=np.array(self.sims,dtype=float)
        if self.avoid_heading is not None:
            scores[self.avoid_heading]=-np.inf
            if not np.isfinite(scores).any():scores=np.array(self.sims,dtype=float)
        best=int(np.argmax(scores))
        self.last_scan_scores=list(self.sims)
        self.sims=[]
        self.current_best_heading=best
        self.align_remaining=best
        self.advance_remaining=2
        self.last_selected_score=None
        self.avoid_heading=None
        self.phase='align'
        self.last_debug={'phase':'grounding','best_heading':best,'score':val}
        # last scan orientation=3; fourth charged rotation returns to 0.
        return 'RotateRight'
    def choose(self,frame):
        if self.backtrack_queue:
            self.last_debug={'phase':'seq_clipnav_backtrack'}
            return self.backtrack_queue.pop(0)
        if self.phase=='scan':return self._choose_scan(frame)
        if self.phase=='align':
            if self.align_remaining:
                self.align_remaining-=1
                return 'RotateRight'
            self.phase='advance'
        if self.phase=='advance':
            if self.failed_forward:
                self.phase='scan'
                self.avoid_heading=self.current_best_heading
                return self._choose_scan(frame)
            if self.last_selected_score is not None:
                score=self._sim(frame)
                # Original Seq-CLIP-Nav uses a score-based backtracking idea;
                # threshold is fixed ex ante, not tuned on Test800.
                if score + 0.01 < self.last_selected_score:
                    # Backtrack one successful forward step using 2x 90-degree
                    # turns, backward-as-forward, and 2x turns to restore yaw.
                    # This uses only action feedback and not a scene pose.
                    self.backtrack_queue=['RotateRight','RotateRight','MoveAhead','RotateRight','RotateRight']
                    self.last_selected_score=None
                    self.advance_remaining=0
                    self.phase='scan'
                    self.avoid_heading=self.current_best_heading
                    return self.backtrack_queue.pop(0)
                self.last_selected_score=score
            if self.advance_remaining:
                if self.last_selected_score is None:self.last_selected_score=self._sim(frame)
                self.advance_remaining-=1
                return 'MoveAhead'
            self.phase='scan'
            return self._choose_scan(frame)
        raise RuntimeError('Unexpected phase '+repr(self.phase))

def make_paper_policy(method,goal,model):
    if method=='cow_gaze_v2':return CoWGazeFixed(goal,model)
    if method=='seq_clipnav_v2':return SeqCLIPNavAdapted(goal,model)
    raise ValueError(method)
