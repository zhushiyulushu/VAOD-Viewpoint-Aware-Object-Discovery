"""A4/A5: controlled input removal from the Train80 action-preference MLP.

A4: no learned action/success-feedback input; retains target embedding.
A5: no learned goal/category input; retains action/success-feedback input.
The feasibility network, RGB long memory and final relative-coverage policy remain unchanged.
"""
from __future__ import annotations
import torch
from sensors_revision.src.sensor_policy_interface import ACTIONS

VARIANTS = ('A4_no_action_feedback', 'A5_no_goal_condition')


def build_ablation_model_class(variant: str):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown training ablation {variant}')

    class InputAblatedPreferenceNet(torch.nn.Module):
        def __init__(self, feature_dim: int, num_targets: int, history_dim: int, hidden_dim: int, mode: str):
            super().__init__()
            self.mode = mode
            self.variant = variant
            self.feature_dim = int(feature_dim)
            self.history_dim = int(history_dim)
            self.num_targets = int(num_targets)
            # Only A4 uses the learned category embedding. A5 has no goal-dependent parameters.
            if variant == 'A4_no_action_feedback':
                self.target_embedding = torch.nn.Embedding(num_targets, 32)
                input_dim = feature_dim + 32 + 1
            else:
                input_dim = feature_dim + history_dim + 1
            self.shared = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
            )
            self.preference_head = torch.nn.Linear(hidden_dim, len(ACTIONS))
            self.evidence_head = torch.nn.Linear(hidden_dim, 2)

        def forward(self, feature, target_index, history, progress):
            if feature.ndim != 2 or feature.shape[1] != self.feature_dim:
                raise ValueError('Unexpected RGB feature width')
            if history.ndim != 2 or history.shape[1] != self.history_dim:
                raise ValueError('Unexpected history width')
            if variant == 'A4_no_action_feedback':
                pieces = [feature, self.target_embedding(target_index), progress]
            else:
                pieces = [feature, history, progress]
            shared = self.shared(torch.cat(pieces, dim=1))
            return self.preference_head(shared), self.evidence_head(shared)

    return InputAblatedPreferenceNet


def load_ablation_preference(checkpoint: str, variant: str, device: str='cuda', progress_denominator: int=30, history_length: int=8):
    try:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    except TypeError as exc:
        raise RuntimeError('PyTorch weights_only=True required') from exc
    args = payload['args']
    if args.get('ablation_variant') != variant:
        raise RuntimeError('Ablation checkpoint variant does not match evaluation variant')
    if int(args['history_length']) != history_length or int(args['progress_denominator']) != progress_denominator:
        raise RuntimeError('Checkpoint frozen progress/history protocol mismatch')
    if tuple(payload['actions']) != ACTIONS:
        raise RuntimeError('Checkpoint action list mismatch')
    vocab = list(payload['target_vocab'])
    if len(vocab) != len(set(vocab)) or len(vocab) != 20:
        raise RuntimeError('Checkpoint target vocabulary invalid')
    cls = build_ablation_model_class(variant)
    model = cls(512, len(vocab), history_length*(len(ACTIONS)+1), int(args['hidden_dim']), str(args['model_type']))
    model.load_state_dict(payload['model_state'], strict=True)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dev = torch.device(device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return torch, model.to(dev).eval(), vocab, dev, args


def check_removed_input_invariance(model, variant: str, device):
    """Must prove the ablated input cannot change the model output."""
    model.eval()
    with torch.inference_mode():
        feat = torch.linspace(-0.2, 0.2, 512, device=device).reshape(1,-1)
        hist0 = torch.zeros((1,48), device=device)
        hist1 = torch.ones((1,48), device=device)
        prog = torch.tensor([[0.5]], device=device)
        goal0 = torch.tensor([0], device=device)
        goal1 = torch.tensor([1], device=device)
        if variant == 'A4_no_action_feedback':
            a,b = model(feat,goal0,hist0,prog)[0],model(feat,goal0,hist1,prog)[0]
        elif variant == 'A5_no_goal_condition':
            a,b = model(feat,goal0,hist0,prog)[0],model(feat,goal1,hist0,prog)[0]
        else:
            raise ValueError(variant)
    if not torch.equal(a,b):
        raise RuntimeError(f'ABLATION_LEAK: {variant} changes with removed input')
    return True
