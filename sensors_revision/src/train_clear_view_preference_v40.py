"""Train minimal sensor-safe VAOD preference models.

This script trains either the joint Goal-Conditioned Clear-View Preference
model or the RGB-only multi-step scalar baseline. It consumes RGB feature
parquet files, preference labels, and graph-planned trajectories so every
history-bearing training sample has a real offline trajectory prefix.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections import Counter

import numpy as np
import pandas as pd

try:
    from .build_preference_labels import ensure_revision_output_path
    from .sensor_policy_interface import ACTIONS
except ImportError:  # pragma: no cover - direct script execution
    from build_preference_labels import ensure_revision_output_path
    from sensor_policy_interface import ACTIONS


def require_torch():
    """Import torch or fail loudly instead of changing algorithms."""

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError("PyTorch is required for model training; no fallback algorithm is used.") from exc
    return torch, DataLoader, Dataset


@dataclass(frozen=True)
class SampleSpec:
    """Tensor-ready training sample metadata."""

    feature: np.ndarray
    target_index: int
    history_vector: np.ndarray
    progress: float
    preference: np.ndarray
    preference_weight: float
    evidence_weight: float
    visible_label: float
    clear_label: float
    target_type: str
    sample_type: str
    preference_status: str


POSITIVE_SAMPLE_TYPES: frozenset[str] = frozenset({"high_quality_success", "recovery_demonstration"})
ACTION_PREFERENCE_MODEL_TYPES: frozenset[str] = frozenset({"preference_aux", "scalar_baseline"})


def model_training_description(model_type: str) -> dict[str, Any]:
    """Return the effective training objective for a CLI model type."""

    if model_type == "scalar_baseline":
        return {
            "effective_name": "action_preference_only",
            "has_evidence_auxiliary_loss": False,
            "evidence_loss_weight": 0.0,
            "preference_loss": "soft_cross_entropy_over_five_action_logits",
            "note": "The legacy scalar_baseline CLI name is kept for compatibility; it is not a scalar value estimator.",
        }
    if model_type == "preference_aux":
        return {
            "effective_name": "action_preference_plus_visual_evidence_auxiliary",
            "has_evidence_auxiliary_loss": True,
            "evidence_loss_weight": None,
            "preference_loss": "soft_cross_entropy_over_five_action_logits",
        }
    raise ValueError(f"Unknown model_type: {model_type}")


def effective_lambda_evidence(model_type: str, requested_lambda: float) -> float:
    """Return the auxiliary evidence weight used by the selected model."""

    return 0.0 if model_type == "scalar_baseline" else float(requested_lambda)


def validate_preference_distribution(preference: np.ndarray, failed_actions: list[str] | None = None, atol: float = 1e-4) -> None:
    """Validate a soft action preference distribution before training."""

    if preference.shape != (len(ACTIONS),):
        raise ValueError(f"Preference vector has wrong shape: {preference.shape}")
    if not np.all(np.isfinite(preference)):
        raise ValueError("Preference vector contains non-finite values")
    if np.any(preference < -atol):
        raise ValueError("Preference vector contains negative probabilities")
    if not np.isclose(float(preference.sum()), 1.0, atol=atol):
        raise ValueError(f"Preference vector is not normalized: sum={float(preference.sum())}")
    for action in failed_actions or []:
        if action in ACTIONS and float(preference[ACTIONS.index(action)]) > atol:
            raise ValueError(f"Failed action {action} has positive preference probability")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into dictionaries."""

    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_target_vocab(path: str | Path) -> list[str]:
    """Load target vocabulary from a JSON file."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [str(x) for x in payload.get("target_types", payload)]


def history_vector(actions: list[str], successes: list[bool], history_length: int) -> np.ndarray:
    """Encode recent action and success history as a flat numeric vector."""

    width = len(ACTIONS) + 1
    result = np.zeros((history_length, width), dtype=np.float32)
    recent = list(zip(actions[-history_length:], successes[-history_length:]))
    offset = history_length - len(recent)
    for index, (action, success) in enumerate(recent, start=offset):
        if action in ACTIONS:
            result[index, ACTIONS.index(action)] = 1.0
        result[index, -1] = 1.0 if success else 0.0
    return result.reshape(-1)


def build_feature_lookup(features: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    """Map scene/state_id to RGB feature rows with pose metadata preserved."""

    return {(str(row.scene), str(row.state_id)): row for row in features.itertuples(index=False)}


def build_label_lookup(labels: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Map scene/offline_state_key/target to preference label rows."""

    lookup = {}
    for row in labels:
        key = (str(row["scene"]), json.dumps(row["offline_state_key"]), str(row["target_type"]))
        lookup[key] = row
    return lookup


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Return RGB feature column names."""

    cols = [c for c in features.columns if c.startswith("f") and c[1:].isdigit()]
    if not cols:
        raise ValueError("No RGB feature columns found")
    return cols


def infer_feature_by_offline_key(features: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Map scene/offline graph key to state_id when pose columns are present."""

    required = {"scene", "state_id", "yaw", "horizon"}
    if not required.issubset(features.columns):
        raise ValueError(f"Feature table needs columns {sorted(required)}")
    if "position_id" not in features.columns:
        # Feature extraction from new RGB caches should include pose; old tables
        # may not. In that case training must use labels joined by state_id.
        return {}
    mapping = {}
    for row in features.itertuples(index=False):
        offline_key = [int(row.position_id), int(row.yaw), int(row.horizon)]
        mapping[(str(row.scene), json.dumps(offline_key))] = str(row.state_id)
    return mapping


def samples_from_trajectories(
    *,
    features: pd.DataFrame,
    labels: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    target_vocab: list[str],
    history_length: int,
    max_samples: int | None,
    strict_join: bool = True,
    progress_denominator: int = 300,
) -> list[SampleSpec]:
    """Create training samples with trajectory-aligned histories."""

    samples, _stats = build_samples_and_stats(
        features=features,
        labels=labels,
        trajectories=trajectories,
        target_vocab=target_vocab,
        history_length=history_length,
        max_samples=max_samples,
        strict_join=strict_join,
        progress_denominator=progress_denominator,
    )
    return samples


def build_samples_and_stats(
    *,
    features: pd.DataFrame,
    labels: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    target_vocab: list[str],
    history_length: int,
    max_samples: int | None,
    strict_join: bool = True,
    progress_denominator: int = 300,
) -> tuple[list[SampleSpec], dict[str, Any]]:
    """Create filtered training samples and detailed construction statistics."""

    if progress_denominator <= 0:
        raise ValueError("progress_denominator must be positive")
    fcols = feature_columns(features)
    feature_by_id = build_feature_lookup(features)
    label_by_key = build_label_lookup(labels)
    key_to_state_id = infer_feature_by_offline_key(features)
    samples: list[SampleSpec] = []
    missing_counts = {"label": 0, "feature_pose": 0, "feature_row": 0}
    input_sample_type_counts: Counter[str] = Counter()
    retained_positive_trajectory_counts: Counter[str] = Counter()
    excluded_trajectory_counts: Counter[str] = Counter()
    filtered_invalid_target_steps = 0
    filtered_nonpositive_weight_steps = 0
    target_counts: Counter[str] = Counter()
    for traj in trajectories:
        sample_type = str(traj.get("sample_type", "missing"))
        input_sample_type_counts[sample_type] += 1
        if not traj.get("retained_for_training", False):
            excluded_trajectory_counts[f"{sample_type}:not_retained"] += 1
            continue
        if sample_type not in POSITIVE_SAMPLE_TYPES:
            excluded_trajectory_counts[f"{sample_type}:not_positive_demonstration"] += 1
            continue
        target = str(traj["target_type"])
        if target not in target_vocab:
            excluded_trajectory_counts[f"{sample_type}:target_not_in_vocab"] += 1
            continue
        if not traj.get("success", False):
            excluded_trajectory_counts[f"{sample_type}:not_successful"] += 1
            continue
        retained_positive_trajectory_counts[sample_type] += 1
        target_index = target_vocab.index(target)
        actions: list[str] = []
        successes: list[bool] = []
        for step in traj.get("steps", []):
            scene = str(traj["scene"])
            state_key_json = json.dumps(step["state_key"])
            label = label_by_key.get((scene, state_key_json, target))
            state_id = key_to_state_id.get((scene, state_key_json))
            if label is None:
                missing_counts["label"] += 1
                actions.append(str(step["action"]))
                successes.append(bool(step.get("action_success", False)))
                continue
            if state_id is None:
                missing_counts["feature_pose"] += 1
                actions.append(str(step["action"]))
                successes.append(bool(step.get("action_success", False)))
                continue
            feature_row = feature_by_id.get((scene, state_id))
            if feature_row is None:
                missing_counts["feature_row"] += 1
                actions.append(str(step["action"]))
                successes.append(bool(step.get("action_success", False)))
                continue
            pref = np.array([float(label.get(f"pref_{action}", 0.0)) for action in ACTIONS], dtype=np.float32)
            preference_status = str(label.get("preference_status", "missing"))
            preference_weight = float(label.get("label_weight", 0.0))
            if preference_status != "valid":
                filtered_invalid_target_steps += 1
                actions.append(str(step["action"]))
                successes.append(bool(step.get("action_success", False)))
                continue
            if preference_weight <= 0.0:
                filtered_nonpositive_weight_steps += 1
                actions.append(str(step["action"]))
                successes.append(bool(step.get("action_success", False)))
                continue
            failed_actions = json.loads(label.get("failed_actions_json", "[]")) if isinstance(label.get("failed_actions_json"), str) else []
            validate_preference_distribution(pref, failed_actions)
            samples.append(
                SampleSpec(
                    feature=np.array([float(getattr(feature_row, col)) for col in fcols], dtype=np.float32),
                    target_index=target_index,
                    history_vector=history_vector(actions, successes, history_length),
                    progress=float(step["step"]) / float(progress_denominator),
                    preference=pref,
                    preference_weight=preference_weight,
                    evidence_weight=1.0,
                    visible_label=1.0 if label.get("target_visible_label", False) else 0.0,
                    clear_label=1.0 if label.get("target_clear_visible_label", False) else 0.0,
                    target_type=target,
                    sample_type=sample_type,
                    preference_status=preference_status,
                )
            )
            target_counts[target] += 1
            actions.append(str(step["action"]))
            successes.append(bool(step.get("action_success", False)))
            if max_samples and len(samples) >= max_samples:
                if strict_join and any(missing_counts.values()):
                    raise RuntimeError(f"Strict join failed while building samples: {missing_counts}")
                return samples, {
                    "input_sample_type_counts": dict(input_sample_type_counts),
                    "retained_positive_trajectory_counts": dict(retained_positive_trajectory_counts),
                    "excluded_trajectory_counts": dict(excluded_trajectory_counts),
                    "num_effective_training_steps": len(samples),
                    "target_effective_sample_counts": dict(target_counts),
                    "filtered_invalid_target_steps": filtered_invalid_target_steps,
                    "filtered_nonpositive_weight_steps": filtered_nonpositive_weight_steps,
                    "preference_loss_sample_count": len(samples),
                    "evidence_loss_sample_count": len(samples),
                    "strict_join_missing_counts": dict(missing_counts),
                }
    if strict_join and any(missing_counts.values()):
        raise RuntimeError(f"Strict join failed while building samples: {missing_counts}")
    if not samples:
        raise RuntimeError("No trajectory-aligned samples were built")
    return samples, {
        "input_sample_type_counts": dict(input_sample_type_counts),
        "retained_positive_trajectory_counts": dict(retained_positive_trajectory_counts),
        "excluded_trajectory_counts": dict(excluded_trajectory_counts),
        "num_effective_training_steps": len(samples),
        "target_effective_sample_counts": dict(target_counts),
        "filtered_invalid_target_steps": filtered_invalid_target_steps,
        "filtered_nonpositive_weight_steps": filtered_nonpositive_weight_steps,
        "preference_loss_sample_count": len(samples),
        "evidence_loss_sample_count": len(samples),
        "strict_join_missing_counts": dict(missing_counts),
    }


def make_dataset_class():
    """Create a PyTorch Dataset class lazily."""

    torch, _DataLoader, Dataset = require_torch()

    class PreferenceDataset(Dataset):
        """Tensor dataset for preference training."""

        def __init__(self, samples: list[SampleSpec]):
            self.samples = samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int):
            s = self.samples[index]
            return {
                "feature": torch.tensor(s.feature, dtype=torch.float32),
                "target_index": torch.tensor(s.target_index, dtype=torch.long),
                "history": torch.tensor(s.history_vector, dtype=torch.float32),
                "progress": torch.tensor([s.progress], dtype=torch.float32),
                "preference": torch.tensor(s.preference, dtype=torch.float32),
                "preference_weight": torch.tensor(s.preference_weight, dtype=torch.float32),
                "evidence_weight": torch.tensor(s.evidence_weight, dtype=torch.float32),
                "visible": torch.tensor([s.visible_label], dtype=torch.float32),
                "clear": torch.tensor([s.clear_label], dtype=torch.float32),
            }

    return PreferenceDataset


def make_model_class():
    """Create the lightweight model class lazily."""

    torch, _DataLoader, _Dataset = require_torch()

    class ClearViewPreferenceNet(torch.nn.Module):
        """Shared MLP with action preference and visual evidence heads."""

        def __init__(self, feature_dim: int, num_targets: int, history_dim: int, hidden_dim: int, mode: str):
            super().__init__()
            self.mode = mode
            self.target_embedding = torch.nn.Embedding(num_targets, 32)
            input_dim = feature_dim + 32 + history_dim + 1
            self.shared = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
            )
            self.preference_head = torch.nn.Linear(hidden_dim, len(ACTIONS))
            self.evidence_head = torch.nn.Linear(hidden_dim, 2)

        def forward(self, feature, target_index, history, progress):
            target = self.target_embedding(target_index)
            x = torch.cat([feature, target, history, progress], dim=1)
            shared = self.shared(x)
            return self.preference_head(shared), self.evidence_head(shared)

    return ClearViewPreferenceNet


def batch_losses(torch, logits, evidence, batch: dict[str, Any], lambda_evidence: float) -> tuple[Any, Any, Any, int, int]:
    """Compute masked preference and evidence losses for one batch."""

    per_item_pref = -(batch["preference"] * torch.log_softmax(logits, dim=1)).sum(dim=1)
    pref_weight = batch["preference_weight"].clamp(min=0.0)
    pref_count = int((pref_weight > 0.0).sum().detach().cpu())
    pref_loss = (per_item_pref * pref_weight).sum() / pref_weight.sum().clamp(min=1.0)

    evidence_targets = torch.cat([batch["visible"], batch["clear"]], dim=1)
    evidence_weight = batch["evidence_weight"].clamp(min=0.0)
    evidence_count = int((evidence_weight > 0.0).sum().detach().cpu())
    if evidence_count > 0:
        per_item_evidence = torch.nn.functional.binary_cross_entropy_with_logits(
            evidence,
            evidence_targets,
            reduction="none",
        ).mean(dim=1)
        evidence_loss = (per_item_evidence * evidence_weight).sum() / evidence_weight.sum().clamp(min=1.0)
    else:
        evidence_loss = evidence.sum() * 0.0
    loss = pref_loss + float(lambda_evidence) * evidence_loss
    return loss, pref_loss, evidence_loss, pref_count, evidence_count


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Train the selected minimal model and write revision outputs."""

    torch, DataLoader, _Dataset = require_torch()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    target_vocab = load_target_vocab(args.targets)
    features = pd.read_parquet(args.features)
    labels = read_jsonl(args.labels)
    trajectories = read_jsonl(args.trajectories)
    samples, sample_stats = build_samples_and_stats(
        features=features,
        labels=labels,
        trajectories=trajectories,
        target_vocab=target_vocab,
        history_length=int(args.history_length),
        max_samples=args.max_samples,
        strict_join=not bool(args.allow_partial_join),
        progress_denominator=int(args.progress_denominator),
    )
    dataset = make_dataset_class()(samples)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    feature_dim = len(feature_columns(features))
    history_dim = int(args.history_length) * (len(ACTIONS) + 1)
    model = make_model_class()(feature_dim, len(target_vocab), history_dim, args.hidden_dim, args.model_type)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if str(device) == "auto":
        device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lambda_evidence = effective_lambda_evidence(args.model_type, args.lambda_evidence)
    out_dir = ensure_revision_output_path(Path(args.out_dir) / "dummy").parent
    ckpt_path = out_dir / "checkpoint.pt"
    loss_path = out_dir / "loss_curve.csv"
    manifest_path = out_dir / "train_manifest.json"
    loss_rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "pref": 0.0, "evidence": 0.0}
        count = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits, evidence = model(batch["feature"], batch["target_index"], batch["history"], batch["progress"])
            loss, pref_loss, evidence_loss, _pref_count, _evidence_count = batch_losses(
                torch,
                logits,
                evidence,
                batch,
                lambda_evidence,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["pref"] += float(pref_loss.detach().cpu())
            totals["evidence"] += float(evidence_loss.detach().cpu())
            count += 1
        loss_rows.append({"epoch": epoch, **{k: v / max(1, count) for k, v in totals.items()}})
    with loss_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "pref", "evidence"])
        writer.writeheader()
        writer.writerows(loss_rows)
    torch.save({"model_state": model.state_dict(), "target_vocab": target_vocab, "args": vars(args), "actions": ACTIONS}, ckpt_path)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "model_type": args.model_type,
        "num_samples": len(samples),
        "feature_dim": feature_dim,
        "history_length": int(args.history_length),
        "progress_denominator": int(args.progress_denominator),
        "target_vocab": target_vocab,
        "features": args.features,
        "labels": args.labels,
        "trajectories": args.trajectories,
        "checkpoint": str(ckpt_path),
        "loss_curve": str(loss_path),
        "device": str(device),
        "seed": int(args.seed),
        "sample_stats": sample_stats,
        "model_training_description": {
            **model_training_description(args.model_type),
            "evidence_loss_weight": lambda_evidence,
        },
        "baseline_evidence_loss_weight_zero": bool(args.model_type != "scalar_baseline" or lambda_evidence == 0.0),
        "checkpoint_reloaded": False,
    }
    payload = torch.load(ckpt_path, map_location="cpu")
    reloaded = make_model_class()(feature_dim, len(target_vocab), history_dim, args.hidden_dim, args.model_type)
    reloaded.load_state_dict(payload["model_state"])
    manifest["checkpoint_reloaded"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    """Run a small real-data training smoke test.

    Inputs:
        args: CLI arguments containing feature, label, trajectory, and output
            paths. ``max_samples`` bounds the number of trajectory-aligned
            samples used by this check.

    Outputs:
        A manifest with sample counts, tensor shapes, loss values, and
        checkpoint reload status.
    """

    torch, DataLoader, _Dataset = require_torch()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    target_vocab = load_target_vocab(args.targets)
    features = pd.read_parquet(args.features)
    labels = read_jsonl(args.labels)
    trajectories = read_jsonl(args.trajectories)
    samples, sample_stats = build_samples_and_stats(
        features=features,
        labels=labels,
        trajectories=trajectories,
        target_vocab=target_vocab,
        history_length=int(args.history_length),
        max_samples=args.max_samples or 64,
        strict_join=not bool(args.allow_partial_join),
        progress_denominator=int(args.progress_denominator),
    )
    dataset = make_dataset_class()(samples)
    loader = DataLoader(dataset, batch_size=min(int(args.batch_size), len(dataset)), shuffle=False)
    batch = next(iter(loader))
    feature_dim = len(feature_columns(features))
    history_dim = int(args.history_length) * (len(ACTIONS) + 1)
    model = make_model_class()(feature_dim, len(target_vocab), history_dim, args.hidden_dim, args.model_type)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if str(device) == "auto":
        device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lambda_evidence = effective_lambda_evidence(args.model_type, args.lambda_evidence)

    losses: list[float] = []
    batch = {k: v.to(device) for k, v in batch.items()}
    for _step in range(max(1, int(args.overfit_steps))):
        logits, evidence = model(batch["feature"], batch["target_index"], batch["history"], batch["progress"])
        loss, _pref_loss, _evidence_loss, _pref_count, _evidence_count = batch_losses(
            torch,
            logits,
            evidence,
            batch,
            lambda_evidence,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    out_dir = ensure_revision_output_path(Path(args.out_dir) / "dummy").parent
    ckpt_path = out_dir / "smoke_checkpoint.pt"
    manifest_path = out_dir / "smoke_manifest.json"
    torch.save({"model_state": model.state_dict(), "target_vocab": target_vocab, "args": vars(args), "actions": ACTIONS}, ckpt_path)
    reloaded = make_model_class()(feature_dim, len(target_vocab), history_dim, args.hidden_dim, args.model_type)
    payload = torch.load(ckpt_path, map_location="cpu")
    reloaded.load_state_dict(payload["model_state"])
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "model_type": args.model_type,
        "num_samples": len(samples),
        "feature_dim": feature_dim,
        "batch_size": int(batch["feature"].shape[0]),
        "logits_shape": list(logits.shape),
        "evidence_shape": list(evidence.shape),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_decreased": bool(losses[-1] <= losses[0]) if len(losses) > 1 else None,
        "checkpoint": str(ckpt_path),
        "checkpoint_reloaded": True,
        "device": str(device),
        "seed": int(args.seed),
        "sample_stats": sample_stats,
        "model_training_description": {
            **model_training_description(args.model_type),
            "evidence_loss_weight": lambda_evidence,
        },
        "baseline_evidence_loss_weight_zero": bool(args.model_type != "scalar_baseline" or lambda_evidence == 0.0),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train minimal sensor-safe VAOD preference models.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--out_dir", default="sensors_revision/outputs/models/clear_view_preference_tiny")
    parser.add_argument("--model_type", choices=["preference_aux", "scalar_baseline"], default="preference_aux")
    parser.add_argument("--history_length", type=int, default=8)
    parser.add_argument("--progress_denominator", type=int, default=300, help="Use 30 for the frozen 30-step training/evaluation protocol")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_evidence", type=float, default=0.2)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--allow_partial_join", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--overfit_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    manifest = smoke_test(args) if args.smoke_test else train(args)
    print(json.dumps({"checkpoint": manifest["checkpoint"], "num_samples": manifest["num_samples"]}, indent=2))


if __name__ == "__main__":
    main()

