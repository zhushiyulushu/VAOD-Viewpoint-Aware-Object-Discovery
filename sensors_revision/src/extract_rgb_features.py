"""Extract frozen ResNet-18 RGB features for sensor-safe VAOD training.

The extractor is shared by iTHOR and ProcTHOR caches. It reads RGB paths from a
viewpoint cache, verifies pose metadata, and writes feature parquet files plus a
manifest under ``sensors_revision/outputs/features``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO_ROOT / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from vaod.utils.io import read_split_records  # noqa: E402

try:
    from .build_preference_labels import ensure_revision_output_path
except ImportError:  # pragma: no cover - direct script execution
    from build_preference_labels import ensure_revision_output_path


REQUIRED_STATE_COLUMNS = {"scene", "state_id", "position_id", "rgb_path", "x", "y", "z", "yaw", "horizon"}


def require_torchvision():
    """Import torch and torchvision or fail loudly with installation guidance."""

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError(
            "PyTorch and torchvision are required for RGB feature extraction. "
            "Install them on AutoDL; do not fall back to random features."
        ) from exc
    return torch, DataLoader, Dataset, models


def resolve_resnet18(weights_name: str):
    """Create a frozen ResNet-18 feature extractor with explicit weights."""

    torch, _DataLoader, _Dataset, models = require_torchvision()
    if weights_name != "IMAGENET1K_V1":
        raise ValueError("Only explicit IMAGENET1K_V1 ResNet-18 weights are allowed in the first revision")
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model, weights.transforms(), 512, weights


def load_state_table(scene_dir: Path) -> pd.DataFrame:
    """Load a scene state table and verify pose/RGB metadata columns."""

    path = scene_dir / "states.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    else:
        path = scene_dir / "states.csv"
        df = pd.read_csv(path)
    missing = REQUIRED_STATE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    df = df[list(REQUIRED_STATE_COLUMNS)].copy()
    df["source_cache_path"] = str(path)
    return df


def collect_rows(viewpoint_dir: Path, split_path: Path, split_names: list[str], scenes: list[str] | None) -> pd.DataFrame:
    """Collect RGB state rows from selected scenes."""

    if scenes:
        scene_names = scenes
    else:
        scene_names = [record["scene"] for record in read_split_records(split_path, split_names)]
    rows = []
    for scene in scene_names:
        df = load_state_table(viewpoint_dir / scene)
        rows.append(df[df["rgb_path"].astype(str).str.len() > 0].copy())
    if not rows:
        raise RuntimeError("No RGB state rows found")
    result = pd.concat(rows, ignore_index=True)
    missing_files = [p for p in result["rgb_path"].astype(str).tolist() if not Path(p).exists()]
    if missing_files:
        preview = missing_files[:5]
        raise FileNotFoundError(f"Missing RGB files; first examples: {preview}")
    return result


def make_dataset_class():
    """Create the torch Dataset class lazily so imports remain optional."""

    _torch, _DataLoader, Dataset, _models = require_torchvision()

    class RgbStateDataset(Dataset):
        """Dataset yielding transformed RGB tensors and verified state metadata."""

        def __init__(self, rows: pd.DataFrame, transform):
            self.rows = rows.reset_index(drop=True)
            self.transform = transform

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows.iloc[index]
            image = Image.open(row.rgb_path).convert("RGB")
            return self.transform(image), index

    return RgbStateDataset


def extract_features(args: argparse.Namespace) -> dict[str, Any]:
    """Extract frozen RGB features and write parquet plus manifest outputs."""

    torch, DataLoader, _Dataset, _models = require_torchvision()
    rows = collect_rows(Path(args.viewpoint_dir), Path(args.split), args.split_names, args.scenes)
    if args.max_rows is not None and args.max_rows > 0:
        rows = rows.head(args.max_rows).copy()
    model, transform, feature_dim, weights = resolve_resnet18(args.resnet_weights)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if str(device) == "auto":
        device = torch.device("cpu")
    model = model.to(device)
    dataset = make_dataset_class()(rows, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    feature_chunks = []
    row_indices: list[int] = []
    with torch.no_grad():
        for images, indices in loader:
            feats = model(images.to(device)).cpu()
            feature_chunks.append(feats)
            row_indices.extend([int(i) for i in indices])
    features = torch.cat(feature_chunks, dim=0).numpy()
    feature_df = pd.DataFrame(features, columns=[f"f{i:04d}" for i in range(features.shape[1])])
    meta = rows.iloc[row_indices].reset_index(drop=True)[
        ["scene", "state_id", "position_id", "x", "y", "z", "yaw", "horizon", "rgb_path", "source_cache_path"]
    ]
    out_df = pd.concat([meta, feature_df], axis=1)
    out_path = ensure_revision_output_path(args.out)
    manifest_path = ensure_revision_output_path(args.manifest)
    out_df.to_parquet(out_path, index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "encoder": "torchvision.models.resnet18",
        "weights": args.resnet_weights,
        "weights_enum": str(weights),
        "feature_dim": int(feature_dim),
        "preprocess": str(transform),
        "device": str(device),
        "batch_size": int(args.batch_size),
        "num_rows": int(len(out_df)),
        "scenes": sorted(out_df["scene"].astype(str).unique().tolist()),
        "split_names": args.split_names,
        "source_viewpoint_dir": str(Path(args.viewpoint_dir)),
        "state_correspondence": "scene,state_id,x,y,z,yaw,horizon,rgb_path verified from cache rows; state_id alone is insufficient",
        "random_seed": int(args.seed),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen ResNet-18 RGB features for sensor-safe VAOD.")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--split_names", nargs="+", default=["train"])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--out", default="sensors_revision/outputs/features/ithor/train/resnet18_features.parquet")
    parser.add_argument("--manifest", default="sensors_revision/outputs/features/ithor/train/resnet18_features_manifest.json")
    parser.add_argument("--resnet_weights", choices=["IMAGENET1K_V1"], default="IMAGENET1K_V1")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = extract_features(args)
    print(json.dumps({"num_rows": manifest["num_rows"], "out": args.out, "manifest": args.manifest}, indent=2))


if __name__ == "__main__":
    main()

