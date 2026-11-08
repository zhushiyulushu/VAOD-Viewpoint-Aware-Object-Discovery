import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from vaod.utils.io import load_config, read_split_records


class StateImageDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, transform):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        image = Image.open(row.rgb_path).convert("RGB")
        return self.transform(image), row.scene, row.state_id


def resolve_resnet_weights(backbone: str, weights_name: str):
    """Resolve feature-extractor weights explicitly.

    Historical feature provenance cannot be inferred from the literal string
    ``DEFAULT`` after torchvision updates. Future reruns must therefore choose a
    concrete ImageNet enum or the explicit RANDOM option; missing pretrained
    weights raise normally instead of silently changing the experiment.
    """
    if weights_name == "RANDOM":
        return None
    if backbone == "resnet18" and weights_name == "IMAGENET1K_V1":
        return models.ResNet18_Weights.IMAGENET1K_V1
    if backbone == "resnet50" and weights_name == "IMAGENET1K_V1":
        return models.ResNet50_Weights.IMAGENET1K_V1
    raise ValueError(f"Unsupported weights {weights_name!r} for {backbone}")


def load_model(backbone: str, weights_name: str):
    weights = resolve_resnet_weights(backbone, weights_name)
    if backbone == "resnet18":
        model = models.resnet18(weights=weights)
        dim = 512
    elif backbone == "resnet50":
        model = models.resnet50(weights=weights)
        dim = 2048
    else:
        raise ValueError(f"Unsupported backbone {backbone}")
    model.fc = torch.nn.Identity()
    if weights is not None:
        transform = weights.transforms()
    else:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return model, transform, dim


def collect_state_rows(args) -> pd.DataFrame:
    scene_names = args.scenes
    if not scene_names and args.split:
        scene_names = [record["scene"] for record in read_split_records(args.split, args.split_names)]
    rows = []
    for scene in scene_names:
        scene_dir = Path(args.viewpoint_dir) / scene
        path = scene_dir / "states.parquet"
        if not path.exists():
            path = scene_dir / "states.csv"
        if not path.exists():
            continue
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        rows.append(df[["scene", "state_id", "rgb_path"]])
    if not rows:
        return pd.DataFrame(columns=["scene", "state_id", "rgb_path"])
    df = pd.concat(rows, ignore_index=True)
    df = df[df["rgb_path"].astype(str).str.len() > 0].copy()
    return df


def main():
    parser = argparse.ArgumentParser(description="Extract ResNet RGB features for viewpoint states.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--split_names", nargs="+", default=["train", "val"])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--out_dir", default="data/features")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument(
        "--resnet_weights",
        "--resnet-weights",
        dest="resnet_weights",
        choices=["IMAGENET1K_V1", "RANDOM"],
        required=True,
        help="Explicit feature weights. Use IMAGENET1K_V1 for the paper-intended path or RANDOM only for an intentional non-paper run.",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--torch_num_threads", type=int, default=0)
    parser.add_argument("--progress_every", type=int, default=25)
    args = parser.parse_args()

    load_config(args.config)
    rows = collect_state_rows(args)
    if rows.empty:
        raise RuntimeError("No cached RGB states found. Build viewpoint cache first.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.torch_num_threads > 0:
        torch.set_num_threads(args.torch_num_threads)
    model, transform, dim = load_model(args.backbone, args.resnet_weights)
    model = model.to(device).eval()
    loader = DataLoader(StateImageDataset(rows, transform), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    scene_values = []
    state_id_values = []
    feature_chunks = []
    num_batches = len(loader)
    with torch.no_grad():
        for batch_index, (images, scenes, state_ids) in enumerate(loader, start=1):
            feats = model(images.to(device)).cpu().numpy().astype(np.float32, copy=False)
            feature_chunks.append(feats)
            scene_values.extend(list(scenes))
            state_id_values.extend(list(state_ids))
            if batch_index == 1 or batch_index % args.progress_every == 0 or batch_index == num_batches:
                print(
                    f"features: batch {batch_index}/{num_batches}, rows={len(state_id_values)}/{len(rows)}",
                    flush=True,
                )

    out_path = out_dir / f"viewpoint_rgb_features_{args.backbone}.parquet"
    features = np.vstack(feature_chunks).astype(np.float32, copy=False)
    feature_df = pd.DataFrame(features, columns=[f"f{i:04d}" for i in range(features.shape[1])])
    meta_df = pd.DataFrame({"scene": scene_values, "state_id": state_id_values})
    out_df = pd.concat([meta_df, feature_df], axis=1)
    out_df.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(out_df)} rows, dim={dim}, device={device})")


if __name__ == "__main__":
    main()
