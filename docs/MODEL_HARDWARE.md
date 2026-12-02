# Model architecture, parameter counts, and computational environment

This sheet separates **verified architecture-derived parameter counts**, **numbers reported in the manuscript**, and **missing run-environment metadata**. Do not replace unknowns by estimates presented as measurements.

## Inference modules and trainable parameter counts

The published preference model consumes frozen ResNet-18 RGB features (`512` dims), a learned 20-category target embedding (`32` dims), eight action/feedback pairs (`8 × 6 = 48` dims), and one scalar progress input (`1` dim). Thus, the preference MLP input dimensionality is **593**.

| Model component | Shape / architecture | Parameters |
|:--|:--|--:|
| Target embedding | 20 × 32 | 640 |
| Preference shared layer 1 | Linear 593 → 128 + bias | 76,032 |
| Preference shared layer 2 | Linear 128 → 128 + bias | 16,512 |
| Five-action preference head | Linear 128 → 5 + bias | 645 |
| Additional evidence head | Linear 128 → 2 + bias | 258 |
| **Preference checkpoint total** | Includes evidence head, whose auxiliary loss weight is zero in the final preference-only setup | **94,087** |
| **Preference path used for action logits** | Same shared trunk, embedding, and preference head; excludes dormant evidence head | **93,829** |

The **separately trained** feasibility/failure-risk network receives the frozen `512`-dim RGB feature and contains LayerNorm(512), Linear(512→128), ReLU, Linear(128→64), ReLU, and Linear(64→5). Output sigmoid probabilities are used to penalize action risk.

| Component | Parameters |
|:--|--:|
| LayerNorm(512), trainable scale and bias | 1,024 |
| Linear 512 → 128 | 65,664 |
| Linear 128 → 64 | 8,256 |
| Linear 64 → 5 | 325 |
| **Feasibility network total** | **75,269** |

**Combined task-specific checkpoint parameters: 169,356.** This includes the preference checkpoint's inactive-for-loss evidence head but **excludes the frozen image encoder**. The RGB memory buffers and relative-coverage logic do not add learned parameters.

### Full model parameter footprint (including frozen backbone)

The feature extractor in `sensors_revision/src/extract_rgb_features.py` loads `torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` and replaces its 1000-class `fc` with `torch.nn.Identity()`. For this architecture, the frozen encoder contains **11,176,512 parameters**.

| Model group | Parameter count | Optimized in VAOD training? |
|:--|--:|:--|
| Frozen ResNet-18, classifier removed | 11,176,512 | No |
| Action-preference checkpoint (all heads) | 94,087 | Yes; evidence head has zero auxiliary-loss weight |
| Failure-risk network | 75,269 | Yes, independently |
| **Total parameters loaded across these modules** | **11,345,868** | — |
| **Task-specific checkpoint parameters (including dormant evidence head)** | **169,356** | Preference & failure-risk models |
| **Scoring-path task-specific parameters (excluding evidence head)** | **169,098** | Receives training gradients through preference / feasibility losses |

For reference, **43.28 MiB** is the mathematical float32 payload of 11,345,868 parameters (assuming all stored as 4-byte floats), **not a measured checkpoint file size, full GPU memory use or complete run-time footprint**. Actual `.pt` sizes depend on serialization, and input activations, feature buffers, CUDA context and Unity rendering consume additional memory.


**Not the same as checkpoint size:** `.pt` file sizes depend on the serialization format, dtype, optimizer states if stored, and checkpoint metadata. Actual model checkpoint byte sizes are **not verified from the current GitHub repository**, because the final weights are not bundled. Do not write `169k parameters = 169 KB`.

**Code evidence:**
- `sensors_revision/src/train_clear_view_preference_v40.py`: `ClearViewPreferenceNet`.
- `sensors_revision/src/train_feasibility_train80_v1.py`: `FeasibilityNet`.
- `results/training/seed_{7,42,99}/train_manifest.json`: preference hidden dimension `128`, features `512`, training-sample counts, and checkpoint paths/hashes where recorded.

## Training configurations: disclosed versus requiring confirmation

| Field | Available record / caveat |
|:--|:--|
| Preference trained seeds | **7, 42, 99** (independent main result records; training provenance should be backed by the actual logs) |
| Retained supervised steps | **35,610** over **3,640** trajectories capped at 30 actions |
| Preference hidden layers | 2 × 128 |
| Preference training epochs | 30 in released training loss curves/manifests |
| Preference seed-42 manifest | AdamW, batch size 128, LR 0.001, weight decay 0.0001; confirm configurations of other two final trained runs before asserting uniformity |
| Auxiliary evidence loss | **Effective weight zero** in released preference-only model, although a historical CLI flag in some manifests retains a nonzero argument |
| Failure-risk training | Separate class-weighted BCE; training script's defaults are **not** proof of final run-specific settings |
| Original simulator/feature-generation environment | Historical AutoDL sessions; clean-install reproduction and complete dependency pins not independently verified |

## Hardware evidence

**Reported in the manuscript:** cached-RGB and synthetic-history **offline** inference on an **NVIDIA RTX 4090 D** yielded median times **7.52 ms** at step 50 and **9.98 ms** at step 150. **Unity simulator execution was excluded**, so these values are **not** end-to-end robot/simulator step latency.

**Not currently verified for *all* final training runs:** GPU model(s), GPU RAM, CPU model, system RAM, OS version, CUDA driver/runtime, torch/torchvision versions, AI2-THOR/ProcTHOR versions, and exact per-seed checkpoint file sizes. The reported timing hardware should not be asserted as the hardware used for every training experiment.

### Safe environment capture commands (run on the relevant original machine)

```bash
python --version
python - <<'PY'
import platform
print('OS:', platform.platform())
try:
 import torch, torchvision
 print('torch:', torch.__version__)
 print('torchvision:', torchvision.__version__)
 print('cuda:', torch.version.cuda)
 print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
except ImportError as exc:
 print('PyTorch stack not installed:', exc)
PY
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m pip freeze > environment_observed_pip_freeze.txt
```

On the original experiment machine, add Python-readable checkpoint-size checks after confirming their filenames and access rights:

```bash
python - <<'PY'
from pathlib import Path
for path in ('PATH_TO_PREFERENCE_CHECKPOINT.pt', 'PATH_TO_FEASIBILITY_CHECKPOINT.pt'):
 p=Path(path)
 print(path, f'{p.stat().st_size / (1024**2):.3f} MiB' if p.is_file() else 'NOT FOUND')
PY
```

Review the resulting environment snapshot before publication: remove private local paths, user names, credentials and unrelated packages. Publish a **verified** environment lock or tested container recipe later; **do not invent pinned versions now**.
