<div align="center">

# VAOD: Viewpoint-Aware Object Discovery for Mapless Indoor Navigation

**Learning where to look, not merely where to go.**

[![Paper](https://img.shields.io/badge/Paper-Manuscript%20Draft-64748b)](#citation)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](docs/REPRODUCIBILITY.md)
[![Benchmark](https://img.shields.io/badge/Benchmark-iTHOR%20%7C%20ProcTHOR-436d78)](docs/DATASET_PROTOCOL.md)
[![Results](https://img.shields.io/badge/Results-paper--aligned-387b68)](docs/RESULTS.md)

**[Method](#method) · [Results](#main-results) · [Installation & checks](#quick-start) · [Data protocol](docs/DATASET_PROTOCOL.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Artifacts](docs/PAPER_ARTIFACT_INDEX.md)**

</div>

<p align="center">
  <img src="assets/vaod_motivation.png" alt="Illustration of exhaustive scanning, greedy local search, and VAOD viewpoint discovery" width="100%">
</p>

> **Figure note:** The illustration is conceptual, not an example of measured policy trajectories. The preview above was cropped from the accompanying manuscript draft.

## Overview

A robot may reach a target's vicinity without obtaining a sufficiently clear view of it. **VAOD** studies *single-room, mapless, target-conditioned object discovery*: given a target category and current RGB observation, the policy must obtain its first qualifying view within a budget of charged primitive camera/body actions.

VAOD combines **two trained predictors** and **two deterministic history mechanisms**:

1. **Graph-supervised action preferences:** offline viewpoint graphs constructed **only from training scenes** provide distance-based soft supervision for a target-conditioned RGB policy.
2. **Auxiliary action-failure predictor:** estimates the risk of unsuccessful primitive transitions and discourages infeasible choices; its main observed benefit is fewer failed actions, **not a demonstrated gain in 300-action success**.
3. **RGB long-term memory:** discourages repeated actions at visually similar revisited viewpoints.
4. **Action-feedback relative coverage:** uses dead reckoning from executed actions and binary feedback to encourage unexplored relative cells/orientations when a conditional trigger activates from step 101 onward.

The **deployed policy does not receive** a test-scene viewpoint graph, global map, ground-truth pose, target location, future RGB frames, or evaluator-side bounding boxes. The success evaluator is separate from the policy.

<p align="center">
  <img src="assets/vaod_framework.png" alt="VAOD offline graph supervision and online RGB/action-feedback policy overview" width="100%">
</p>

## Main results

All Success@K entries denote the percentage of episodes that first satisfy the fixed clear-view criterion within **K charged actions**. **PMean@300** assigns a discovery its first-success action and a failure a cost of **301**; lower is better. **Do not interpret PMean as the mean length of successful trajectories alone.**

### iTHOR Test800 — 20 unseen scenes, 800 episodes

Values are **mean ± sample standard deviation over three evaluations**. VAOD's evaluations use **three training seeds: 7, 42, and 99**. Random Feedback varies its policy random seeds; other comparison rows represent repeated evaluations of frozen policies. These sources of variability are **not identical**.

| Method | S@50 (%) | S@100 (%) | S@200 (%) | S@300 (%) | PMean@300 ↓ |
|:--|--:|--:|--:|--:|--:|
| **VAOD (ours)** | **52.21 ± 3.15** | **64.58 ± 3.51** | **74.42 ± 2.06** | **79.17 ± 2.07** | **106.13 ± 6.67** |
| Random Feedback | 30.79 ± 0.90 | 41.42 ± 1.09 | 52.71 ± 0.29 | 61.38 ± 0.43 | 167.17 ± 1.42 |
| Scan-and-Advance | 25.50 ± 0.00 | 33.75 ± 0.00 | 45.00 ± 0.00 | 52.25 ± 0.00 | 186.44 ± 0.00 |
| PanoNav-inspired | 26.04 ± 0.14 | 28.17 ± 0.40 | 28.46 ± 0.47 | 28.83 ± 0.47 | 220.59 ± 1.15 |
| EmbCLIP-adapted | 14.04 ± 0.14 | 14.33 ± 0.19 | 14.38 ± 0.25 | 14.38 ± 0.25 | 258.85 ± 0.54 |
| CLIP-Nav-adapted | 18.42 ± 0.19 | 18.75 ± 0.12 | 18.96 ± 0.07 | 18.96 ± 0.07 | 246.36 ± 0.24 |
| CoW-adapted (RGB-D) | 18.54 ± 0.07 | 19.33 ± 0.07 | 19.83 ± 0.07 | 19.83 ± 0.07 | 244.04 ± 0.19 |

VAOD exceeds the strongest S@300 baseline, Random Feedback, by **17.79 percentage points**. The reported paired, 20-scene bootstrap comparison uses **20,000 resamples**, giving a 95% CI of **[13.50, 22.08] pp** for VAOD minus Random Feedback. The three-seed standard deviation is *not* a scene-level confidence interval.

**Important baseline qualification:** `-inspired` / `-adapted` methods are task-aligned implementations evaluated with VAOD's five-action, clear-view protocol. **These are not official results reported by the original papers.** PanoNav-inspired uses four actual, charged 90° panoramic rotations; CoW-adapted additionally uses depth. See [baseline provenance](docs/BASELINES.md).

### ProcTHOR OOD400 — frozen cross-dataset evaluation

The **same iTHOR-trained seed-42 VAOD policy**, without OOD retraining or tuning, was evaluated on **400 episodes from 40 single-room houses** drawn from the ProcTHOR-10K official test collection. The frozen tasks cover **16 of the 20** target categories.

| Method | S@100 (%) | S@200 (%) | S@300 (%) |
|:--|--:|--:|--:|
| **VAOD (ours)** | **54.25** | **64.50** | **70.00** |
| Random Feedback | 34.00 | 43.25 | 50.25 |
| Scan-and-Advance | 28.50 | 39.75 | 47.00 |
| PanoNav-inspired | 37.25 | 40.25 | 40.25 |
| EmbCLIP-adapted | 16.00 | 16.00 | 16.00 |
| CLIP-Nav-adapted | 31.25 | 32.25 | 32.25 |
| CoW-adapted (RGB-D) | 25.25 | 25.75 | 25.75 |

The transfer evaluation is **single-seed**, uses a frozen 40-house subset, and includes documented invalid-RGB handling. VAOD's 400 episodes comprise **312 earlier quality-checked episodes plus 88 completed with observation-hold recovery**. This is a measured **simulator** transfer result, not a general claim of physical-robot or unseen-distribution robustness. See [dataset provenance](docs/DATASET_PROTOCOL.md) and [reproducibility limitations](docs/REPRODUCIBILITY.md).

### Val760 — ablation study (seed 42)

| Variant | S@50 (%) | S@100 (%) | S@300 (%) | Failed actions (%) |
|:--|--:|--:|--:|--:|
| Full VAOD | 60.00 | 71.58 | 80.92 | 12.23 |
| A1: without relative coverage | 60.00 | 70.13 | 78.82 | 11.24 |
| A2: without RGB long-term memory | 55.66 | 60.00 | 64.87 | 25.37 |
| A3: without failure-risk penalty | 57.50 | 67.50 | 81.58 | 14.31 |
| A4: without action/feedback input | 48.42 | 59.08 | 74.74 | 22.15 |
| A5: rule-only control | 33.29 | 34.21 | 34.74 | 41.59 |

Disabling failure-risk scoring slightly **raises** S@300 (80.92% → 81.58%) while **increasing** failed actions (12.23% → 14.31%). This supports an action-feasibility trade-off, **not** an unconditional success benefit. A1 and Full also differ at S@100, before coverage may activate, so their S@300 contrast should **not** be interpreted as an isolated causal estimate of the coverage module.

**Full tables, delta conventions, and provenance:** [docs/RESULTS.md](docs/RESULTS.md) · [paper-aligned CSVs](results/paper/)

## Human evaluation of the clear-view criterion

A **completed, blinded human-recognizability audit** used **80 stratified RGB frames from Val760**: 40 satisfying the fixed evaluator criterion and 40 not satisfying it. Two independent raters were shown the **unannotated RGB images and target category names**; no evaluator bounding boxes or visibility labels were used as their judgment inputs.

| Measure | Reported result |
|:--|--:|
| Images evaluated | **80** (40 criterion-positive; 40 criterion-negative) |
| Independent raters | **2** |
| Inter-rater agreement | **72/80 (90.0%)** |
| Cohen's κ | **0.80** |
| Criterion-positive frames judged recognizable by both raters | **36/40** |
| Criterion-negative frames judged unrecognizable by both raters | **36/40** |

The thresholds were kept fixed. This audit assesses correspondence between the **simulator-defined clear-view proxy** and **human recognizability on the evaluated sample**; it is not an estimate of real-world robot success or naturally occurring scene prevalence. See [human-audit protocol and analysis](docs/HUMAN_AUDIT.md).


## Task protocol at a glance

| Item | Frozen setting |
|:--|:--|
| Policy input | 300 × 300 RGB, target category, previous action/success feedback |
| Actions | `MoveAhead` (0.25 m), `RotateLeft/Right` (90°), `LookUp/Down` (30°) |
| Action budget | 300 **attempted**, charged primitive actions per evaluation |
| Training supervision | 3,640 retained trajectories, ≤30 actions per trajectory, 35,610 supervised steps; 80 iTHOR training scenes |
| Clear view (evaluator only) | Simulator instance visibility, bbox width/height ≥10 px, normalized area 0.005–0.60, visibility distance 1.5 m |
| iTHOR splits | 80 train / 20 validation / 20 held-out test scenes; reported Val760 uses 19 validation scenes, Test800 uses 20 test scenes |
| ProcTHOR frozen subset | 40 houses × 10 episodes; 11 kitchens, 10 living rooms, 10 bedrooms, 9 bathrooms |

**The 30-action training-trajectory cap and 300-action evaluation budget are distinct.** The stored task manifest may contain `max_steps=30`; evaluation explicitly uses a 300-action override. The progress input saturates after 30 actions. **No matched 300-action trajectory-training comparison was conducted.** Details: [dataset protocol](docs/DATASET_PROTOCOL.md).

## Quick start

The following commands **verify released summaries and regenerate a paper plot**. They do *not* train a model or run the Unity simulator.

```bash
git clone https://github.com/zhushiyulushu/VAOD-Viewpoint-Aware-Object-Discovery.git
cd VAOD-Viewpoint-Aware-Object-Discovery
python tools/verify_publication_artifacts.py --repo . --check-figure
```

Expected success marker:

```text
GITHUB_ARTIFACT_DATA_CHECK_PASS
```

To regenerate Figure 3 on CPU:

```bash
python -m pip install matplotlib
python figures/plot_fig3_final_linebar.py --repo .
```

The repository currently **does not provide a validated, fully pinned, one-command end-to-end training + simulator evaluation workflow**. Do not equate these read-only checks with independent reproduction. See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and the [release checklist](docs/RELEASE_CHECKLIST.md).

<p align="center">
  <img src="figures/outputs/fig3_final_loss_lines_success_bars_28pt.png" alt="Three-seed training loss and iTHOR discovery success by action budget" width="82%">
</p>

## Model size and computation

The two trained networks have **169,356 parameters in total** (preference network **94,087**; failure-risk network **75,269**), counting the preference checkpoint's evidence head, whose auxiliary loss weight is zero. The frozen **ResNet-18 feature extractor with its classifier replaced by `Identity` has 11,176,512 parameters**, giving **11,345,868 parameters** when the frozen encoder and both predictor checkpoints are counted together. **Only the two compact prediction networks are task-trained**; the ResNet-18 encoder is frozen. These are **parameter counts, not checkpoint sizes**.

The manuscript reports **median offline policy-inference times of 7.52 ms (step 50) and 9.98 ms (step 150) on an NVIDIA RTX 4090 D**, measured with cached RGB and synthetic action histories. **Unity execution and full image rendering are excluded.** Exact per-run training hardware, software versions and checkpoint byte sizes are documented from the original AutoDL records, rather than inferred from this timing measurement. See [model and environment details](docs/MODEL_HARDWARE.md).

## Repository map

```text
.
├── README.md / CITATION.cff
├── assets/                     Preview crops from the manuscript
├── docs/                       Dataset, baselines, results, environment, evidence
├── results/
│   ├── paper/                  Paper-aligned summary CSVs (not new evaluations)
│   ├── ithor/                  Available source summaries for seeds and ablations
│   ├── procthor_ood400/        Seven transfer summaries + audits
│   └── training/               Training loss curves and manifests
├── data/                       Frozen episode manifests and scene splits
├── figures/                    Available figure scripts and plots
├── sensors_revision/src/       Final-model-family training/evaluation code + historical stages
├── src/vaod/                  Simulator/task utilities and historical source
└── tools/                      Read-only artifact verifier and human-audit scoring helper
```

**[Paper-to-file index](docs/PAPER_ARTIFACT_INDEX.md)** distinguishes released original records, manuscript-aligned aggregate tables, and unreleased materials.

## What is—and is not—released

| Item | Public release status |
|:--|:--|
| Core VAOD source modules, split records, OOD400 task list | Available |
| Main three-seed per-run iTHOR summaries and 30-epoch training traces | Available |
| Paper-aligned aggregate baseline tables and OOD400/Val760 summaries | Available (original per-run source files for every updated baseline may not be public) |
| CPU-only summary verifier and Figure 3 regeneration | Available |
| Final trained model checkpoint **weights** | **Not currently bundled**; hashes/manifests do not replace weight files |
| Full third-party baseline implementation dependencies | Not all bundled; consult upstream licenses |
| Human-recognizability audit protocol, manuscript statistics and scoring utility | Documented in [human-audit notes](docs/HUMAN_AUDIT.md) and [`tools/human_audit/`](tools/human_audit/) |
| Fully pinned environment and clean-install end-to-end reproduction | Not yet independently validated |

## Citation

The accompanying work is a **manuscript draft**. Do not interpret the journal-template header as publication or acceptance. A public manuscript PDF, DOI, and final publication citation should be linked here only after the authors approve their release and the bibliographic record exists.

For citation metadata, consult [CITATION.cff](CITATION.cff) or the manuscript itself.

## Acknowledgments, attribution, and licenses

VAOD uses the [AI2-THOR](https://github.com/allenai/ai2thor), [ProcTHOR](https://github.com/allenai/procthor-10k), [PyTorch](https://pytorch.org/), and [torchvision](https://pytorch.org/vision/) ecosystems. Literature-inspired baselines cite the original EmbCLIP, CLIP-Nav, CoW, and PanoNav publications; **our adapted numbers must not be attributed as official results of those authors**.

**No blanket repository license is asserted:** redistribution of external code, simulator assets, model weights, and paper assets requires checking their respective rights. Add a project `LICENSE` only after the authors choose one and confirm permissions. Do not upload private AutoDL paths, credentials, or unlicensed pretrained weights.

For questions or reproducibility reports, open a [GitHub Issue](https://github.com/zhushiyulushu/VAOD-Viewpoint-Aware-Object-Discovery/issues) with the seed, task manifest, source summary, and verification output.
