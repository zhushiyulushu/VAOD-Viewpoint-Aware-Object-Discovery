# VAOD: Viewpoint-Aware Object Discovery for Mapless Indoor Navigation

**Research implementation, evaluation records, and reproducible figures for clear-view object discovery.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Environment](https://img.shields.io/badge/Environment-AI2--THOR%20%7C%20ProcTHOR-536878)](https://github.com/allenai/ai2thor)
[![Artifacts](https://img.shields.io/badge/Artifacts-verified%20summaries-366B61)](docs/RELEASE_VERIFICATION_20261109.txt)

**Authors:** Miao Fan, Shiyu Zhu, Chen Ma, Xiaoyu Ma, and Haoyi Xiong  
**Manuscript:** *Viewpoint-Aware Object Discovery for Mapless Indoor Navigation*  
**Code repository:** https://github.com/zhushiyulushu/VAOD-Viewpoint-Aware-Object-Discovery

> **Release scope.** This repository provides the released VAOD source files, fixed task records, final experimental summaries, integrity checks, and figure-generation code. It is **not yet a self-contained, one-command end-to-end training release**: large checkpoints, simulator assets, some external baseline implementations, and a fully pinned installation environment are not included.

## At a glance

VAOD considers a more specific objective than conventional object-goal navigation: **find a first-person viewpoint from which a requested object is clearly visible**, instead of merely approaching its location. A policy receives RGB observations and a target category, and selects one of five *charged* primitive actions. Target boxes and simulator state are used **only by the evaluator** to determine success.

**Main results:** **79.17 ± 2.07% Success@300** on 800 held-out iTHOR episodes (three training seeds), and **70.00% Success@300** on a frozen 400-episode ProcTHOR transfer benchmark (one frozen seed-42 policy, without retraining).

**Quick links:** [Method](#method) · [Task & metrics](#task-and-evaluation-protocol) · [Results](#experimental-results) · [Quick start](#quick-start) · [Figure reproduction](#figures-and-visualization) · [Reproducibility scope](#reproducibility-and-release-scope) · [Citation](#citation)

## Method

VAOD combines **two learned networks** with **two history-driven, deterministic mechanisms**. Privileged scene geometry is used only to construct *offline training labels*, never to guide the deployed policy on test scenes.

| Component | Role | Training / inference |
|:--|:--|:--|
| **Action-preference network** | Predicts five target-conditioned action scores from frozen ResNet-18 RGB features, a goal embedding, recent action/feedback history, and progress | Learns from training-scene viewpoint-graph soft preferences |
| **Action-failure network** | Estimates the likelihood that each action will fail physically | Separately trained with action-validity labels |
| **RGB long-term memory** | Penalizes repeating actions at visually similar revisited viewpoints | Deterministic online memory, not a learned third network |
| **Action-feedback relative coverage** | Encourages less-visited relative cells and orientations when exploration stagnates | Deterministic dead reckoning from executed actions and binary feedback |

**Training-to-deployment boundary**

```text
TRAINING SCENES (offline)                     TEST SCENES (online)
Viewpoint graph + action validity             RGB frame + target category
          |                                              |
          v                                              v
  Soft action preferences                       Frozen ResNet-18 features
  + action-validity labels                                 |
          |                                     +----------+----------+
          v                                     |                     |
  Train preference MLP                  Preference MLP       Failure-risk MLP
  and failure-risk MLP                          |                     |
                                                +----------+----------+
                                                           |
                               RGB revisit penalties + feedback-based coverage
                                                           |
                                                           v
                                                  Select one of 5 actions
                                                           |
                                                           v
                                                Execute; store action feedback
```

The online policy uses **no test-scene viewpoint graph, global map, ground-truth pose, object coordinates, future observation, or evaluator-provided object bounding box**. See the method code in [`sensors_revision/src/`](sensors_revision/src/) and the protocol notes in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Task and evaluation protocol

An episode specifies a scene, a start configuration, and a target category. The policy observes a **300 × 300 RGB image**, the target category, and its own previous actions and execution feedback. The evaluated action set is:

| Primitive action | Simulator change |
|:--|:--|
| `MoveAhead` | Move forward 0.25 m |
| `RotateLeft` / `RotateRight` | Rotate the body by 90° |
| `LookUp` / `LookDown` | Change camera horizon by 30° |

Every action attempt consumes one step, including failed moves and camera changes. There is no free panorama or uncharged exploration action.

**Evaluator-only clear-view criterion.** A target instance must be marked visible by the simulator and have a valid 2-D image bounding box with width and height at least **10 pixels**, and normalized area between **0.005 and 0.60**. The setup uses an AI2-THOR visibility distance of **1.5 m**. Initial configurations that already meet the criterion are excluded from the constructed evaluation tasks. These evaluator thresholds are not observed by the policy.

We use the following metrics:

- **Success@K (S@K):** percentage of episodes in which a qualifying target view is found within at most `K` charged actions.
- **PMean@300:** mean discovery cost, where a success is charged its first discovery step and a failure is charged **301**. This is *not* the average number of actions over successful episodes alone.

### Datasets and splits

| Collection | Role | Scenes / houses | Evaluated episodes |
|:--|:--|--:|--:|
| AI2-THOR / iTHOR | Training | 80 scenes | 6,400 |
| AI2-THOR / iTHOR | Validation (evaluated subset) | 19 scenes | 760 |
| AI2-THOR / iTHOR | Held-out test | 20 scenes | 800 |
| ProcTHOR-10K official test split | Frozen single-room transfer | 40 houses | 400 |

The iTHOR test set has 40 fixed episodes per scene, with 200 episodes per room type. ProcTHOR transfer uses 10 episodes per house (11 kitchens, 10 living rooms, 10 bedrooms, and 9 bathrooms). The **same frozen ProcTHOR task manifest** is shared by all seven evaluated methods.

**Data resources:** [AI2-THOR](https://github.com/allenai/ai2thor) · [ProcTHOR-10K](https://github.com/allenai/procthor-10k) · [iTHOR evaluation episodes](data/episodes/test_episodes.jsonl) · [Scene split record](data/splits/scene_split.json) · [ProcTHOR OOD400 episodes](data/procthor_ood400/episodes.jsonl).

The repository contains *staged manifests and selected result artifacts*, not complete redistributed simulator scene assets. Run-specific evaluation manifests govern the reported 760-episode validation subset; do not assume every staged validation-list file is identical to that subset without checking its episode count and run provenance.

## Experimental results

### iTHOR: held-out 800-episode test set

The VAOD row reports **mean ± sample standard deviation over three training seeds (7, 42, 99)**. Other entries are single evaluations under the paper's common clear-view protocol.

| Method | Success@50 (%) | Success@100 (%) | Success@200 (%) | Success@300 (%) | PMean@300 ↓ |
|:--|--:|--:|--:|--:|--:|
| **VAOD (ours)** | **52.21 ± 3.15** | **64.58 ± 3.51** | **74.42 ± 2.06** | **79.17 ± 2.07** | **106.13 ± 6.67** |
| Random Feedback | 30.75 | 40.25 | 53.62 | 61.50 | 167.41 |
| Scan-and-Advance | 25.50 | 33.75 | 45.00 | 52.25 | 186.44 |
| PanoNav configuration | 26.13 | 27.88 | 28.13 | 28.50 | 221.30 |
| EmbCLIP configuration | 13.88 | 14.12 | 14.12 | 14.12 | 259.42 |
| CLIP-Nav configuration | 18.62 | 18.88 | 19.00 | 19.00 | 246.11 |
| CoW (RGB-D) configuration | 18.62 | 19.38 | 19.88 | 19.88 | 243.88 |

**Source:** [`results/ithor/main/`](results/ithor/main/) contains the final seed-wise summaries and run manifests. Selected baseline summaries are in [`results/ithor/baselines/`](results/ithor/baselines/). These are results of *evaluated configurations in this task*, not the original papers' published benchmark scores. CoW additionally uses depth; the VAOD policy uses RGB.

### ProcTHOR: frozen, cross-dataset transfer

VAOD uses the frozen **seed-42** policy and the same target vocabulary, **without retraining or tuning**. All rates below are percentages for a common 40-house, 400-episode task list.

| Method | Success@100 (%) | Success@200 (%) | Success@300 (%) |
|:--|--:|--:|--:|
| **VAOD (ours)** | **54.25** | **64.50** | **70.00** |
| Random Feedback | 34.00 | 43.25 | 50.25 |
| Scan-and-Advance | 28.50 | 39.75 | 47.00 |
| PanoNav configuration | 37.25 | 40.25 | 40.25 |
| EmbCLIP configuration | 16.00 | 16.00 | 16.00 |
| CLIP-Nav configuration | 31.25 | 32.25 | 32.25 |
| CoW (RGB-D) configuration | 25.25 | 25.75 | 25.75 |

**Source:** [`results/procthor_ood400/`](results/procthor_ood400/) contains the seven summaries, with additional audits under [`results/procthor_ood400/audit/`](results/procthor_ood400/audit/). The frozen episode manifest is [`data/procthor_ood400/episodes.jsonl`](data/procthor_ood400/episodes.jsonl), SHA-256:

```text
aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec
```

The ProcTHOR evaluations include a documented handling procedure for invalid all-white rendered RGB frames. VAOD's transfer result combines 312 earlier quality-checked episodes with 88 episodes completed under observation-hold recovery. These details, the 40-house sample, and the single evaluated VAOD seed constrain generalization claims; consult the manuscript and audit records.

### Validation ablations (seed 42)

| Configuration | Success@300 (%) | Change vs. full VAOD (pp) |
|:--|--:|--:|
| Full VAOD | 80.92 | — |
| Without relative coverage | 78.82 | −2.11 |
| Without RGB long-term memory | 64.87 | −16.05 |
| Without failure-risk scoring | 81.58 | +0.66 |
| Without action/feedback inputs | 74.74 | −6.18 |
| Rule-only control | 34.74 | −46.18 |

The largest individual removal drop in this validation table occurs without RGB long-term memory. Removing failure-risk scoring slightly increases Success@300 but also increases unsuccessful action attempts, so its role should be interpreted as an action-feasibility trade-off. The relative-coverage ablation exhibits a pre-activation difference at Success@100; its result should not be presented as an isolated causal estimate. Records are in [`results/ithor/ablations/`](results/ithor/ablations/); the paper's rule-only row is internally labeled `A6` in some artifacts.

## Quick start

**This quick start verifies the released records; it does not retrain VAOD or launch the Unity simulator.** The reported artifact check was run using Python 3.11.

```bash
git clone https://github.com/zhushiyulushu/VAOD-Viewpoint-Aware-Object-Discovery.git
cd VAOD-Viewpoint-Aware-Object-Discovery

# Standard-library-only verification of summaries, fixed tasks, and Fig. 3 inputs
python tools/verify_publication_artifacts.py --repo . --check-figure
```

Expected terminal message:

```text
GITHUB_ARTIFACT_DATA_CHECK_PASS
```

This verifies the consistency of the released **result summaries, task hash, and Figure 3 provenance**, not a fresh training run or a full AI2-THOR rollout.

### Recreate Figure 3 on CPU

```bash
python -m pip install matplotlib
python figures/plot_fig3_final_linebar.py --repo .
```

The plotting script reads the recorded 30-epoch preference-training CSV files and final seed-wise test summaries, checks the expected success means, and writes a vector PDF, a 300-dpi PNG, and a provenance JSON file to [`figures/outputs/`](figures/outputs/). **It does not require a GPU or the simulator.**

![VAOD training loss and budgeted success](figures/outputs/fig3_final_loss_lines_success_bars_28pt.png)

*Figure 3: (a) Three preference-network training-loss curves. (b) Five action-budget Success@K means with sample-standard-deviation error bars across training seeds.*

For the original room-wise figure, see [`figures/outputs/fig4_original.pdf`](figures/outputs/fig4_original.pdf), [`figures/inputs/fig4_metrics.json`](figures/inputs/fig4_metrics.json), and [`figures/plot_fig3_fig4_original.py`](figures/plot_fig3_fig4_original.py). The original plotting entry point and its environment-specific dependencies should be checked before rerunning it.

## Repository structure

```text
VAOD-Viewpoint-Aware-Object-Discovery/
├── README.md                      Project overview and verified results
├── CITATION.cff                   Machine-readable citation metadata
├── src/vaod/                      Simulator/task utilities
├── sensors_revision/
│   ├── src/                       VAOD model, training, and evaluation code
│   └── scripts/                   Selected frozen-protocol verification
├── data/
│   ├── episodes/                  Staged iTHOR episode lists
│   ├── splits/                    Scene split metadata
│   └── procthor_ood400/           Frozen transfer task manifest
├── results/
│   ├── training/                  Three training-loss curves and manifests
│   ├── ithor/                     Main, baseline, and ablation summaries
│   └── procthor_ood400/           Seven OOD400 results and audit evidence
├── figures/                       Figure sources, inputs, and outputs
├── tools/                         Read-only artifact verification
└── docs/                          Protocol, provenance, and release notes
```

For a direct map of paper claims to files, see [`docs/PAPER_ARTIFACT_INDEX.md`](docs/PAPER_ARTIFACT_INDEX.md). Original relative source paths are intentionally retained when moving them could break historical Python imports.

## Reproducibility and release scope

| Capability | Current release | How to access it |
|:--|:--|:--|
| Verify final iTHOR three-seed summaries | **Available** | [`tools/verify_publication_artifacts.py`](tools/verify_publication_artifacts.py) |
| Verify frozen ProcTHOR OOD400 summaries and task digest | **Available** | Same verifier; [`results/procthor_ood400/`](results/procthor_ood400/) |
| Verify A4 validation result and selected ablation records | **Available** | [`results/ithor/ablations/`](results/ithor/ablations/) |
| Regenerate Fig. 3 without GPU | **Available** | [`figures/plot_fig3_final_linebar.py`](figures/plot_fig3_final_linebar.py) |
| Inspect original Fig. 4 and metrics | **Available** | [`figures/inputs/fig4_metrics.json`](figures/inputs/fig4_metrics.json) |
| Full simulator installation and end-to-end training from scratch | **Not yet validated as a turnkey workflow** | [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) |
| Final learned checkpoint downloads | **Not bundled in this repository** | See model training/run manifests; no public checkpoint URL is claimed |
| Complete original implementations of external comparison methods | **Not all bundled** | Evaluated summary records are released; third-party implementations remain governed by their own licenses |

The source modules have been checked for Python syntax, but **not every full training and inference command has been rerun in a clean installation**. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the recorded protocol and outstanding command-level validation. Prior experiments used multiple AutoDL instances; the published records are a curated archive rather than newly generated runs.

## Citation

If this repository or its evaluation artifacts support your work, please cite the accompanying manuscript:

> **Viewpoint-Aware Object Discovery for Mapless Indoor Navigation**  
> Miao Fan, Shiyu Zhu, Chen Ma, Xiaoyu Ma, and Haoyi Xiong.

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Publication venue, year, and DOI should be added after a public bibliographic record is available; no acceptance status is claimed here.

## Acknowledgments and third-party resources

This research uses [AI2-THOR](https://github.com/allenai/ai2thor) and [ProcTHOR-10K](https://github.com/allenai/procthor-10k). Comparisons refer to research on EmbCLIP, CLIP-Nav, CoW, and PanoNav; please consult the respective original publications and software terms when using those methods. Their reported scores here are measured under **this repository's clear-view discovery protocol**, not taken from the source papers' original benchmark tables.

**Licensing note:** The repository does not currently declare a blanket license covering all included or referenced materials. Code, simulator assets, pretrained weights, and third-party dependencies may have different redistribution requirements. Do not assume that external assets are included or freely redistributable.

## Questions and maintenance

Please use [GitHub Issues](https://github.com/zhushiyulushu/VAOD-Viewpoint-Aware-Object-Discovery/issues) to report documentation problems or questions about the released artifacts. When reporting a result discrepancy, include the relevant seed, episode-manifest identifier, result file, and integrity-check output. Do **not** post authentication tokens, private paths containing credentials, or copyrighted third-party weights.
