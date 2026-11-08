# VAOD: Viewpoint-Aware Object Discovery for Mapless Indoor Navigation

Research code and selected evaluation artifacts accompanying the manuscript **Viewpoint-Aware Object Discovery for Mapless Indoor Navigation**.

## Overview

VAOD addresses target-conditioned, *clear-view object discovery* in mapless single-room environments. Given a category and first-person RGB observations, the policy selects one of five charged actions: `MoveAhead`, `RotateLeft`, `RotateRight`, `LookUp`, or `LookDown`. Success is evaluated using an instance-level clear-visibility criterion; evaluator-side bounding boxes and simulator poses are **not** policy inputs.

The final frozen method has four components:

1. **Preference network:** RGB-conditioned action preference trained with soft targets from viewpoint graphs of **training scenes only**.
2. **Failure-risk network:** a separately trained MLP estimating unsuccessful primitive actions.
3. **RGB long-term memory:** a deterministic revisit penalty based on past visual features and executed actions.
4. **Action-feedback relative coverage:** a deterministic correction using successful actions and relative dead reckoning.

Both learned networks use frozen ResNet-18 visual features. The final method does **not** use the project's earlier LightGBM policy. Neither test-scene viewpoint graphs nor evaluator annotations are passed to the deployed policy.

## Results

### Held-out iTHOR test set

800 fixed episodes across 20 held-out scenes and 20 target categories. VAOD reports mean ± sample standard deviation over three training seeds; individual comparison configurations use single evaluations.

| Method | Success@300 (%) | PMean@300 (actions) |
|:--|--:|--:|
| **VAOD (ours)** | **79.17 ± 2.07** | **106.13 ± 6.67** |
| Random Feedback | 61.50 | 167.41 |
| Scan-and-Advance | 52.25 | 186.44 |
| PanoNav configuration | 28.50 | 221.30 |
| EmbCLIP configuration | 14.12 | 259.42 |
| CLIP-Nav configuration | 19.00 | 246.11 |
| CoW (RGB-D) | 19.88 | 243.88 |

See [`results/ithor/main/`](results/ithor/main/) for the final three-seed summaries and [`results/ithor/ablations/`](results/ithor/ablations/) for the selected validation ablations. `Success@K` is the percentage of episodes that achieve clear-view discovery within `K` charged actions. `PMean@300` assigns a cost of 301 to episodes that do not succeed within 300 actions.

### ProcTHOR scene transfer

The frozen seed-42 model was evaluated without retraining on **400 episodes from 40 single-room houses** in the ProcTHOR-10K test split. The target-category vocabulary was unchanged.

| Method | Success@100 (%) | Success@200 (%) | Success@300 (%) |
|:--|--:|--:|--:|
| **VAOD (ours)** | **54.25** | **64.50** | **70.00** |
| Random Feedback | 34.00 | 43.25 | 50.25 |
| Scan-and-Advance | 28.50 | 39.75 | 47.00 |
| PanoNav configuration | 37.25 | 40.25 | 40.25 |
| EmbCLIP configuration | 16.00 | 16.00 | 16.00 |
| CLIP-Nav configuration | 31.25 | 32.25 | 32.25 |
| CoW (RGB-D) | 25.25 | 25.75 | 25.75 |

The common frozen task manifest is [`data/procthor_ood400/episodes.jsonl`](data/procthor_ood400/episodes.jsonl), with SHA-256:

```text
aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec
```

The seven outcome summaries and available audits are in [`results/procthor_ood400/`](results/procthor_ood400/). These are independently evaluated configurations under the paper's clear-view task, **not scores reproduced from the cited papers' original benchmark tables**. The CoW configuration additionally uses depth input. The ProcTHOR measurements include a documented observation-hold safeguard for invalid rendered RGB frames; see the manuscript and the audit records for the evaluator-version caveat.

## Repository layout

| Location | Purpose |
|:--|:--|
| `src/vaod/` | Environment and task support code |
| `sensors_revision/src/` | Frozen VAOD model, training, and evaluation implementation |
| `sensors_revision/scripts/`, `sensors_revision/configs/` | Supporting entry points and configurations |
| `data/` | Split and episode manifests where redistribution is permitted |
| `results/ithor/` | Final three-seed test summaries and validation ablations |
| `results/procthor_ood400/` | Frozen-transfer summaries and audit evidence |
| `figures/` | Source scripts and data for manuscript figures |
| `docs/` | Provenance, protocol details, and release-check records |
| `tools/verify_publication_artifacts.py` | Read-only consistency checks for the released records |

Some source paths retain the experiment directory structure to preserve existing Python imports. Historical or external comparison projects are not necessarily redistributed in full.

## Verify the released results

Python 3.11 is used in the recorded AutoDL environment. The artifact integrity check itself requires only the Python standard library:

```bash
python tools/verify_publication_artifacts.py --repo . --check-figure
```

Expected final line: `GITHUB_ARTIFACT_DATA_CHECK_PASS`. This confirms the released summaries, fixed task identifier, and Fig. 3 provenance; it is **not** a claim that training and real-time Unity navigation have been rerun.

## Reproduce Figure 3 (CPU only)

The figure combines the three authentic preference-network training-loss CSV files and the three final iTHOR evaluation summaries:

```bash
python figures/plot_fig3_final_linebar.py --repo .
```

This exports a vector PDF, PNG, and an input-file hash report under `figures/outputs/`. Requires Matplotlib. Panel (a) shows three training-loss curves; panel (b) shows the five action budgets as mean Success@K bars with sample-standard-deviation error bars.

## Data and implementation notes

- Upstream simulator: [AI2-THOR](https://github.com/allenai/ai2thor)
- Procedural environments: [ProcTHOR-10K](https://github.com/allenai/procthor-10k)
- The original episode manifests, simulator settings, and evaluation threshold definitions must remain fixed for meaningful comparisons.
- Training checkpoints, large simulator assets, and external pretrained model weights are not silently bundled. Where absent, these must be obtained or regenerated separately.
- Exact end-to-end training and real-time navigation reproduction may require compatible AI2-THOR/Unity and model-weight environments; see [`docs/`](docs/) and the source entry points.
- The reported training-seed standard deviations are not confidence intervals for randomly sampled new environments.

## Citation

Please cite the associated VAOD manuscript. A machine-readable citation is available in [`CITATION.cff`](CITATION.cff); bibliographic details can be updated when a public publication record becomes available.

## Redistribution

No blanket license for all included and referenced third-party software, models, or simulator assets is implied. Preserve original attributions and check applicable licenses before redistributing additional external code or weights.
