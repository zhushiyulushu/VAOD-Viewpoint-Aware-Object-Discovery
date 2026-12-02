# Baseline adaptations and charged-action comparison protocol

This page documents **the authors' task-aligned comparison protocol**, not published performance of the named external systems. It accompanies Tables II and III in the manuscript.

## Shared evaluation contract

All seven methods are evaluated against the *same episode lists and evaluator-defined first clear view* in a fixed protocol: five actions (`MoveAhead`, `RotateLeft`, `RotateRight`, `LookUp`, `LookDown`), 300 **charged attempts** per episode, fixed camera/step geometry, and a target category. Camera pitch and yaw changes are charged exactly like translation actions; failed attempts consume budget. **No free panorama or privileged future observation** is permitted.

On iTHOR Test800, three VAOD trained seeds and three baseline evaluations are reported in the manuscript. On ProcTHOR OOD400, all seven methods share a **single frozen 400-task manifest**. CoW-adapted uses **RGB-D** whereas VAOD uses RGB; this is an input asymmetry and should never be concealed.

| Displayed method | Author's adapted implementation / signal | Important qualification | Released evidence |
|:--|:--|:--|:--|
| Random Feedback | Classical stochastic control using executed-action success feedback | Not a published learned model; iTHOR policy random seeds differ from VAOD training seeds | `results/ithor/baselines/random_feedback.json`; `results/procthor_ood400/random_feedback.json` |
| Scan-and-Advance | Fixed yaw/pitch scanning and forward moves | Deterministic control; repeated evaluation SD may be zero | `results/ithor/baselines/scan_advance.json`; OOD summary |
| PanoNav-inspired | CLIP-derived panoramic memory adapted to the target-category interface | **Four real 90° rotations** for a panorama, all charged; not the original system's official benchmark result | `sensors_revision/src/vaod_panonav_inspired_20261019.py`; `sensors_revision/src/evaluate_panonav_inspired_20261019.py`; OOD summary |
| EmbCLIP-adapted | Pretrained actor-weight-based adaptation | Different goal/action protocol from original; official model results must not be copied into this table | `sensors_revision/src/vaod_literature_adapted_policies_20261024.py`, `sensors_revision/src/evaluate_literature_adapted_20261024.py`, and relevant provenance records |
| CLIP-Nav-adapted | Category-goal prompt/CLIP-based adaptation | Converted to the five-action target-category task; does not preserve the original instruction-following benchmark | same adaptation code families and OOD summary |
| CoW-adapted | Open-vocabulary object-search adaptation using **RGB-D** | Additional depth makes observation inputs asymmetric; core/original dependencies may not be bundled | `sensors_revision/src/evaluate_paper_aligned_20261025.py`; `sensors_revision/src/paper_aligned_policies_20261025.py`; OOD summary |
| VAOD (ours) | Frozen ResNet-18 RGB features + preference MLP + feasibility MLP + two memory corrections | Offline *train-scene* graphs never queried by the online test-scene policy | `sensors_revision/src/`, `results/ithor/main/seed_{7,42,99}/` |

Source families listed above are evidence of *available repository files*, not proof that every final literature adaptation, external pretrained model, and checkpoint can be rebuilt from this public clone. Some baseline producers and dependencies were run outside the curated public repository.

## What the three repeats mean

- **VAOD:** three trained models, seeds `7`, `42`, `99`, on the same 800 fixed test episodes.
- **Random Feedback:** three randomized policy evaluations.
- **Other baselines:** repeated evaluations of frozen models/configurations; their sample SD need not reflect independent training variability.
- **OOD400:** the main manuscript table lists one evaluation per method. Do not attach iTHOR's three-run SD to these OOD results.

## Mandatory per-run publication checklist

For each baseline shown as `mean ± SD` in Table II, release a *separate* immutable row or JSON for each of the three runs containing `method`, `run_id`, `policy_seed`, `checkpoint_hash_if_any`, `episode_manifest_hash`, `S@50`, `S@100`, `S@200`, `S@300`, `PMean@300`, plus the evaluator version and configuration. Publish the script used to calculate the sample SD, and check that it exactly reproduces the displayed table.

The publicly audited repository currently contains **some earlier single-evaluation baseline summaries with values different from the final three-evaluation manuscript means**. They must remain clearly identified as historical source outputs, not be silently overwritten or asserted to contain the new paper's run records. The new `results/paper/*.csv` files are *summary tables transcribed from the PDF* only.

## Observation and implementation limitations

- PanoNav-inspired panoramic measurements are charged, not queried from ground-truth scene metadata.
- CoW-adapted receives RGB-D: do not state that all seven policies have identical sensor inputs.
- Original literature systems pursue heterogeneous goals. The `-adapted` results are neither claims of official reproduction of the original publications nor directly comparable against their published headline numbers.
- If any final producer script/checkpoint is unavailable, document that gap and an exact upstream citation rather than adding a fictitious command.
