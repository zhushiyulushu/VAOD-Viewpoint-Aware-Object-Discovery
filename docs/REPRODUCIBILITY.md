# Reproducibility: verified public artifacts versus unreleased dependencies

**Status: artifact-audit reproducible; full end-to-end simulator/training reproduction not independently validated from a clean public checkout.** This is a limitation of the current release, not a claim that the reported results are newly rerun.

## 1. Source of truth and code families

The main manuscript result uses the frozen **LongMem-v4 / action-feedback relative-coverage** strategy, with two independently trained MLPs (preference and feasibility) over **frozen ResNet-18 RGB features**, and deterministic RGB long-term memory and dead-reckoned relative coverage. The presence of older code families under `src/vaod/` or dated experimental paths does **not** imply that LightGBM, older recovery strategies, or alternate encoders are the final tested policy.

Source references:

- `sensors_revision/src/train_clear_view_preference_v40.py`
- `sensors_revision/src/train_feasibility_train80_v1.py`
- `sensors_revision/src/vaod_longmem_policy_v1.py` and `vaod_coverage_policy_v4.py`
- `sensors_revision/src/evaluate_live_rgb_longmem_v4_test_frozen.py`
- `sensors_revision/src/evaluate_live_rgb_multibudget_v2.py`
- `results/ithor/main/seed_{7,42,99}/summary.json`

These paths indicate available research code; **the exact successful CLI invocations have not all been independently validated against a fresh checkout**.

## 2. Verified quick checks (no GPU or Unity)

The repository's existing verifier checks selected frozen published summaries/manifest hashes and Figure 3 inputs:

```bash
python tools/verify_publication_artifacts.py --repo . --check-figure
```

Expected success marker:

```text
GITHUB_ARTIFACT_DATA_CHECK_PASS
```

Regenerate the available Figure 3 from published per-seed CSVs, using Python 3.11 and matplotlib:

```bash
python -m pip install matplotlib
python figures/plot_fig3_final_linebar.py --repo .
```

Do not describe these commands as retraining or re-executing the simulator.

## 3. Main benchmark protocol

- Fixed iTHOR held-out `Test800`: 20 scene-disjoint test scenes, 40 episodes per scene, 20 target categories.
- `Val760`: frozen 19-scene validation subset, 40 episodes per scene; one excluded corrupted validation scene (`FloorPlan21`).
- Offline graph labels and all fitted components use training-scene information only. No online graph, test-scene ground-truth pose, target coordinates, future frames or evaluator labels are given to the policy.
- Five primitive actions, every attempted action charged, 300-action evaluation override.
- **Training teacher demonstrations ≤30 actions; test rollouts ≤300 actions.** No 300-action trajectory-training control is reported. The progress scalar saturates after action 30.
- Clear-view criterion: evaluator instance visibility, bbox ≥10 px wide/high, relative area 0.005–0.60, visibility distance 1.5 m.
- Three trained VAOD policies (seeds 7, 42, 99); test metrics mean ± *sample* SD.

See [dataset protocol](DATASET_PROTOCOL.md) and [model sheet](MODEL_HARDWARE.md) for details.

## 4. Baseline reproducibility and original-method distinctions

The final **Table II** uses the new **three-evaluation** averages and SD for all rows. **Some source JSONs currently in `results/ithor/baselines/` still reflect earlier single evaluations and do not reconstruct the new table on their own.** This mismatch must remain visible until the three final run-level records are released. The updated `results/paper/ithor_test800_table2.csv` is a manuscript-aligned transcription, not the missing run-level evidence.

The `-inspired` and `-adapted` implementations use a **task-aligned five-action clear-view metric**; they are not the source authors' official benchmark results. PanoNav-inspired panoramas consist of four **charged** 90° turns; CoW-adapted has additional depth. See [BASELINES.md](BASELINES.md).

## 5. ProcTHOR OOD400 provenance and renderer irregularities

- Frozen ProcTHOR-10K official-test 40-house / 400-task manifest: `data/procthor_ood400/episodes.jsonl`.
- SHA-256: `aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec`.
- Eleven kitchens, ten living rooms, ten bedrooms, nine bathrooms; 16 covered target categories.
- Same manifest across seven methods; VAOD seed 42 not retrained or tuned.
- Invalid all-white RGB: up to two observation-only Pass retries and last-valid observation hold. Executed navigation actions remain budget-charged.
- VAOD OOD400 result is mixed-provenance **312 + 88** episodes (different observation recovery conditions), not a single uniform-renderer-condition run.
- Inspect `results/procthor_ood400/` and `results/procthor_ood400/audit/` before reproducing Table III.

## 6. Completed human recognizability audit

The manuscript reports a **completed blinded evaluation of 80 stratified Val760 RGB frames**: 40 criterion-positive and 40 criterion-negative, independently assessed by two raters using unannotated RGB images and target category names. The reported results are **72/80 agreement (90.0%)**, **Cohen's κ = 0.80**, and joint recognition/nonrecognition judgments of **36/40** in the criterion-positive/negative groups, respectively. The fixed simulator thresholds were not tuned to these judgments.

The sample is balanced by evaluator criterion and is not representative of natural prevalence. See [HUMAN_AUDIT.md](HUMAN_AUDIT.md) for the completed-study protocol, interpretation and scoring utility. Recomputing the published statistics requires the original, aligned individual ratings; the paper-aligned summary alone is not a replacement for those source records.

## 7. Training and simulation: incomplete public recipe

The checked-out sources preserve model-building/training/evaluation entry points and historical manifests, but the following prerequisites remain **unverified or unavailable in the public clone**:

- Final preference/feasibility checkpoint weights for each seed (SHA records alone are not runnable models).
- Full clean-install AI2-THOR/ProcTHOR assets and reliably pinned library versions.
- Verified exact final CLI command lines and paths for every training seed, ablation, baseline run, and OOD shard recovery.
- Some external-baseline model weights and source repositories (which have separate licenses).
- Full final three-run source records for all adapted Test800 baselines.

The repository should **not** display a green “fully reproducible” badge or a fictional one-click training command until an independent clean install has actually passed.

### Minimal environment checks

```bash
python --version
python sensors_revision/src/train_clear_view_preference_v40.py --help
python sensors_revision/src/train_feasibility_train80_v1.py --help
python sensors_revision/src/evaluate_live_rgb_multibudget_v2.py --help
```

**Only publish working commands after testing them on a clean checkout and documenting required external files.** The `--help` probes inspect interfaces; they do not train a policy.

## 8. Paper/code traceability

Use [PAPER_ARTIFACT_INDEX.md](PAPER_ARTIFACT_INDEX.md) to locate figures, original source summaries, new PDF-aligned aggregates, and missing reproducibility materials. Use [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) before updating the public `main` branch.
