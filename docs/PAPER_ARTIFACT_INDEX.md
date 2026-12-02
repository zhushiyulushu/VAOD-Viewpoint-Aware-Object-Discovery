# Paper-to-public-repository artifact map

This page maps the **2026-12-01 nine-page draft** to actually public artifacts. **File presence does not imply the file is the exact final raw source of every number.** Publication-oriented aggregates in `results/paper/` are marked as transcription.

| Manuscript section/claim | Released paper-aligned aggregate | Existing raw/associated evidence | Qualification |
|:--|:--|:--|:--|
| Main Test800 three-seed VAOD, 79.17 ± 2.07 S@300 | `results/paper/ithor_test800_table2.csv` | `results/ithor/main/seed_7/`, `seed_42/`, `seed_99/` | Independent-training provenance should be checked with model manifests and raw checkpoints |
| Six comparison methods and three-run table | same Table II CSV | `results/ithor/baselines/`, selected source modules in `sensors_revision/src/` | **Current public baseline JSONs include earlier single runs; they do not reconstruct all final mean ± SD values** |
| Scene-level bootstrapped CIs | narrative in `docs/RESULTS.md` | Not all scene-paired source arrays and every baseline CI are currently released | CI numbers reported by manuscript; raw bootstrap inputs/seed should be published for a full audit |
| Val760 6-row ablation Table IV | `results/paper/val760_ablation_table4.csv` | `results/ithor/ablations/*.json` | Full/A1 S@100 difference must not be presented as causal coverage proof; A4 is retrained |
| ProcTHOR frozen OOD400 Table III | `results/paper/procthor_ood400_table3.csv` | `results/procthor_ood400/*.json`, `audit/*` | Single seed; renderer 312+88 mixture; 16 categories |
| OOD400 exact task identities | — | `data/procthor_ood400/episodes.jsonl`, `docs/OOD4_VERIFIED_PROVENANCE.json` | Master task SHA-256 `aba062...faaa2ec` |
| iTHOR scene splits and tasks | — | `data/splits/scene_split.json`, `data/episodes/*.jsonl` | Val760 evaluated subset must be matched to run-level source |
| Training behavior/Fig. 3 | — | `results/training/seed_*/loss_curve.csv`, `figures/plot_fig3_final_linebar.py`, `figures/outputs/*` | CPU-only regeneration checks available |
| Room-wise Fig. 4 | — | `figures/inputs/fig4_metrics.json`, `figures/outputs/fig4_original.pdf` | Original script may need environment-specific dependencies |
| Conceptual Fig. 1 and method Fig. 2 | `assets/vaod_motivation.png`, `assets/vaod_framework.png` | Manuscript-cropped PNG previews | **Previews**, not editable original figure source assets |
| Qualitative Fig. 5 | — | Manuscript only in current package | Editable figure source and underlying original RGB frames not public |
| Parameter counts | `docs/MODEL_HARDWARE.md` | `sensors_revision/src/train_clear_view_preference_v40.py`, `train_feasibility_train80_v1.py` | 94,087 preference + 75,269 risk; frozen ResNet-18 omitted |
| Hardware and runtime | `docs/MODEL_HARDWARE.md` | Manuscript RTX 4090 D timing | **Offline cached-RGB 7.52/9.98 ms**, no Unity; exact training hardware not verified |
| Human clear-view audit | [`docs/HUMAN_AUDIT.md`](HUMAN_AUDIT.md): completed Val760 human recognizability audit, protocol and reported agreement statistics | [`tools/human_audit/score_blinded_val_study.py`](../tools/human_audit/score_blinded_val_study.py): independent scoring utility | The manuscript reports 80-frame blinded assessment; source raters' individual ratings are required for independent recalculation |
| Full training and deployment | `docs/REPRODUCIBILITY.md` | Historical source modules, partial per-seed records | Missing final checkpoint weights, clean tested environment and fully verified commands |

## Raw results versus manuscript-aligned tables

- Files under `results/paper/` are **text-table transcriptions of the manuscript**. They are **not** automatically original seeds or newly executed rollouts.
- Existing source JSON files must not be silently overwritten when their reported single-run numbers differ from the paper's later three-run mean.
- Publish per-run manifests, checksum-indexed model artifacts, evaluator version IDs, and exact commands to resolve provenance gaps.

## Commands that are currently presented as release-level checks

```bash
python tools/verify_publication_artifacts.py --repo . --check-figure
python tools/validate_paper_tables.py
python figures/plot_fig3_final_linebar.py --repo .
```

The first script is from the existing repository; the second is introduced by this documentation update; the third requires matplotlib. None of them starts a new Unity run.
