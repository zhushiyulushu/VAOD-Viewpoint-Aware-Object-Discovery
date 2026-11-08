# VAOD Reproducibility Notes

## Source of truth

Final policy: LongMem-v4 with independently trained preference/feasibility MLPs for seeds 7, 42 and 99. Frozen ResNet18 features, RGB long-term memory and deterministic action-feedback relative coverage. **Not the legacy LightGBM approach**.

### Main protocol

- iTHOR: 80 training scenes, 19 evaluated validation scenes / 760 episodes, 20 test scenes / 800 episodes. See original split manifest for the exact scene identifiers and hashes.
- 300 x 300 first-person RGB; 20 target categories; 300 charged primitive actions.
- MoveAhead 0.25 m; body rotations 90 degrees; camera pitch 30 degrees; no free camera scan or uncharged stop.
- Qualifying target: evaluator-only instance visibility and 2-D bounding-box thresholds; check the frozen config to reconstruct exact values.
- Results are reported as Success@K and PMean@300.
- Original v4 protocol verification script: `sensors_revision/scripts/vaod_freeze_v4_final.py --verify` (requires matching project checkout and data).

### ProcTHOR transfer

- ProcTHOR-10K official test split; 40 selected single-room houses; 10 episodes per house.
- The exact frozen task identity must be verified against stored OOD400 manifest and matching summary hashes.
- Additional cases with invalid all-white RGB use observation-hold recovery; VAOD's 312/88 split of rollout evaluator origins must be disclosed rather than concealed.

## Command sheet (not yet verified against the user's AutoDL instance)

| Task | Entry point found in historical records | Confirmed run command |
|---|---|---|
| Freeze verifier | `sensors_revision/scripts/vaod_freeze_v4_final.py` | `python ... --verify` (read-only verifier) |
| Training | `sensors_revision/src/train_clear_view_preference_v40.py` | **TODO: inspect actual training CLI** |
| iTHOR eval | `sensors_revision/src/evaluate_live_rgb_multibudget_v2.py` | **TODO: locate final three-seed command** |
| Val760 ablations | `sensors_revision/scripts/vaod_A4A5_autochain_20261019.sh` + ablation sources | **TODO: verify non-redundant final commands** |
| iTHOR EmbCLIP | `VAOD_Core_Staged_20261026/` | **TODO** |
| iTHOR CoW | `cow_official_core_bridge_20261025/` | **TODO** |
| ProcTHOR three cores | `VAOD_OOD400_CorePort_20261026/run_core_ood400.sh` | `... audit all` (audits existing outputs) |
| CoW shard recovery | `VAOD_CoW_OOD400_Parallel4_Recovery_20261026/` | **TODO: document successful four-shard command** |
| Figures 3/4 | Search `fig3`, `fig4`, plot scripts | **TODO: check exact scripts and raw sources** |

Do not publish claims of single-command full reproduction until TODO items are resolved and rechecked.
