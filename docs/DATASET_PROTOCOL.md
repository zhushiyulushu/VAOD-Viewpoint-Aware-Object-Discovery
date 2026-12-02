# Frozen task definitions, data splits, and evaluation rules

## iTHOR scenes and episodes

| Role | Scenes | Task entries or evaluated episodes | Remarks |
|:--|--:|--:|:--|
| Train | 80 | 6,400 task-manifest entries | Offline graph supervision exclusively from train scenes |
| Validation partition | 20 | — | Paper ablations use a frozen 19-scene subset |
| **Val760** | **19** | **760** | 40 episodes per scene; `FloorPlan21` excluded due to corrupted validation data |
| **Test800** | **20** | **800** | 40 episodes per held-out scene, 200 per room type |

The stored task manifest may specify `max_steps=30` from the earlier short-horizon data-generation phase. **Evaluation explicitly overrides the episode budget to 300 charged actions.** All paper S@50, S@100, S@200, S@300 and PMean@300 measurements come from the longer evaluation rollouts. The preference network's progress input is `min(t/30, 1)`, saturating after step 30; the online policy continues RGB-conditioned action selection afterward. The **3,640 retained supervision trajectories**, each no longer than 30 actions, produce **35,610 supervised action steps**. **300-action trajectory training was not conducted.**

**Files:** `data/splits/scene_split.json`, `data/episodes/train_episodes.jsonl`, `data/episodes/val_episodes.jsonl`, `data/episodes/test_episodes.jsonl`, run-specific manifests within `results/ithor/main/` and `results/ithor/ablations/`. Staged `val_episodes.jsonl` must not be assumed identical to the frozen evaluated Val760 list without count/provenance checks.

## Camera, actions, and success oracle

- `300 × 300` RGB; target category; own previous actions with binary execution success feedback.
- `MoveAhead` = 0.25 m; `RotateLeft` and `RotateRight` = 90°; `LookUp` and `LookDown` = 30° pitch change.
- **Every attempted action costs one budget step** even when blocked or unsuccessful. No uncharged panoramic scan or oracle camera actions.
- Evaluator-only success requires a visible target instance with bbox width and height **≥10 pixels**, normalized bbox area between **0.005 and 0.60**, and simulator visibility distance **1.5 m**. Start views already satisfying the criterion are excluded.
- Instance IDs, bounding boxes, explicit poses, target positions, test-scene graph, and future frames do **not** enter the policy observation. The evaluator detects `tau` after executed actions and stops the episode for scoring.
- PMean@300 assigns `301` to failures, so it should not be used as a successful-only path length.

## ProcTHOR-10K test houses

The paper distinguishes **1,000 official test houses**, **213 structurally screened single-room houses**, **206 candidate houses** containing at least one requested target category, and the **frozen evaluated subset of 40 houses**. The 206/213 counts are *not* a demonstration that every object is reachable and clear-view eligible.

The frozen task list contains **400 episodes (10 per house)**, with:

| Room type | Houses | Episodes |
|:--|--:|--:|
| Kitchen | 11 | 110 |
| LivingRoom | 10 | 100 |
| Bedroom | 10 | 100 |
| Bathroom | 9 | 90 |
| **Total** | **40** | **400** |

The slight room-count imbalance describes the evaluated subset; all **seven** methods share exactly the same fixed starts and targets.

### Target-category coverage in the released OOD400 episode manifest

The manifest covers **16** categories rather than all 20. These are **episode counts**, not independently measured category success rates:

| Category | Episodes | Category | Episodes |
|:--|--:|:--|--:|
| SoapBottle | 60 | ToiletPaper | 60 |
| Pillow | 40 | Laptop | 30 |
| CellPhone | 30 | Bowl | 30 |
| Plate | 30 | AlarmClock | 20 |
| Book | 20 | Mug | 20 |
| Knife | 10 | Pot | 10 |
| Spoon | 10 | Apple | 10 |
| Bread | 10 | Fork | 10 |

Other vocabulary categories have **zero** OOD400 episodes and should not be described as evaluated in this transfer set. The full 20-category iTHOR vocabulary is recorded in the training manifests.

**Frozen manifest:** [`../data/procthor_ood400/episodes.jsonl`](../data/procthor_ood400/episodes.jsonl)  
**SHA-256:** `aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec`

## Invalid-RGB handling and limitations

The original ProcTHOR runs sometimes produced invalid all-white RGB frames. The evaluator used up to two observation-only `Pass` retries and could reuse the latest valid observation if necessary. Invalid frames could not establish clear-view success, and executed navigation attempts continued to incur their action-budget costs.

The **VAOD** OOD400 result is an auditable combination of **312 prior quality-checked episodes and 88 additional episodes with observation-hold recovery**; it is not one uninterrupted, identical-renderer-condition rollout. Other methods were evaluated on the same fixed tasks; renderer irregularities and the one seed limit generalization claims.

Use the current [`../results/procthor_ood400/audit/`](../results/procthor_ood400/audit/) records and manuscript details when reproducing or auditing this mixture. Do not retroactively describe the source pool as a new randomly sampled 40-house benchmark.
