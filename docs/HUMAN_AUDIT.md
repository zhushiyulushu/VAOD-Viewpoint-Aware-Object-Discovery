# Human recognizability audit of the fixed clear-view criterion

This page describes the **completed human audit reported in Section VI (Discussion)** of *Viewpoint-Aware Object Discovery for Mapless Indoor Navigation*. It is a focused check of whether the frozen simulator-based criterion generally agrees with whether human viewers recognize a requested target in first-person RGB images.

## Study design

| Element | Protocol |
|:--|:--|
| Source | iTHOR **Val760** validation episodes |
| Sample size | **80** stratified RGB frames |
| Evaluator-defined groups | **40 criterion-positive** and **40 criterion-negative** frames |
| Human assessors | **Two independent, blinded raters** |
| Rater inputs | An **unannotated RGB image** and the **target category name** |
| Rater task | Determine whether the requested target is **recognizable** in that image |
| Criterion status | Fixed before the audit; **not modified based on human judgments** |

The task-level evaluator uses simulator instance visibility and an instance 2-D box at least **10 px wide and high**, a normalized bounding-box area in **[0.005, 0.60]**, and a simulator visibility distance of **1.5 m**. These evaluator-only labels and boxes are **not policy inputs**; they were also not displayed as labels or overlays for the blinded judgment described in the manuscript.

## Results reported in the final manuscript

| Metric | Result | Interpretation |
|:--|--:|:--|
| Inter-rater agreement | **72 / 80 = 90.0%** | Two raters made the same judgment on 72 sampled frames |
| Cohen's kappa | **κ = 0.80** | Chance-corrected agreement for the completed blinded ratings |
| Criterion-positive recognizability | **36 / 40** | Both raters judged the requested target recognizable in 36 of the 40 positive frames |
| Criterion-negative nonrecognizability | **36 / 40** | Both raters judged the target unrecognizable in 36 of the 40 negative frames |

The positive/negative counts above are **joint judgments by both raters** within each fixed evaluator group, not independent estimates of recall or precision on a naturally sampled test distribution.

## What the experiment establishes

The experiment provides **sample-level human evidence supporting the frozen clear-view proxy**: both raters agreed frequently, and most criterion-positive and criterion-negative sampled frames corresponded to the requested recognition judgment. It does **not** establish that every simulator-visible target is recognizable, prove physical-robot visibility or manipulation success, or validate all possible scenes and categories. The **purposefully balanced 40/40 sample** must not be interpreted as the natural frequency of clear-view episodes.

The audit is **distinct from policy inference**: the policy receives RGB, target category and past action feedback; simulator bounding boxes and criterion labels are used only for evaluation and retrospective analysis.

## Score calculation and traceability

For two raters, let \(P_o\) be observed label agreement and \(P_e\) the agreement expected from their empirical label marginals. The reported kappa is

\[
\kappa = rac{P_o - P_e}{1 - P_e}.
\]

The repository includes a scoring utility at [`tools/human_audit/score_blinded_val_study.py`](../tools/human_audit/score_blinded_val_study.py). It can independently calculate agreement, Cohen's kappa and the consensus counts from the **actual, aligned original ratings**. Input field conventions are shown in [`VERIFIED_MATCHES_TEMPLATE.csv`](../tools/human_audit/VERIFIED_MATCHES_TEMPLATE.csv); this template is a schema illustration, not an evaluated dataset.

```bash
python tools/human_audit/score_blinded_val_study.py /path/to/human_study_records
```

The summary numbers on this page reproduce those **reported by the final manuscript**. The supporting records should be retained with anonymized identifiers and consistent frame/episode mapping. Reporting the summary and providing the calculation utility must not be described as a fresh independent re-run of the human study.

## Reproducibility and privacy checks

The local experiment archive should retain the reviewed frame index, fixed evaluator labels, two independently completed rating forms and the scoring output, with any private reviewer identifiers omitted from shared copies. Any public redistribution of RGB images or per-rater responses requires the appropriate privacy and asset-licensing review.
