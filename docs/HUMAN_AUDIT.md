# Clear-view human-recognizability audit: protocol and evidence status

## Published-manuscript statement versus files currently released

The accompanying manuscript **reports** a blinded audit of **80 stratified Val760 RGB frames**, assessed independently by **two raters** using only unannotated images and target category names. It reports **72/80 inter-rater agreement (90.0%)**, **Cohen's κ = 0.80**, and that **both raters** found 36/40 frozen criterion-positive frames recognizable and 36/40 criterion-negative frames unrecognizable.

**Release status:** The public repository examined for this update did **not** contain the 80 verified image-to-evaluator-label matches, the original two *completed* reviewer forms, or a derived scores JSON that independently proves these values. The presence of a manuscript paragraph or a scoring *template* is **not evidence the study was completed**. This file makes the missing provenance explicit; it must not be misread as evidence from a new human study.

## Minimum provenance required for publication

1. **Verified 80-frame index:** unique anonymized frame ID, exact Val760 episode ID, step, target category, room type, evaluator label, RGB file SHA-256 and provenance of exact simulated camera pose. Retain a private mapping from displayed anonymized ID to evaluator label.
2. **Two original independent sheets:** identical blinded IDs and target category names; ratings `yes` / `no` / `unsure`; no evaluator bounding boxes, target highlights, positive/negative labels or target coordinates in the reviewer's interface.
3. **Sampling manifest:** document the *predefined* stratification. A balanced 40 positive / 40 negative sample does not estimate natural-prevalence accuracy without adjustment.
4. **Blind analysis:** show per-rater three-class counts, agreement count, nominal Cohen's κ computed with the exact class handling, criterion-positive and criterion-negative judgment counts, and all excluded uncertain/disagreement frames. Include the analysis code and a hash of the input CSVs.
5. **Privacy and rights:** remove rater names/contact details, hidden paths, credentials and internal emails; obtain permission for any publicly redistributed RGB or annotation files as required.

## Scoring utility included with this update

A **template-only** helper is provided at:

- [`../tools/human_audit/score_blinded_val_study.py`](../tools/human_audit/score_blinded_val_study.py)
- [`../tools/human_audit/VERIFIED_MATCHES_TEMPLATE.csv`](../tools/human_audit/VERIFIED_MATCHES_TEMPLATE.csv)

It requires **genuine original data**: `RATER_1.csv`, `RATER_2.csv`, and `PRIVATE_LABEL_KEY_DO_NOT_SHARE.csv`, 80 rows each with aligned IDs. It prints actual, not predetermined, kappa/agreement values when completed.

Example (run only after verifying the data and implementing the required data-handling safeguards):

```bash
python tools/human_audit/score_blinded_val_study.py /path/to/complete_study_directory
```

The helper is *not* a source of the 90%/κ=0.80 figures until exact original files are supplied. **Do not create synthetic labels to match the paper.** If the underlying audit cannot be recovered or independently confirmed, revise the manuscript statement rather than fabricating a release artifact.

## Scientific interpretation

This audit tests agreement between a **fixed simulator visibility/bbox proxy** and perceived target recognizability on a **small, balanced and purposefully selected validation sample**. It does not validate the success proxy on every object, establish robot-manipulation capability, or prove real-world object visibility. The clear-view thresholds were not tuned against these human ratings.
