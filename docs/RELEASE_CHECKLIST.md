# Final public-release checklist

This is the **honest status list** for the research-code companion to the manuscript as of the documentation audit on 2026-12-01. A checkmark means the supporting files were seen or a property was verified; it does **not** mean full end-to-end reproducibility.

## Verified / present

- [x] Public repository exists and has model/source files, frozen task manifests, result summaries and plotting code.
- [x] Final manuscript PDF checked: nine pages; body on pages 1–8, bibliography on page 9.
- [x] PDF Table II/III/IV numbers transcribed in `results/paper/` and corresponding Markdown.
- [x] Repository README intentionally omits the displayed author-name line; `CITATION.cff` retains accurate bibliographic attribution.
- [x] ProcTHOR OOD400 manifest inspected: **400 episodes, 40 houses**, **11/10/10/9** room composition, **16** target categories.
- [x] OOD400 manifest digest recorded: `aba0627759611e4d260883beecc458af5e1a3eb773a6827babd46a338faaa2ec`.
- [x] Train80 preference architecture and risk architecture inspected; trainable sizes **94,087** and **75,269**, excluding ResNet-18.
- [x] PanoNav-inspired code charges actual panorama rotations and task-aligned baselines are clearly labeled as adaptations.
- [x] Research limitations retained: 30-action training demonstrations vs 300-action evaluation; A1 non-isolated contrast; OOD single seed and mixed RGB handler.
- [x] Original public verifier and available CPU Figure 3 plotting commands documented.

## Not verified, outstanding, or publication decision required

- [ ] **Upload original per-run final results for all adapted Test800 baselines** with seeds/run IDs and source hashes; current original baseline JSONs include earlier single-run values.
- [ ] **Check the completed 80-frame human audit archive against its final summary** (original two blinded rating forms, frame index and scoring output); retain and back up the source records before releasing AutoDL instances.
- [ ] Document and release **all three training-seed model weight checkpoints**, after verifying redistribution rights and ensuring no secrets, if the authors choose to publish them.
- [ ] Validate exact **final training/evaluation/ablation CLI commands** on a clean checkout with the final weights and simulator assets; publish only verified commands.
- [ ] Record actual **training hardware** per experiment, CPU/RAM, CUDA/driver/torch/torchvision/AI2-THOR versions, checkpoint byte sizes; no guessed specifications.
- [ ] Review third-party source/weight licenses. Choose and authorize a repository **LICENSE** only with the authors' agreement.
- [ ] Decide whether the **manuscript draft PDF** may be distributed publicly; verify all coauthor and venue/copyright constraints. If approved, upload to `paper/` and add a paper link in README.
- [ ] Add the exact runnable source used for the **final Table II baseline repeat series** if its license permits.
- [ ] Optionally publish verified original Figure 1, 2 and 5 assets rather than only PDF-derived preview crops.
- [ ] Resolve old stale files/README docs only after confirming no link or import dependency relies on historical paths; prefer marking historical records rather than deleting them.
- [ ] Ask a collaborator to test cloning the repo, running the read-only verifier and opening **every** README link.
- [ ] Reconfirm all exact manuscript numbers and authored metadata against the next/official final manuscript PDF before release.

## Commands to run after copying the package

```bash
python tools/validate_paper_tables.py
python tools/verify_publication_artifacts.py --repo . --check-figure
```

Keep the output logs as a release audit and review `git diff` before pushing. Use a review branch or PR rather than overwriting public `main` without inspection.
