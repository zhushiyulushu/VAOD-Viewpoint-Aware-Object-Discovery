# Paper artifact inventory

This repository preserves original source paths to avoid breaking Python imports.

- `src/vaod/`, `sensors_revision/src/`: VAOD simulator helpers and model/evaluation code.
- `sensors_revision/scripts/`, `sensors_revision/configs/`: training and evaluation entry points/configurations.
- Dated `VAOD_*` directories: exact comparison-method/OOD400 orchestration files; rename only after import testing.
- `results/ithor/main/`: the final 800-episode test summaries for seeds 42, 7, and 99.
- `results/ithor/ablations/`: selected 760-episode validation summaries (manuscript A5 rule-only is internally labeled A6).
- `results/procthor_ood400/`: frozen task summaries and independent final audits.
- `figures/`: original plotting code, original figure assets and data inputs; the new line/bar figure script can be added after its final run.

**Limitations:** Final model checkpoints, third-party packages and simulator assets are not silently redistributed. Validate CLI commands, dependencies, attribution, and baseline implementation scope before describing this repo as fully reproducible.

The original publication data were generated across different AutoDL sessions; this package is a reviewed copy, not a rerun.
