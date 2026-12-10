# Google Quantum Circuit Optimization

This repository contains notebooks and diagnostics for Kaggle's *Google Verifiable Quantum Circuit Compilation* competition.

The active three-task entry is [competition/three_task_submission.ipynb](competition/three_task_submission.ipynb). It takes a pinned, attributed public portfolio archive as input, checks all three task files with the official verifiers, searches a restricted chemistry weight transformation, and writes `submission.zip` plus `submission_report.json` on Kaggle. The best confirmed public score as of December 10 is **33.62524** (submission `59603943`). See [the December 9 audit](competition/AUDIT_2026-12-09.md) for measured limits and [the December 10 research audit](competition/RESEARCH_2026-12-10.md) for recent work and the verifier-aligned analysis pipeline.

The earlier chemistry-only notebook is experimental and cannot form a complete three-task submission. Run `competition/create_notebook.py` to regenerate `competition/google_quantum_ai_raw_model.ipynb` if investigating angle precision separately.

Generated circuit binaries, reference data, Kaggle logs, archives, credentials, and submission files are deliberately ignored. The competition requires all three artifacts (`invsqrt`, `dqi`, and `dfthcsos`) in one archive, so this Task 3 optimizer must not be submitted by itself.

## Project files

- [competition/google_quantum_ai_raw_model.ipynb](competition/google_quantum_ai_raw_model.ipynb)
- [competition/SCORING_README.md](competition/SCORING_README.md)
- [competition/chemistry_metrics.py](competition/chemistry_metrics.py) - local numerical audit using the official verifier data; this does not simulate circuits.
- [competition/kmb_width_audit.py](competition/kmb_width_audit.py) - static KMB qubit usage screen; this does not simulate circuits.
- [competition/score_eda.py](competition/score_eda.py) - numerical inverse-square-root, official-confidence DQI, and chemistry acceptance screens; it does not certify a circuit submission.
