# Google Quantum Circuit Optimization

This repository contains notebooks and diagnostics for Kaggle's *Google Verifiable Quantum Circuit Compilation* competition.

The latest three-task notebook reproduces the public archive with a quadratic exponent filter for the seven-control inverse and the eight-parity DQI decoder. It checks the archive and all 18 file hashes, runs the official verifiers, and records DQI results on two salts. The accompanying audit links primary research, public circuit sources, and the latest judged scores and rank targets. [Submission notebook](competition/quadratic_frontier_submission.ipynb), [December 15 research and leaderboard audit](competition/RESEARCH_2026-12-15.md)

The earlier chemistry-only notebook is experimental and cannot form a complete three-task submission. Run `competition/create_notebook.py` to regenerate `competition/google_quantum_ai_raw_model.ipynb` if investigating angle precision separately.

Generated circuit binaries, reference data, Kaggle logs, archives, credentials, and submission files are deliberately ignored. The competition requires all three artifacts (`invsqrt`, `dqi`, and `dfthcsos`) in one archive, so this Task 3 optimizer must not be submitted by itself.

## Project files

- [competition/google_quantum_ai_raw_model.ipynb](competition/google_quantum_ai_raw_model.ipynb)
- [competition/SCORING_README.md](competition/SCORING_README.md)
- [competition/chemistry_metrics.py](competition/chemistry_metrics.py) - local numerical audit using the official verifier data; this does not simulate circuits.
- [competition/kmb_width_audit.py](competition/kmb_width_audit.py) - static KMB qubit usage screen; this does not simulate circuits.
- [competition/dqi_scratch_lifetimes.py](competition/dqi_scratch_lifetimes.py) measures scratch-wire overlap between unconditional resets in a DQI circuit.
- [competition/score_eda.py](competition/score_eda.py) - numerical inverse-square-root, official-confidence DQI, and chemistry acceptance screens; it does not certify a circuit submission.
