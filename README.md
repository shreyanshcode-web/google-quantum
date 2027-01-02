# Google Quantum Circuit Optimization

This repository contains notebooks and diagnostics for Kaggle's *Google Verifiable Quantum Circuit Compilation* competition.

The [January 2 comparison notebook](competition/release_comparison_submission.ipynb) scored **34.07077** on [entry #60859271](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions), up **0.00018**. At 15:17 UTC we were **591st of 6,296** and rank 150 required **34.25102**. The [comparison report](competition/RESEARCH_2027-01-02_PM.md) describes the one changed file, accuracy checks, public sources and reproducible build.

The [January 2 loader notebook](competition/loader_refit_submission.ipynb) scored **34.07059** on [entry #60848852](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions), up **0.03429**. The 04:35 UTC leaderboard placed us **401st of 6,251**. Rank 150 required **34.23144**. The [replay and verification report](competition/RESEARCH_2027-01-02.md) covers the seven updated loaders, the 45-copy refit and the exhaustive checks for measurement signs.

The [January 1 notebook](competition/accuracy_path_submission.ipynb) reached **34.03630** on [entry #60809512](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions). The [public leaderboard](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/leaderboard) at 10:20 UTC placed the team **613 of 6,211**. Rank 150 required **34.21273**. The [verification report](competition/RESEARCH_2027-01-01.md) compares three submissions with a common FeMoCo fit, both residuals at 19.996 mHa, and identifies which smaller models exceeded the error limit.

The [December 31 phase correction notebook](competition/fused_sign_submission.ipynb) improved the public score from **34.03312** to **34.03328** on [entry #60772516](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions). At 14:19 UTC the team ranked **733 of 6,162**. Rank 150 required **34.17233**. The [verification report](competition/RESEARCH_2026-12-31_FUSION.md) includes the local rebuild, two independent prefix checks and a screen of all 3,188 chemistry products.

The [December 31 public notebook and dataset review](competition/RESEARCH_2026-12-31_PUBLIC.md) compares 609 distinct FeMoCo weight files and tests two of them against the current chemistry circuits. A new local refit increases the minimum error margin from 0.179 to 100 nanohartree. Both full checks passed. Its slightly higher cost leaves the projected score at **34.03312** to five decimals. The scored entry is unchanged.

The [December 31 decoder comparison](competition/RESEARCH_2026-12-31.md) covers [four cached branches](competition/branch_cache_submission.ipynb) and [eight joint readouts](competition/eight_readouts_submission.ipynb). Kaggle scored them **33.98158** and **33.93758**. The best remains **34.03312**. At 01:01 UTC the team ranked **459 of 6,121**, with rank 150 at 34.17167. The [score calculator](competition/decoder_sensitivity.py) estimates how decoder errors affect the gate savings needed to reach a target.

The [delayed carry notebook](competition/delayed_carry_submission.ipynb) scored **34.03312** as [Kaggle submission #60726789](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions), up **0.00350**. The December 30 16:53 UTC export placed the team **387 of 6,103**. Rank 150 required 34.17078. The [report and replay instructions](competition/RESEARCH_2026-12-30_PM.md) cover the new circuit, the independent phase simplification and the remaining gap.

The [December 30 notebook](competition/single_product_submission.ipynb) scored **34.02962** as Kaggle submission #60699722, up **0.00698**. The team ranked **652 of 6,068** at 05:32 UTC. Rank 150 required 34.16391. The [verification report](competition/RESEARCH_2026-12-30.md) covers three scored entries, the C27 chemistry loaders and the remaining gap.

The [deferred carry notebook](competition/deferred_carry_submission.ipynb) scored **34.01013** as Kaggle entry #60625200, up **0.00087**. The December 28 20:40 UTC export placed the team **299 of 5,942**, with rank 150 at 34.10585. The [verification report](competition/RESEARCH_2026-12-29.md) covers the inverse change, its cost and the search for redundant gates in all 15 chemistry loaders.

The [routed carry notebook](competition/routed_carry_submission.ipynb) scored **34.00926** as Kaggle entry #60608534. The December 28 10:54 UTC export placed it at **269 of 5,903**, with rank 150 at 34.08947. The [verification report](competition/RESEARCH_2026-12-28_PM.md) covers the inverse rewrite, eight cheaper chemistry loaders, three reduced-rank fits and reproduction steps.

The [December 28 notebook](competition/direct_carry_submission.ipynb) scored **33.98343** as Kaggle entry #60573891. It reached **338 of 5,837** in the December 27 20:41 UTC export. It combines an [early decoder phase correction](competition/conditional_submission.ipynb) with a direct carry in the inverse square root. The [verification report](competition/RESEARCH_2026-12-28.md) covers both entries, the remaining gap to rank 150 and the [chemistry rank experiment](competition/chemistry_rank_screen.py).

The [December 27 notebook](competition/square_submission.ipynb) combines the one-square decoder, C10 angle loaders and a shared-product inverse with our adaptive orbital fit. The [verification report](competition/RESEARCH_2026-12-27.md) covers submission #60565423, credits and the difference between the local upload and the hosted build.

The [December 24 notebook](competition/cached_submission.ipynb) scored **33.95332** on Kaggle as submission #60411756, reaching rank 212 of 5,563 at 22:40 UTC. It builds on the [adaptive orbital refit](competition/adaptive_submission.ipynb) and shares twelve repeated decoder products using six temporary wires. The [experiment report](competition/RESEARCH_2026-12-24.md) includes both judged scores, the matched decoder comparison, credits and reproduction steps.

The [December 19 notebook](competition/cycle_submission.ipynb) combines earlier carry measurement, a two-window DQI decoder and a constrained L-BFGS refit of FeMoCo coefficients from the public circuit dataset. The [verification report](competition/RESEARCH_2026-12-19.md) records submission #60105373, the exact inputs and the checks performed on each task.

The [regional decoder notebook](competition/regional_submission.ipynb) combines the three-product inverse square root, the eleven-region DQI decoder and a projected conjugate-gradient fit for FeMoCo. It checks all 18 source hashes, verifies the inverse on every input, matches the decoder to its published verifier record and verifies chemistry twice. The [December 17 report](competition/RESEARCH_2026-12-17.md) compares this run with the [weights-only experiment](competition/spectrum_descent_submission.ipynb).

The [December 16 notebook](competition/margin_refit_submission.ipynb) refits FeMoCo weights with explicit margins on both error limits and the energy gap. See the [December 16 results](competition/RESEARCH_2026-12-16.md) for source credits, comparisons and reproduction steps.

The [previous notebook](competition/quadratic_frontier_submission.ipynb) runs all three verifiers on the quadratic-flag portfolio and checks the DQI decoder on a second salt. The [December 15 audit](competition/RESEARCH_2026-12-15.md) covers earlier research and circuit experiments.

The earlier chemistry-only notebook is experimental and cannot form a complete three-task submission. Run `competition/create_notebook.py` to regenerate `competition/google_quantum_ai_raw_model.ipynb` if investigating angle precision separately.

Generated circuit binaries, reference data, Kaggle logs, archives, credentials, and submission files are deliberately ignored. The competition requires all three artifacts (`invsqrt`, `dqi`, and `dfthcsos`) in one archive, so this Task 3 optimizer must not be submitted by itself.

## Project files

- [competition/google_quantum_ai_raw_model.ipynb](competition/google_quantum_ai_raw_model.ipynb)
- [competition/SCORING_README.md](competition/SCORING_README.md)
- [competition/chemistry_metrics.py](competition/chemistry_metrics.py) - local numerical audit using the official verifier data; this does not simulate circuits.
- [competition/kmb_width_audit.py](competition/kmb_width_audit.py) - static KMB qubit usage screen; this does not simulate circuits.
- [competition/dqi_scratch_lifetimes.py](competition/dqi_scratch_lifetimes.py) measures scratch-wire overlap between unconditional resets in a DQI circuit.
- [competition/score_eda.py](competition/score_eda.py) - numerical inverse-square-root, official-confidence DQI, and chemistry acceptance screens; it does not certify a circuit submission.
