# Google Quantum Circuit Optimization

This repository contains the reproducible notebook generator for a **non-reference** DFTHC-SOS candidate search for Kaggle's *Google Verifiable Quantum Circuit Compilation* competition.

Run `competition/create_notebook.py` to regenerate `competition/google_quantum_ai_raw_model.ipynb`, then run the notebook on Kaggle with the official competition package attached. The notebook starts from the supplied reference factorization, explores only changed angle encodings, runs the official verifier, and refuses to create a submission archive unless a changed candidate passes verification.

Generated circuit binaries, reference data, Kaggle logs, archives, credentials, and submission files are deliberately ignored. The competition requires all three artifacts (`invsqrt`, `dqi`, and `dfthcsos`) in one archive, so this Task 3 optimizer must not be submitted by itself.

## Project files

- [competition/google_quantum_ai_raw_model.ipynb](competition/google_quantum_ai_raw_model.ipynb)
- [competition/SCORING_README.md](competition/SCORING_README.md)
