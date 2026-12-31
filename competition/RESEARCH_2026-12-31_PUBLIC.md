# Public circuit search and FeMoCo error margins

On December 31 at 07:14 UTC, the [Kaggle leaderboard](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/leaderboard) put SH^2 at **597 of 6,140**. [Entry #60726789](RESEARCH_2026-12-30_PM.md) scored **34.03312**. Rank 150 scored **34.17196**. The 160 entries at 34.03343 occupied positions 427 through 586. No new entry was submitted for this comparison.

## Where a score gain could come from

The [competition metric](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation) rewards lower verified circuit costs. Holding two tasks fixed, the third needs a **1.214%** cost reduction at this cutoff, computed as `1 - (34.03312 / 34.17196)^3`. Keep the current scoring archive. Save the new fit as a fallback for testing chemistry rewrites.

* **Chemistry.** With the same 405 qubits, effective normalization and 6,422 fixed Toffolis, reduce the 15 loaders from 3,188 to **3,110 Toffolis per pass**. Two passes would reduce the total from 12,798 to 12,642. This projects **34.17254** with everything else held fixed. The cheapest catalog total was 12,798. [Borrun C27](https://www.kaggle.com/code/borrun/c27-34-01899-14-fewer-toffolis-in-chemistry) is the relevant starting point. [Changing Basis](https://www.kaggle.com/code/avazaku/170-207-fewer-gates-by-changing-basis) reports 23.5% fewer instructions with unchanged chemistry cost.
* **Inverse square root.** The alternative single-task target is about **57,741**. The lowest published catalog cost was **58,450.34** from [Veritas](https://www.kaggle.com/code/ibrahimbamieh/vqcc-veritas-multi-salt-verified-circuit-compiler). Our [reduced-shot measurements](RESEARCH_2026-12-30_PM.md) span 58,450.30 to 58,450.45. That difference is too small to establish a winner. The [December preprint](https://arxiv.org/abs/2612.20052) describes a useful way to screen proposals with a fixed-point model before verification. Its reported full-size cost of 1,939,830 is far above the current entry.
* **Models.** [ML Surrogate Search](https://www.kaggle.com/code/ghazarosbarseghyan91/vqcc-ml-surrogate-search) uses ridge regression, gradient boosting and random forests to prioritize existing circuits. Its December 30 version computes every chemistry candidate's cost directly before running full verification on the winner. The [Learn Store](https://www.kaggle.com/datasets/ghazarosbarseghyan91/vqcc-learn-store) snapshot contained 32 passing verifier records. [Kaggle's negative-result factorizations](https://www.kaggle.com/models/manwithacat/vqcc-dfthc-negative-result-factorizations) document failed approaches. I found no ready-to-run model demonstrating the required gain.
* **Public score evidence.** [Carry on Reuse](https://www.kaggle.com/code/moranzavdi/vqcc-carry-on-reuse) reports 34.03343 on an existing public archive. That would add just 0.00031 if reproduced. [Our last two entries](RESEARCH_2026-12-31.md) illustrate the uncertainty in extrapolating a small local cost change to Kaggle.

## What the data provided

The [Public Picks manifest](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) contained 755 chemistry records, 252 inverse records and 222 decoder records. Its SHA-256 was `043687a9b236cfe4ffb28ed26573c278330351b138447ea918087d14303072ae`. I used the published verifier measurements to screen entries and retrieved only the two shortlisted weight files from the [full circuit collection](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits). Their SHA-256 hashes matched the manifest. The 755 chemistry records contained 609 distinct factorization file hashes.

The [original Li et al. FeMoCo data](https://github.com/zhendongli2008/Active-space-model-for-FeMoco/tree/f7bc6a2ceaa3763f2e842148cce3bd32afb2a468) cover 113 electrons in 76 spatial orbitals. I compared the uncompressed FCIDUMP with Kaggle's packaged input. Both are 128,128,348 bytes and have SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The external copy confirms provenance. It adds no independent observations. Keep the official integrals and fixed symmetry shifts for scoring.

## Verification with the submitted loaders

All four fits passed the official chemistry verifier twice, using the default salt and `recheck`, 78,016 shots per run. Each used the same 15 loaders, 405 qubits, 12,798 Toffolis, tree, and 91,425 angle words. The two public files and the new local fit change only W and H2_I relative to the submitted arrays.

| Weights | Larger error (mHa) | Distance below 20 mHa (nHa) | Gap above floor (nHa) | Chemistry cost |
| --- | ---: | ---: | ---: | ---: |
| Submitted | 19.999999821 | 0.179 | 0.399 | 242,895,129.5472 |
| [Black Cat v36](https://www.kaggle.com/code/lucifer19/black-cat-quantum-heist-three-locks) | 19.999999000 | 1.000 | 1.000 | 242,895,129.7409 |
| [123 Phase Terms v15](https://www.kaggle.com/code/avazaku/123-phase-terms-that-disappear-on-valid-inputs) | 19.999998555 | 1.445 | 1.502 | 242,895,129.9699 |
| Local constrained refit | 19.999900000 | 100.000 | 100.000 | 242,895,153.7565 |

The refit adds about 99.8 nanohartree of room below the worst error limit. This is a small numerical buffer. It does not establish better accuracy on other molecules or guarantee any ranking. With a common minimum margin of 99 nHa on the two errors and energy gap, 162 catalog weight files survived. The cheapest [published candidate in that subset](https://www.kaggle.com/code/banany338/vqcc-33-643-explained-circuits-costs-lineage) cost 244,110,116.72. The local refit costs 0.498% less than that candidate and 0.000010% more than the submitted chemistry. Its projected overall score is 34.03311887.

## Reproduction

Use the [competition verifier files](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data) under `competition/official/verifiers`. Extract the `dfthcsos` folder of the [submitted archive](RESEARCH_2026-12-30_PM.md) to `competition/research/check/dfthcsos`. The submitted NPZ has SHA-256 `4b655a1784261d355157ace57173ad11988e5987eb9a8fd8edbdc9c7bcaa4816`. A second run reproduced the refit exactly, with SHA-256 `53bd530a2da33d51ed082a4015f9eb39b8c2d104163b3ef1bb20a2b15346ac93`. The manifest is updated by its publisher, so later runs can produce different picks.

```powershell
$env:PYTHONPATH='competition/official/verifiers;competition'
$work='competition/research/check'
kaggle datasets download -d manwithacat/vqcc-apache-public-picks -f manifest.csv -p $work --unzip
python competition/chemistry_shortlist.py "$work/manifest.csv"
python -c "from adaptive_refit import adaptive_refit; adaptive_refit('$work/dfthcsos/submission.npz', '$work/fit31.npz', steps=70, error_margin=1e-7, energy_margin=1e-7)"
python competition/official/verifiers/dfthcsos/verify.py "$work/fit31.npz" "$work/dfthcsos"
python competition/official/verifiers/dfthcsos/verify.py "$work/fit31.npz" "$work/dfthcsos" --salt recheck
```

For the public checks, download `factorizations/6fb98c67cdd9.npz` and `factorizations/7c34cb958b43.npz` from the full circuit collection. Check the hashes against the shortlist, confirm identical tree edges and angle words, and substitute each path for `fit31.npz` in the verifier commands. The public files are Apache-2.0 per the manifest. Preserve original notices if redistributing. The repository contains the experiment code and report only.
