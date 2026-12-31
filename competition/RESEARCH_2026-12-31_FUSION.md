# December 31 phase correction and loader checks

[Competition entry #60772516](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions) was accepted at 13:32 UTC. It changes only `invsqrt.kmb` from [#60726789](RESEARCH_2026-12-30_PM.md). All 17 other uncompressed member hashes match. The [private notebook](https://www.kaggle.com/code/shreyanshsingh7777/qcc-fused-sign-dec31) completed as version 1.

Kaggle marked the entry complete with **34.03328**, up **0.00016** from 34.03312. The [public leaderboard](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/leaderboard) at 14:19 UTC showed **733 of 6,162**. Rank 150 needed **34.17233**, a gap of **0.13905**. The team was 723 of 6,159 before the upload. More teams overtook that score during judging.

Using the [competition metric](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation), the cost of one task alone would have to fall by at least **1.216%** if the other two stayed fixed. For chemistry with the same qubit count and effective normalization, this means at most **3,110** paid gates per loader pass, down from **3,188**. That estimate assumes the same 6,422 fixed Toffolis and a stationary cutoff.

## Why the cost falls

[Atakan Aldemir's V4, section 3B](https://www.kaggle.com/code/atakanaldemir/qcc-measure-early-fix-the-phase-later) identifies a pair of signs that can share a product. [Syed Asad Ali](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) wrote the original circuit builder. The [adaptation](fused_sign.py) uses Aldemir's two parity pairs under [Apache 2.0](branch_cache.LICENSE). It pins our delayed-carry parent, records the early guard in a new classical bit, reconstructs the local input patterns and solves for the remaining sign corrections on those rows.

With the early guard set, b399 starts set, b340 is clear and b1501 is clear. This also clears b1500. The toggles from b1498 and the later inversion cancel, so the second window runs. The new pass checks the freshly measured b535 there. If both signs are due, one CCX and one CCZ replace one CCX and two CCZs. With just one sign due, the original computation runs. The saving is one charged gate on about 2.34% of paths. More instructions are present in the file because both alternatives must be encoded.

## Verification

The [test suite](test_fused_sign.py) compares against a scalar calculation on 219 ten-bit patterns under both measurement outcomes. Removing the measurement-dependent sign fails the check. The compiler also compares the old and new gates under all four guard combinations. A separate [prefix audit](check_fused_sign.py) used Kickmix on every legal input with one sampled measurement history per input and seed. All deferred corrections reached the later site. Both required scratch wires were clear on every joint path and every observed pattern was in the fitted set.

| Seed | Legal inputs | Early guard | Both signs due | Distinct patterns seen |
| --- | ---: | ---: | ---: | ---: |
| 60772516 | 3,133,452 | 146,551 | 73,250 | 217 |
| 60726789 | 3,133,452 | 146,739 | 73,197 | 219 |

The [official inverse verifier](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data) passed twice locally and reproduced the same costs in the hosted notebook. The verifier samples measurement histories. The measurements below do not exhaust all histories.

| Salt | Shots | Previous cost | New cost | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Default | 3,133,452 | 58,450.30487 | 58,449.81647 | 0.48839 |
| recheck | 6,266,904 | 58,450.44827 | 58,449.48852 | 0.95976 |

Both checks used 36 qubits, 33 rotations and a reaction depth of 2,177. The highest error-to-tolerance ratio was 0.998744 at input 957. The hosted run rechecked chemistry twice with 78,016 shots each. It matched the unchanged V64 decoder to its two published verification reports by SHA-256. The hosted archive inherits a [small numerical difference in the chemistry weights](RESEARCH_2026-12-30.md). The competition upload uses the exact weights from #60726789.

## Further checks

* The December 31 refresh of [Public Picks](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) matched the [previous manifest](RESEARCH_2026-12-31_PUBLIC.md) byte for byte. It contains 755 chemistry, 252 inverse and 222 decoder records. The lowest listed inverse cost was 58,450.34. Salt and shot count affect these comparisons.
* The [loader screen](loader_products.py) packs both traversal directions for 1,219 addresses and replays each loader with its actual incoming words. All 15 loaders returned the expected data and clean workspace. None of the 3,188 CCX gates had a control product that was a linear combination of the other live wires and a constant at that gate. This rules out a direct replacement by X and CX gates at those sites. A multi-gate rewrite could still help. This screen ignores phases and cannot certify an edited loader.
* [Sargis Khachatryan's cancellation notebook](https://www.kaggle.com/code/avazaku/cx-cancellation-across-12-839-gates) removes 27,131 instructions while keeping the chemistry Toffoli count at 12,798. [The field guide](https://www.kaggle.com/code/proamari/qcc-field-guide-inside-the-15-angle-loaders) reports 34.03365 for Aldemir's full portfolio. Neither figure is a score for this upload.

## Reproduce the checks

The [local builder](build_fused_sign.py) reproduced the exact uploaded ZIP using Python 3.14.6 and zlib-ng 1.3.1 on Windows. It checks the parent archive, the compiled inverse and all 18 output member hashes. Other compression libraries can encode matching files differently. For the prefix audit, use the inverse from the parent entry. For the chemistry screen, use the extracted dfthcsos directory of either submitted archive. Install the competition's Kickmix package and verifier modules first.

```powershell
$env:PYTHONPATH='competition/research/official_dqi/verifiers;competition/official/verifiers;competition/research/official_invsqrt/verifiers;competition'
python competition/build_fused_sign.py path/to/parent/submission.zip rebuilt.zip
python competition/check_fused_sign.py path/to/parent/invsqrt.kmb
python competition/check_fused_sign.py path/to/parent/invsqrt.kmb --seed 60726789
python competition/loader_products.py path/to/dfthcsos
python -m unittest discover -s competition -p "test*.py"
```

The [notebook](fused_sign_submission.ipynb) expects the competition data and the output of the [delayed-carry notebook](https://www.kaggle.com/code/shreyanshsingh7777/qcc-delayed-carry-dec30). The submitted ZIP contains 18 files and is 194,158,623 bytes.

| Artifact | SHA-256 |
| --- | --- |
| Submitted archive | `0dbdd587de87fc592a083cb25439a7807358cc74b90c6b6394b3e36aaf3cb47a` |
| Hosted archive | `ca33054bb0b02c41de6c05d3b2552918f75192479b6a8148ab5c7259d8a811d7` |
| New inverse in both archives | `a25f9d1ef2b3e118f4e674bc3964ba9e1927dbc8464b62a543a1c509d7196d44` |
