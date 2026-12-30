# December 30 evening circuit checks

[Submission #60726789](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions) was uploaded at 15:48 UTC on December 30. It changes only `invsqrt.kmb` from [entry #60699722](RESEARCH_2026-12-30.md). The [hosted notebook](https://www.kaggle.com/code/shreyanshsingh7777/qcc-delayed-carry-dec30) completed as version 1.

Kaggle scored the upload **34.03312**, up **0.00350** from 34.02962. The [public leaderboard](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/leaderboard) placed the team at 884 of 6,102 before judging at 16:07 UTC and **387 of 6,103** at 16:53 UTC. Rank 150 required **34.17078**. The gap was **0.13766**. With other tasks fixed, one task's cost must fall by about 1.204% using `1 - (34.03312 / 34.17078)^3`. At 36 qubits this means saving roughly 19.54 inverse Toffoli equivalents per shot. Ranks and cutoffs can move.

The 17:12 UTC export placed the team **388 of 6,104**. The score and rank 150 cutoff were unchanged.

## Why this change

The [public circuit catalog](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) grew from 1,213 to 1,218 records. The latest snapshot contained 247 inverse designs, 753 chemistry entries and 218 decoders. These are references for compiling circuits. The leaderboard rewards lower verified cost across three tasks.

The [implementation](delayed_carry.py) adapts [Atakan Aldemir's early measurement rewrite](https://www.kaggle.com/code/atakanaldemir/qcc-measure-early-fix-the-phase-later) under Apache 2.0 to our [single-product build](single_product_submission.ipynb). [Syed Asad Ali](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) wrote the original circuit builder. [Gidney's work on temporary logical ANDs](https://arxiv.org/abs/1709.06648) and [MBUndo](https://arxiv.org/abs/2611.02345) give background on measurement and phase correction.

The rewrite measures a carry early, uses the freed wire for a shared product and repairs both measurement signs later. In the changed window, nine CCX gates and six measurements become eight CCX gates, five measurements and one CCZ that runs on half the shots in expectation. This saves half a charged gate per shot on average. Splitting two other packed thresholds would have added a quarter of a gate on average, so the build keeps them together.

We checked all 16,384 assignments on the other 14 active wires with q9 and q35 initially clear. The checker compares outputs and independent signs for each new measurement, even when the classical destination is reused. Deleting either the cubic sign or a required pairwise sign fails the test. A separate prefix simulation found both scratch wires clear on all 3,133,452 inputs using seed 60726789. That simulation covers one measurement history per input.

## Verification

| Inverse | Cost at one shot per input | Cost at two shots per input | Reaction depth | Operations |
| --- | ---: | ---: | ---: | ---: |
| #60699722 | 58,468.31470 | 58,468.40262 | 2,179 | 33,394 |
| #60726789 | 58,450.30487 | 58,450.44827 | 2,177 | 33,375 |
| Separate sign simplification | 58,450.23535 | Unmeasured | 1,437 | 29,745 |

The official inverse verifier covered the entire legal range. The second run used salt `recheck` and 6,266,904 shots. Both settings use fewer shots per input than the official default of 64. The worst error was 99.8744% of tolerance at input 957. All three circuits use 36 qubits and 33 fine rotations.

The [separate phase simplification](fold_signs.py), inspired by [avazaku's three CZs](https://www.kaggle.com/code/avazaku/three-czs-beat-ten-gates), expands affine parities modulo four. An independent truth table check compared 4,644 rows across 530 branches. This cut 3,630 instructions and 34% of reaction depth. Charged gates are unchanged. The small sampled cost difference is consistent with the verifier changing the seed when circuit bytes change. We saved the submission slot.

The hosted notebook repeated two 78,016-shot [Borrun C27](https://www.kaggle.com/sv/389810941) chemistry checks at cost 242,895,129.54720, with 405 qubits and 12,798 Toffolis. For the unchanged [Areeb Ali V64 decoder](https://www.kaggle.com/code/areebbb/qai-hidden-costs-of-quantum-circuits-34-02264) it matched two earlier 102,400-shot reports to the circuit hash. Those runs recorded zero value or phase errors. We did not rerun the decoder. Rare errors remain possible.

## Width experiment after judging

The [prefix experiment](narrow_prefix.py) frees q32 by measuring it and correcting the sign with a CZ on q22 and q25. At this boundary q25 marks inputs under 64 and q32 marks inputs under 16. For x below 64 the code checks q22 against q32 on all 63 legal inputs. For larger x both flags vanish because each threshold uses a chain of tests on the upper bit pairs. This gives `q32 = q22 AND q25`.

The next 4,596 instructions leave q22, q25 and q32 untouched in the original. We use the cleared q32 in place of q35 and restore the threshold with a CCX after the last reset. Kickmix measures a prefix width of 35, but later adders still require q35. The full inverse uses 36 qubits. One official shot per legal input passed at cost **58,486.26823**, higher than the submission. Four sampled histories of the original circuit each had over 300 stretches with no affine dependence among the 36 wires. This rules out a simple wire substitution at those points in the sampled histories. Other schedules could still work.

For a score above 34.17078 at fixed chemistry and decoder costs, a full 35-qubit rewrite could spend about 26 extra inverse Toffoli equivalents per shot relative to #60726789. Saving one wire only in the prefix gives no score benefit. We did not submit the experiment.

## Reproduce the checks

Run the [notebook](delayed_carry_submission.ipynb) with the [competition data](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data) and the [parent output](https://www.kaggle.com/code/shreyanshsingh7777/qcc-single-product-dec30). Access to the private parent and its pinned inputs is required. Preserve the upstream licenses and notices. See the [host's guidance on prize eligibility](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065).

For a local replay, extract the parent inverse, install Kickmix and NumPy and point Python at the competition verifiers. The replay verifies the parent hash, checks the prefix and both rewrites, and runs all three inverse simulations with `--verify`. The wider test suite uses the [previous fixtures](RESEARCH_2026-12-30.md).

```powershell
$env:PYTHONPATH='competition/official/verifiers;competition/research/official_invsqrt/verifiers;competition'
python competition/check_delayed_carry.py path/to/parent/invsqrt.kmb --verify
python competition/narrow_prefix.py path/to/submitted/invsqrt.kmb
python -m unittest discover -s competition -p "test*.py"
```

The upload is 194,158,145 bytes with 18 members. All 17 circuit hashes match the hosted output. The only differing member is `dfthcsos/submission.npz`, which inherited the earlier [floating-point refit difference](RESEARCH_2026-12-30.md). The displayed chemistry costs agree.

| Artifact | SHA-256 |
| --- | --- |
| Submitted archive | `9cf00f666fbd79ad93b1213c57c424b48b3621bbeedefe7da16e2f2b7b22a61e` |
| Hosted archive | `df31c3501884845b254ce98bd6e94479cf5b39b0d2e8a010b37cae2cf605ba1c` |
| Submitted inverse | `a404c8fda3204ed50437032c7379cbf1e7aadeaaf0d3eeba7e7435d85479e024` |
