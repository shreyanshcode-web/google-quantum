# December 28 routed carry and chemistry loaders

[Kaggle submission #60608534](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions) scored **34.00926**, an improvement of **0.02583** over #60573891. The [leaderboard](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/leaderboard) moved from rank 766 of 5,899 at the initial check to **269 of 5,903** at 10:54 UTC. Rank 150 required 34.08947, leaving a gap of 0.08021.

With all other costs fixed, closing this gap would require reducing one task's cost by about 0.704%, calculated as one minus the cube of the score ratio. That is about 11.45 inverse Toffoli equivalents per shot, 46 fewer Toffolis per chemistry loader pass, or four fewer decoder qubits at the same gate count and error rate. These estimates depend on the leaderboard snapshot.

Original circuit builder [Syed Asad Ali](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio). This [notebook](routed_carry_submission.ipynb) builds on [our earlier entry](RESEARCH_2026-12-28.md) and [Atakan Aldemir V4](https://www.kaggle.com/code/atakanaldemir/qcc-one-square-two-xor-networks). The [public circuit catalog](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) contained 733 chemistry, 232 inverse and 218 decoder records at the time of the search.

## Inverse square root

Aldemir V4 reroutes an additional 5/16 of the measurement histories to the adder that can use our [direct carry](direct_carry.py). Together with the original 1/2 this puts 13/16 of histories on this path. We check the full listing before applying the rewrite. The V4 adder has two extra CNOTs at its entrance. We retain the original prefix and use the common suffix to identify the carry and cleanup operations.

When b116 equals b610, the two final carry signs cancel. We apply the b115 phase on the controls, write the carry directly into q28 and retain q25 to reverse the earlier carries. The 13-wire truth table matched the original for each of 1,024 classical histories, giving 8,388,608 cases. Of the 1,024 histories, 256 save one cubic gate and the rest tie. That gives an expected saving of 13/64 of a Toffoli per shot compared with V4. The rewrite increases reaction depth from 2,178 to 2,184. It keeps the width at 36 and retains all 33 fine rotations.

| Check | Shots | Inverse cost | Worst fraction of tolerance used |
| --- | ---: | ---: | ---: |
| Previous submission, one shot per input | 3,133,452 | 58,533.7142 | 0.998744 |
| Routed carry, one shot per input | 3,133,452 | 58,527.8252 | 0.998744 |
| Routed carry, two shots per input and alternate salt | 6,266,904 | 58,527.7067 | 0.998744 |

All checks passed. Each included every legal input. The competition default uses 64 shots per input. A separate experiment tried changing the smallest rotation control by XOR with q22. The estimated minimum margin in units of 2⁻⁶⁴ turns rose from 44.65 million to 44.84 million on 340 tight inputs, then fell to 32.26 million on 18,000 inputs. We discarded that variant.

## Chemistry

We compared the orbital matrix, tree and all 91,425 angle words before using the loaders from V4 with the local adaptive fit. Eight of the 15 circuit hashes changed from the previous entry.

| Loader slots | Source via V4 | Toffolis saved per pass |
| --- | --- | ---: |
| 2, 3, 4, 6, 8, 12 | [Borrun C22 V2](https://www.kaggle.com/code/borrun/c22-33-9915-how-eight-rows-saved-a-toffoli-gate?scriptVersionId=389328949) | 12 |
| 9, 13 | [youichwada](https://www.kaggle.com/code/youichwada/vqcc-33-98608-v33-dual-3-group-dfthc) via G131 and Kozykappa, with banany338 | 2 |

The two passes together save 28 Toffolis. The total fell from 12,836 to 12,808 at 405 qubits. Each official chemistry check ran 78,016 shots. Both passed at a cost of 243,084,921.0220784. The one-body and two-body errors were 0.0199999998210 and 0.0199999998200, close to the 0.020 limits. The energy gap was 3.914898000399.

We also tested reducing the number of copies per group to 44. The [rank screen](chemistry_rank_screen.py) now supports extrapolating the update and shuffling the group order. It ends with ordinary projections to recover factors of the requested rank. All three 400-sweep trials exceeded the two-body limit. The submission keeps 45 copies.

| Relaxation | Group order | Two-body error |
| ---: | --- | ---: |
| 1.00 | Sequential | 0.0205471211 |
| 1.35 | Shuffled with seed 912 | 0.0205471271 |
| 1.65 | Sequential | 0.0205469054 |

To repeat the best trial, put the official verifier directory on PYTHONPATH and run `python competition/chemistry_rank_screen.py path/to/submission.npz --copies 44 --sweeps 400 --relaxation 1.65`.

## Decoder and reproduction

The [Areeb Ali V64 decoder](https://www.kaggle.com/code/areebbb/qai-hidden-costs-of-quantum-circuits-33-98255) is unchanged. We checked both upstream 102,400-shot reports against its SHA-256. Neither report observed a value or phase error. The decoder family has known rare failures, as described by Aldemir. We did not rerun the decoder locally.

Attach [the earlier hosted notebook](https://www.kaggle.com/code/shreyanshsingh7777/qcc-direct-carry-dec28), Aldemir V4 and the [competition files](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data) to reproduce the [offline run](https://www.kaggle.com/code/shreyanshsingh7777/qcc-routed-carry-dec28). The notebook checks both source archives and every output member. It preserves credits, license files and notices. Some components come from compiled public artifacts. See the [host's guidance on prize eligibility](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065).

All 17 circuit hashes and both inverse costs matched locally and on Kaggle. The hosted weights differ slightly in floating point. Hosted chemistry cost was 243,084,921.02207792. ZIP timestamps can change when rebuilding.

| Artifact | SHA-256 |
| --- | --- |
| Submitted archive | `025a4410eac245e641ac5a018e08cc0700d6d5ce2dbeeb6e24bd5cae58cf225d` |
| Hosted archive | `a28ab966975ba3f2afdfa2d92ad97efc0693d0cc59af2190e851fe46191b8694` |
| Submitted coefficients | `4b655a1784261d355157ace57173ad11988e5987eb9a8fd8edbdc9c7bcaa4816` |
| Hosted coefficients | `c1a01671530139a32705218ecdaa9dc718e224a31722175da0edde7aa9aa1ada` |
| Routed inverse | `94ffb885749440a007a897605ee976ac0a999760599df8530d4efd496b05f4d0` |

For the optional binary regression tests, put the Aiarys V27 and Aldemir V4 inverse files under `competition/research/advance/dec24/dec27/` and `competition/research/advance/dec24/aldZip/`, respectively. Run `python -m unittest discover -s competition -p "test_direct_carry.py"` with kickmix available.
