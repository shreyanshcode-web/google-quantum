# January 2, 2027 | Fixed-fit comparison

[Kaggle](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/submissions) scored **#60859271 at 34.07077**, up **0.00018** from [#60848852](RESEARCH_2027-01-02.md). The [public leaderboard](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/leaderboard) at 15:17 UTC placed us **591st of 6,296**. Rank 150 needed **34.25102**, leaving a gap of **0.18025**. The earlier entry's rank of 401 at 04:35 UTC reflects a different leaderboard. The score rose while the field moved faster.

The [metric](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation) puts the single-task target at approximately `(34.07077 / 34.25102)^3` of the current cost. That would require saving 101 Toffolis per chemistry pass at fixed width and normalization, or 25.50 inverse square root Toffoli equivalents per shot at fixed width. A 35-qubit inverse circuit could spend about 20.16 additional equivalents at this cutoff. These estimates hold both other tasks fixed.

## Evidence

The [hosted notebook](https://www.kaggle.com/code/shreyanshsingh7777/qcc-fixed-fit-comparison-jan02) completed as version 1. We submitted the local ZIP at 09:03 UTC. Its estimate was 34.070817. The estimate combines the local chemistry cost with published measurements for the other tasks. The difference from the public score is small enough to matter when comparing close entries.

The [builder](integrate_release.py) checks both parent manifests and their archives. It takes the public binaries from [varianceofx V2](https://www.kaggle.com/code/varianceofx/eight-choices-for-one-phase-correction) with the [Syed Asad Ali builder](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) attribution and upstream licenses. Comparing all 18 member hashes to #60848852 shows one change, the public `dqi.kmb` file. The release reports 102,400 passing shots with zero value and phase errors. The unchanged inverse circuit has a published 200,540,928-shot check. We reused these published observations.

Both previous 78,016-shot chemistry checks carry over by hash. The 15 loaders and 45-copy fit retain 19.996 mHa for each residual, 405 qubits and 12,760 Toffolis. Two other public 44-copy fits from the local research collection failed the second 20 mHa bound. The fresh polished fit gave 19.918494 and 20.311817 mHa, and the W23 selected fit gave 19.342872 and 20.264787 mHa. Neither was submitted. The [public catalog](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) contained 1,279 entries at 15:17 UTC, including 782 chemistry and 261 inverse square root records.

## Replay

With the dependencies in the [loader report](RESEARCH_2027-01-02.md), use the completed loader output and the public version 2 output with their original notices and reports.

```powershell
python competition/integrate_release.py path/to/loader_output path/to/public_output path/to/new_output
python -m unittest discover -s competition -p "test*.py"
```

The local rebuild reproduces the uploaded archive and report byte for byte. The hosted version reproduces all 17 circuit hashes. Floating-point differences in the parent fit change the hosted NPZ and archive hashes. The repository notebooks also use a revised archive publication step to preserve access on Windows. This change leaves the submitted members unchanged.

| File | SHA-256 |
| --- | --- |
| Submitted ZIP, 229,289,431 bytes | `11508d3d0519b3a639508dad5e2c747de98ebbd25d4910d6dc94eda11679fc90` |
| Local verification.json | `2eb3659ab520c8eb09cb2f910d23e0238ab28083f1ce0e8de26c4f02b78459ab` |
| Hosted ZIP, reported | `95f5fe30fcb69596e52164411e149ba50f3de2c88b3a01bc9788bc5be2820b8f` |
| Hosted verification.json | `52fc22c60c8632319588e682aa3f8afc5a7165a243b6d7752fdc9b7b6592cf2a` |
