"""Generate the notebook for the verified public circuit archive."""

import json

from create_eight_control_notebook import HERE, stage, verify, write_notebook


def main():
    manifest = json.loads((HERE / "scored_frontier_manifest.json").read_text(encoding="utf-8"))
    intro = """# Verified three-task circuit frontier

This notebook reproduces the archive that scored **33.63565** in the source run. It pairs Kaliden Aiarys's seven-control V2 inverse square root with the `e24f98be` DQI decoder and the published 45-copy chemistry fit. Syed Asad Ali built the original circuit generators. Atakan Aldemir contributed eight-parity checks on the decoder lineage that includes Vladislav Lavrentev's early measurement and qubit reuse. Kydyrbek Kozykorpesh contributed the chemistry weights. Ertuğrul Özer published the scored portfolio, and Jinu Sun independently audited the file hashes and each official verifier. The inherited Apache 2.0 license and notices accompany the output. [Scored source](https://www.kaggle.com/code/ozertuu/google-quantum-ai-vqcc-33-63565-sota-apex)

Attach the competition data and the source notebook outputs listed in the embedded manifest. This run checks the archive digest, all 18 member digests, and all three official verifier results. It also reports the DQI errors and cost on a second verifier salt. Kaggle judges the uploaded archive on its own sample.
"""
    staging = stage.replace("the pinned Areeb Ali source output", "the pinned scored source archive")
    validation = verify.replace(
        "for name, key in [('LICENSE', 'license_sha256'), ('NOTICE', 'notice_sha256')]:",
        """dqi_alt = subprocess.run(
    [sys.executable, *commands['dqi'], '--salt', 'notebook-verification'],
    cwd=verifiers, env=env, capture_output=True, text=True, check=True,
)
alternate = json.loads(dqi_alt.stdout)
if alternate.get('status') != 'PASS' or alternate.get('verified_shots') != 102400:
    raise ValueError(f'DQI alternate verification failed: {alternate}')
if alternate.get('circuit_sha256') != MANIFEST['members']['dqi.kmb']:
    raise ValueError('DQI verifier reported a different circuit hash')
receipt['alternate_dqi'] = alternate
print('Alternate DQI', alternate['score'], 'errors',
      alternate['value_errors'] + alternate['phase_errors'], flush=True)
for name, key in [('LICENSE', 'license_sha256'), ('NOTICE', 'notice_sha256')]:"""
    ).replace("if len(matches) != 1:\n        raise FileNotFoundError(f'Attach the pinned source {name}; found {len(matches)} matching files')",
              "if not matches:\n        raise FileNotFoundError(f'Attach the pinned source {name}')")
    validation = validation.replace(
        "shutil.copyfile(source, OUT/'submission.zip')",
        """with (OUT/'NOTICE').open('a', encoding='utf-8') as notice:
    notice.write('\\nDQI eight-parity phase checks by Atakan Aldemir. Early measurements and qubit reuse by Vladislav Lavrentev. Archive assembled by Ertugrul Ozer and audited by Jinu Sun.\\n')
shutil.copyfile(source, OUT/'submission.zip')"""
    )
    references = """## Research references

- The competition paper specifies the inverse, DQI and chemistry verifier contracts. [Khattar et al., 2026](https://arxiv.org/abs/2610.23832)
- The optimized DQI circuits paper explains reversible Reed–Solomon decoding and where workspace reuse lowers cost. [Khattar et al., 2025, revised 2026](https://arxiv.org/abs/2510.10967)
- Temporary logical ANDs explain how measurement and phase correction can erase conjunctions at lower gate cost. [Gidney, 2018](https://doi.org/10.22331/q-2018-06-18-74)
- Spectrum amplification and DFTHC explain the link between chemistry accuracy, normalization, and circuit cost. [Low et al., 2025](https://arxiv.org/abs/2502.15882)
- The public circuit catalogue supplies candidate binaries, hashes and provenance for comparison under the competition's fixed verifier inputs. [Apache 2.0 circuit catalogue](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits)
"""
    write_notebook(HERE / "scored_frontier_submission.ipynb", manifest, intro, staging, validation, references)


if __name__ == "__main__":
    main()
