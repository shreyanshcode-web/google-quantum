"""Generate the pinned, credited eight-control Kaggle submission notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).parent
MANIFEST = json.loads((HERE / "eight_control_manifest.json").read_text(encoding="utf-8"))


def cell(kind: str, source: str) -> dict:
    result = {
        "cell_type": kind,
        "id": hashlib.sha1(source.encode()).hexdigest()[:12],
        "metadata": {},
        "source": source.splitlines(True),
    }
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


intro = """# Verified eight-control circuit submission · 14 December 2026

This notebook reproduces the exact [33.63508 publicly scored archive](https://www.kaggle.com/code/areebbb/qai-beyond-the-quantum-frontier-33-63508). Its inverse-square-root circuit uses the [eight-control shift by varianceofx](https://www.kaggle.com/code/varianceofx/vqcc-eight-control-inverse-shift). The DQI circuit is byte-identical to our previous 33.63299 submission. The notebook pins the source archive and all 18 members, then runs the three unmodified official verifiers before publishing `submission.zip`.

**Attribution.** Syed Asad Ali built the original inverse, DQI, and chemistry circuit generators under Apache-2.0. varianceofx improved the inverse shift and conditional cleanup. Areeb Ali audited and published the scored archive. Additional upstream DQI work is credited to Vladislav Lavrentev and Kaliden Aiarys. This notebook assembles and verifies public quantum circuits; it does not train a prediction model. The source notebook's Apache-2.0 LICENSE and inherited NOTICE should accompany any redistribution.

Attach the competition data and the output of the linked Areeb Ali notebook. A 33.63508 source score is evidence of improvement, not a guarantee of our score or a top-200 rank: the live cutoff and hidden DQI salt can change.
"""

stage = """import hashlib, json, math, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

MANIFEST = json.loads(MANIFEST_JSON)
ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)

def sha256_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

source_matches = [p for p in ROOT.rglob('submission.zip')
                  if sha256_file(p) == MANIFEST['archive_sha256']]
if len(source_matches) != 1:
    raise FileNotFoundError('Attach the pinned Areeb Ali source output; found '
                            + str(len(source_matches)) + ' matching archives')
source = source_matches[0]
with zipfile.ZipFile(source) as archive:
    if set(archive.namelist()) != set(MANIFEST['members']) or archive.testzip() is not None:
        raise ValueError('The source ZIP has unexpected members or a bad CRC')
    for name, expected in MANIFEST['members'].items():
        with archive.open(name) as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Source member changed: {name}')

work = tempfile.TemporaryDirectory(prefix='eight-control-')
stage_dir = Path(work.name) / 'stage'
stage_dir.mkdir()
with zipfile.ZipFile(source) as archive:
    archive.extractall(stage_dir)
print('Pinned source and 18 members verified:', source, flush=True)
"""

verify = """official = next(ROOT.rglob('verify_submission_invsqrt.py')).parents[2]
verifiers = official / 'verifiers'
env = dict(os.environ,
           PYTHONPATH=os.pathsep.join([str(official/'kickmix'), str(verifiers), os.environ.get('PYTHONPATH', '')]),
           OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
commands = {
    'chemistry': ['dfthcsos/verify.py', str(stage_dir/'dfthcsos')],
    'inverse': ['invsqrt/verify_submission_invsqrt.py', str(stage_dir/'invsqrt.kmb'), '--max-workers', '2'],
    'dqi': ['dqi/verify_submission_dqi.py', str(stage_dir/'dqi.kmb'), '--max-workers', '3'],
}
results = {}
for name, command in commands.items():
    proc = subprocess.run([sys.executable, *command], cwd=verifiers, env=env,
                          capture_output=True, text=True)
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f'{name}: {proc.stdout[-600:]} {proc.stderr[-600:]}') from error
    if proc.returncode or result.get('status') != 'PASS' or not math.isfinite(result.get('score', float('nan'))):
        raise ValueError(f'{name} official verifier rejected the archive: {str(result)[:900]} {proc.stderr[-400:]}')
    results[name] = result
    print(name, 'PASS', result['score'], 'errors',
          result.get('value_errors', 0) + result.get('phase_errors', 0), flush=True)

reference = {'chemistry': 3355599588.3155375,
             'inverse': 2076774.233715282,
             'dqi': 24439463583672.93}
receipt = {'source': MANIFEST['source_url'], 'archive_sha256': MANIFEST['archive_sha256'],
           'members': MANIFEST['members'], 'results': results,
           'default_salt_estimate': math.prod(reference[n] / results[n]['score'] for n in reference) ** (1/3)}
for name, key in [('LICENSE', 'license_sha256'), ('NOTICE', 'notice_sha256')]:
    matches = [p for p in ROOT.rglob(name) if p.is_file() and sha256_file(p) == MANIFEST[key]]
    if len(matches) != 1:
        raise FileNotFoundError(f'Attach the pinned source {name}; found {len(matches)} matching files')
    shutil.copyfile(matches[0], OUT/name)
shutil.copyfile(source, OUT/'submission.zip')
(OUT/'verification.json').write_text(json.dumps(receipt, indent=2, default=str), encoding='utf-8')
print('Ready:', OUT/'submission.zip', 'estimate', receipt['default_salt_estimate'], flush=True)
work.cleanup()
"""

def write_notebook(target, manifest, intro_text, staging_code, verification_code, references):
    cells = [
        cell("markdown", intro_text),
        cell("code", "MANIFEST_JSON = " + repr(json.dumps(manifest)) + "\n" + staging_code),
        cell("code", verification_code),
        cell("markdown", references),
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.13"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    write_notebook(
        HERE / "eight_control_submission.ipynb", MANIFEST, intro, stage, verify,
        "The official competition has fixed verifier inputs and no labeled training table. The [Apache-2.0 public circuits dataset](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits) is useful for finding alternate verified circuits; it cannot improve the score without a lower-cost circuit that passes the official verifiers and the hidden DQI salt.",
    )
