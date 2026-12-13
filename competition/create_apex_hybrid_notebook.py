"""Generate the credited Apex V10 plus lower-cost chemistry Kaggle notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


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


builder = Path(__file__).with_name("build_apex_hybrid.py").read_text(encoding="utf-8")
builder = builder.split("\ndef main() -> None:", 1)[0]
builder = builder.replace("from __future__ import annotations\n", "")

cells = [
    cell("markdown", """# Verified Apex V10 hybrid · 13 December 2026

This notebook assembles [Kaliden Aiarys's public Apex V10 decoder and inverse circuit](https://www.kaggle.com/code/kalidenaiarys/vqcc-33-63299-lb-apex-adaptive-invsqrt-dqi) with the [lower-cost public chemistry fit](https://www.kaggle.com/code/alexchilton/33-63-lb-which-circuits-survive-private-salt). The Apex source scored **33.63299** on Kaggle. The chemistry loaders match byte for byte; replacing only the factorization lowers its official cost from **244,110,491.86** to **244,110,470.2081**. Kaggle's DQI salt and the live leaderboard can change the final score and rank.

**Credit and scope.** Syed Asad Ali built the original circuit generators. Vladislav Lavrentev contributed the early-measurement DQI decoder; Kaliden Aiarys added the 20-bit checks and adaptive inverse. The latest chemistry fit comes from [Dennis6886's refit lab](https://www.kaggle.com/code/dennis6886/qcc-verified-circuit-refit-lab), with upstream work by goodpjw2008; the loaders are credited to maoxin123. The source outputs and this assembly use Apache-2.0. This is a verified circuit compilation pipeline, not a trained prediction model. The [official competition](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/) has no labeled training table.

Attach the competition input and the outputs of both linked public notebooks. The full SHA-256 of each source is pinned. All three unmodified official verifiers must pass before the ZIP is emitted. The DQI verifier evaluates 102,400 shots; a zero-error local run is not a guarantee for the leaderboard's hidden salt.
"""),
    cell("code", builder),
    cell("code", """import math, os, subprocess, sys, tempfile

ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)

def find_source(digest):
    matches = [p for p in ROOT.rglob('submission.zip') if sha256(p) == digest]
    if len(matches) != 1:
        raise FileNotFoundError(f'Attach one public source ZIP with SHA-256 {digest}; found {len(matches)}')
    return matches[0]

apex = find_source(APEX_SHA)
chemistry = find_source(CHEM_LATEST_SHA)
work = tempfile.TemporaryDirectory(prefix='apex-hybrid-')
candidate = Path(work.name)/'candidate.zip'
receipt = build(apex, chemistry, candidate, chemistry_digest=CHEM_LATEST_SHA)
print('Built hybrid', receipt['archive_sha256'], receipt['bytes'], flush=True)

official = next(ROOT.rglob('verify_submission_invsqrt.py')).parents[2]
verifiers = official/'verifiers'
env = dict(os.environ,
           PYTHONPATH=os.pathsep.join([str(official/'kickmix'), str(verifiers), os.environ.get('PYTHONPATH', '')]),
           OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
stage = Path(work.name)/'stage'
stage.mkdir()
with zipfile.ZipFile(candidate) as archive:
    archive.extractall(stage)

commands = {
    'chemistry': ['dfthcsos/verify.py', str(stage/'dfthcsos')],
    'inverse': ['invsqrt/verify_submission_invsqrt.py', str(stage/'invsqrt.kmb'), '--max-workers', '2'],
    'dqi': ['dqi/verify_submission_dqi.py', str(stage/'dqi.kmb'), '--max-workers', '3'],
}
reference = {'chemistry': 3355599588.3155375,
             'inverse': 2076774.233715282,
             'dqi': 24439463583672.93}
results = {}
for name, command in commands.items():
    proc = subprocess.run([sys.executable, *command], cwd=verifiers, env=env,
                          capture_output=True, text=True)
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f'{name}: {proc.stdout[-600:]} {proc.stderr[-600:]}') from error
    if proc.returncode or result.get('status') != 'PASS' or not math.isfinite(result.get('score', float('nan'))):
        raise ValueError(f'{name} verifier rejected the archive: {str(result)[:900]} {proc.stderr[-400:]}')
    results[name] = result
    print(name, 'PASS', result['score'], 'errors',
          result.get('value_errors', 0) + result.get('phase_errors', 0), flush=True)

receipt['results'] = results
receipt['default_salt_estimate'] = math.prod(reference[name] / results[name]['score'] for name in reference) ** (1/3)
shutil.copyfile(candidate, OUT/'submission.zip')
(OUT/'verification.json').write_text(json.dumps(receipt, indent=2, default=str), encoding='utf-8')
print('Default-salt estimate', receipt['default_salt_estimate'], flush=True)
print('Ready:', OUT/'submission.zip', flush=True)
work.cleanup()
"""),
    cell("markdown", """## Public data and further optimization

The [official competition data](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data) supplies the fixed FeMoCo integrals and the three verifiers. The [Apache-2.0 public circuits dataset](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits) indexes candidate circuits with hashes and local costs; it is useful for source search, not supervised learning. The [original generator portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) provides rebuild code. New circuits should be accepted only after official verification across the full task inputs, and DQI should be checked on several independent salts because one failure can erase a small gate saving.
"""),
]

notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.13"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
target = Path(__file__).with_name("apex_hybrid_submission.ipynb")
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(target)
