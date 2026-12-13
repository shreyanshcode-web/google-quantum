"""Build the pinned December 13 three-task Kaggle submission notebook."""

from pathlib import Path
import json


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


cells = [
    markdown("""# Verified three-task circuit frontier · 13 December 2026

This notebook tests a new circuit combination for the [Google Quantum AI Verifiable Quantum Circuit Compilation competition](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation). The metric is the geometric mean of three reference-cost ratios, not prediction accuracy on labeled rows. The public leaderboard's rank-200 score was 33.63287 when this candidate was built; the cutoff and the private-salt DQI outcome can change.

**Sources and credit.** [Alex Chilton's public portfolio](https://www.kaggle.com/code/alexchilton/33-63-lb-which-circuits-survive-private-salt) supplies the inverse-square-root circuit and chemistry family. The DQI circuit is Vladislav Lavrentev's `59c9f83e7dca` from the Apache-2.0 [VQCC public circuits dataset](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits), derived from the [early-measurement and qubit-reuse notebook](https://www.kaggle.com/code/lightningv08/33-63237-dqi-early-measurement-qubit-reuse). Syed Asad Ali built the original circuit generators; the upstream notebooks name the other contributors. This notebook assembles and independently verifies public circuits; it does not claim to train a new model or originate their circuit designs.

The two source files are selected by full SHA-256. Every task must pass its unmodified official verifier before `submission.zip` is written. The DQI verifier uses the default salt here; Kaggle's scoring salt may give a different number of failures. Set `QCC_DQI_SALTS` to comma-separated salt labels for optional additional full-size checks.
"""),
    code("""import hashlib, json, math, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)
PORTFOLIO_SHA256 = 'a8af277fc6b2d41f679730f8154a95e2a0ba7c74379858081b93fcc5762298c2'
DQI_SHA256 = '59c9f83e7dca1bf7dcb655eebb3183fe9615662ba19feaddc4ffa6189eb60fcc'
REFERENCE = {'invsqrt': 2076774.233715282,
             'dqi': 24439463583672.93,
             'dfthcsos': 3355599588.3155375}

def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def find_pinned(name, digest):
    matches = [p for p in ROOT.rglob(name) if p.is_file() and sha256(p) == digest]
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected one {name} with SHA-256 {digest}; found {len(matches)}. Attach the pinned public source version.')
    return matches[0]

portfolio = find_pinned('submission.zip', PORTFOLIO_SHA256)
dqi = find_pinned('59c9f83e7dca.kmb', DQI_SHA256)
print('Portfolio:', portfolio, PORTFOLIO_SHA256, flush=True)
print('DQI:', dqi, DQI_SHA256, flush=True)

names = ['invsqrt.kmb', 'dqi.kmb', 'dfthcsos/submission.npz'] + [f'dfthcsos/angle_k_{i}.kmb' for i in range(15)]
work = tempfile.TemporaryDirectory(prefix='qcc-frontier-')
stage = Path(work.name)
(stage/'dfthcsos').mkdir()
with zipfile.ZipFile(portfolio) as source:
    assert sorted(source.namelist()) == sorted(names), 'Unexpected portfolio members'
    assert source.testzip() is None, 'Corrupt portfolio member'
    for name in names:
        if name == 'dqi.kmb':
            continue
        with source.open(name) as src, (stage/name).open('wb') as dst:
            shutil.copyfileobj(src, dst, 4*1024*1024)

official = next(ROOT.rglob('verify_submission_invsqrt.py')).parents[2]
verifiers = official/'verifiers'
env = dict(os.environ,
           PYTHONPATH=os.pathsep.join([str(official/'kickmix'), str(verifiers),
                                       os.environ.get('PYTHONPATH', '')]),
           OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
print('Official verifiers:', verifiers, flush=True)
"""),
    code("""commands = {
    'dfthcsos': ['dfthcsos/verify.py', str(stage/'dfthcsos')],
    'invsqrt': ['invsqrt/verify_submission_invsqrt.py', str(stage/'invsqrt.kmb'), '--max-workers', '2'],
    'dqi': ['dqi/verify_submission_dqi.py', str(dqi), '--max-workers', '3'],
}
results = {}
for task in ('dfthcsos', 'invsqrt', 'dqi'):
    proc = subprocess.run([sys.executable, *commands[task]], cwd=verifiers,
                          env=env, capture_output=True, text=True)
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f'{task} verifier output: {proc.stdout[-800:]} {proc.stderr[-800:]}') from error
    if proc.returncode or result.get('status') != 'PASS' or not math.isfinite(result.get('score', float('nan'))) or result['score'] <= 0:
        raise ValueError(f'{task} rejected: {str(result)[:900]} {proc.stderr[-400:]}')
    results[task] = result
    print(task, 'PASS', result['score'], 'qubits', result.get('num_qubits'),
          'failures', result.get('value_errors', 0) + result.get('phase_errors', 0), flush=True)

salt_results = {}
for salt in filter(None, (s.strip() for s in os.environ.get('QCC_DQI_SALTS', '').split(','))):
    proc = subprocess.run([sys.executable, *commands['dqi'], '--salt', salt],
                          cwd=verifiers, env=env, capture_output=True, text=True)
    result = json.loads(proc.stdout)
    if proc.returncode or result.get('status') != 'PASS':
        raise ValueError(f'DQI salt {salt} rejected: {str(result)[:900]}')
    salt_results[salt] = result
    print('DQI salt', salt, result['score'], 'failures',
          result.get('value_errors', 0) + result.get('phase_errors', 0), flush=True)

costs = {task: result['score'] for task, result in results.items()}
estimate = math.prod(REFERENCE[task]/costs[task] for task in REFERENCE)**(1/3)
print('Default-salt estimated score:', estimate, flush=True)
print('Current scored entry: 33.62699; rank-200 snapshot: 33.63287', flush=True)
"""),
    code("""partial = OUT/'submission.partial.zip'
with zipfile.ZipFile(portfolio) as source, zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as target:
    for name in names:
        if name == 'dqi.kmb':
            with dqi.open('rb') as src, target.open(name, 'w', force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 4*1024*1024)
        else:
            with source.open(name) as src, target.open(name, 'w', force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 4*1024*1024)
with zipfile.ZipFile(partial) as check:
    assert sorted(check.namelist()) == sorted(names) and check.testzip() is None
partial.replace(OUT/'submission.zip')

report = {
    'portfolio_sha256': PORTFOLIO_SHA256,
    'dqi_sha256': DQI_SHA256,
    'submission_sha256': sha256(OUT/'submission.zip'),
    'default_salt_estimate': estimate,
    'costs': costs,
    'results': results,
    'additional_dqi_salts': salt_results,
    'sources': {
        'invsqrt_and_chemistry': 'https://www.kaggle.com/code/alexchilton/33-63-lb-which-circuits-survive-private-salt',
        'dqi': 'https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits',
        'dqi_author': 'Vladislav Lavrentev',
        'original_generators': 'Syed Asad Ali',
    },
}
(OUT/'verification.json').write_text(json.dumps(report, indent=2, default=str))
print('Wrote verified', OUT/'submission.zip', 'SHA-256', report['submission_sha256'], flush=True)
work.cleanup()
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
path = Path(__file__).with_name("frontier_submission.ipynb")
path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(path)
