"""Generate the self-contained, attributed hybrid verification notebook."""

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).parent
MANIFEST = json.loads((HERE/'silver_hybrid_manifest.json').read_text(encoding='utf-8'))


def cell(kind, source):
    result = {'cell_type': kind, 'source': source.splitlines(keepends=True), 'metadata': {},
              'id': hashlib.sha1(source.encode()).hexdigest()[:12]}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


intro = f"""# Inverse square root and projected DQI hybrid

The circuit set uses {MANIFEST.get('inverse_description', "varianceofx's eight-control shift")}, Atakan Aldemir's DQI decoder with two projected checks, and goodpjw2008's refined chemistry weights. Syed Asad Ali built the original circuit generators. This notebook carries the inherited Apache 2.0 license and notices, then runs the official chemistry, inverse and DQI verifiers. It checks DQI on two salts.

The source verifier receipts imply scores of about {MANIFEST.get('source_score_range', '33.63515 and 33.63528')} on those two sampled DQI runs. The competition evaluator uses its own salt. The decoder authors document known value counterexamples, and DQI failures can lower the competition score.

Attach the competition data and the three Kaggle notebook outputs named in the manifest. The manifest selects exact source archives and all required member hashes.
"""

run = """import math
import os
import subprocess
import sys
import tempfile

inputs = Path('/kaggle/input')
output = Path('/kaggle/working')
output.mkdir(parents=True, exist_ok=True)
manifest = json.loads(MANIFEST_JSON)

archives = {sha256(p): p for p in sorted(inputs.rglob('submission.zip')) if p.is_file()}
missing = {name: entry['archive_sha256'] for name, entry in manifest['sources'].items()
           if entry['archive_sha256'] not in archives}
if missing:
    raise FileNotFoundError(f'Pinned source archives unavailable: {missing}. Mounted digests: {sorted(archives)}')
sources = {name: archives[entry['archive_sha256']] for name, entry in manifest['sources'].items()}
official = next(inputs.rglob('verify_submission_invsqrt.py')).parents[2]
verifiers = official/'verifiers'
env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(official/'kickmix'), str(verifiers),
                                                  os.environ.get('PYTHONPATH',''))),
           OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')

def verified(args):
    proc = subprocess.run([sys.executable, *args], cwd=verifiers, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f'{args[0]} failed: {proc.stdout[-1000:]} {proc.stderr[-1000:]}')
    result = json.loads(proc.stdout)
    if result.get('status') != 'PASS' or not math.isfinite(result.get('score', float('nan'))):
        raise ValueError(f'{args[0]} rejected the circuit: {result}')
    print(args[0], 'PASS', result['score'], flush=True)
    return result

def pinned_file(name, digest):
    return next(p for p in sorted(inputs.rglob(name)) if p.is_file() and sha256(p)==digest)

with tempfile.TemporaryDirectory(prefix='circuit-hybrid-') as temporary:
    workspace = Path(temporary)
    candidate = workspace/'candidate.zip'
    receipt = build(sources, candidate, manifest)
    stage = workspace/'circuits'
    with zipfile.ZipFile(candidate) as archive:
        archive.extractall(stage)
    print('Verified 18 member hashes and ZIP CRC', flush=True)
    chemistry = verified(['dfthcsos/verify.py', str(stage/'dfthcsos')])
    inverse = verified(['invsqrt/verify_submission_invsqrt.py', str(stage/'invsqrt.kmb'), '--max-workers', '4'])
    command = ['dqi/verify_submission_dqi.py', str(stage/'dqi.kmb'), '--max-workers', '3']
    dqi = {salt: verified([*command, '--salt', salt]) for salt in ('', 'notebook-verification')}
    receipt['results'] = dict(chemistry=chemistry, inverse=inverse, dqi=dqi)
    receipt['local_scores'] = {salt: (3355599588.3155375/chemistry['score'] * 2076774.233715282/inverse['score']
                                      * 24439463583672.93/result['score'])**(1/3) for salt,result in dqi.items()}
    license_file = pinned_file('LICENSE', manifest['license_sha256'])
    notices = [pinned_file('NOTICE', manifest['base_notice_sha256']),
               pinned_file('NOTICE', manifest['sources']['decoder']['notice_sha256'])]
    shutil.copyfile(license_file, output/'LICENSE')
    (output/'NOTICE').write_text('\\n\\n'.join(p.read_text(encoding='utf8') for p in notices)
        + '\\n\\nChemistry coefficient refit: goodpjw2008.\\nhttps://www.kaggle.com/code/goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6351\\n', encoding='utf8')
    (output/'verification.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
    shutil.copyfile(candidate, output/'submission.zip')
    print('Output archive ready', receipt['archive_sha256'], receipt['local_scores'], flush=True)
"""

builder = (HERE/'build_silver_hybrid.py').read_text(encoding='utf8').split('\ndef main():', 1)[0]
cells = [cell('markdown', intro), cell('code', builder),
         cell('code', 'MANIFEST_JSON = '+repr(json.dumps(MANIFEST))+'\n'+run)]
notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
          'name': 'python3'}}, 'nbformat': 4, 'nbformat_minor': 5}
(HERE/'silver_hybrid_submission.ipynb').write_text(json.dumps(notebook, indent=1)+'\n', encoding='utf8')
