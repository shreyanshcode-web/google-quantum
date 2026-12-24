"""Build the offline Kaggle notebook for the three-task margin refit."""

import json
from pathlib import Path

from create_eight_control_notebook import cell

HERE = Path(__file__).resolve().parent
V24_NOTICE = "dc8fd9d641d125ab04add88691a9d27cfa3d7c72bd291498687acc406223861a"
SOURCES = [
    "goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390",
    "varianceofx/vqcc-positive-spectrum-refit",
    "areebbb/qai-beyond-the-quantum-frontier-33-63898",
]

INTRO = """# FeMoCo refit with explicit accuracy margins

Syed Asad Ali built the original circuits. This run combines the [V25 portfolio](https://www.kaggle.com/code/goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390) with a new constrained update to the [positive spectrum fit](https://www.kaggle.com/code/varianceofx/vqcc-positive-spectrum-refit). The [V24 audit](https://www.kaggle.com/code/areebbb/qai-beyond-the-quantum-frontier-33-63898) supplies the Apache license and contributor notice.

The starting point runs close to the energy gap floor and both error limits. We keep the 15 angle loaders, zero coefficients and orbital assignment fixed. We fit the nonzero weights and identity coefficients with a weighted minimum-norm Newton step. A three-by-three solve controls the two reconstruction errors and energy gap simultaneously. Each target is one billionth of a Hartree inside its limit.

Attach all three notebook outputs and the official competition data. The run checks the source archive, reads the published full-verifier results for the two unchanged tasks and verifies chemistry twice. It only packages a fit below the original V25 chemistry cost. Floating point variations can change the final coefficient bytes.
"""

MARGIN_INPUT = "params = pinned('positive-spectrum.npz', '3d772260f024a156a78cb2aa8104729484e396e6ab94fce2d192ed735b53d9cd')\n"
PREAMBLE = """import hashlib, json, os, shutil, sys, tempfile, zipfile
from pathlib import Path

root = Path(os.environ.get('QCC_INPUT', '/kaggle/input'))
out = Path(os.environ.get('QCC_OUTPUT', '/kaggle/working'))
out.mkdir(parents=True, exist_ok=True)
official = next(root.rglob('dfthcsos/verify.py')).parents[2]
sys.path[:0] = [str(official / 'kickmix'), str(official / 'verifiers')]

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def pinned(name, expected):
    for p in root.rglob(name):
        if p.is_file() and sha(p) == expected:
            return p
    raise FileNotFoundError(f'No matching {name} for SHA-256 {expected}')

"""
SETUP_START = PREAMBLE + """parent = pinned('submission.zip', '76a9bc044ad3c42c3f79ccc9e0f40f5560284d27fb561a09e3a89f3ed03abd98')
receipt_file = pinned('receipt.json', '575b021693059bc4a05019c929502ba7e8408aaa6230127c89d33725baad8eba')
"""
SETUP_END = """license_path = pinned('LICENSE', 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30')
notice_path = pinned('NOTICE', 'NOTICE_DIGEST')
source = json.loads(receipt_file.read_text(encoding='utf-8'))
members = source['members'].copy()
npz = 'dfthcsos/submission.npz'
angles = {f'dfthcsos/angle_k_{k}.kmb' for k in range(15)}
expected_names = angles | {npz, 'dqi.kmb', 'invsqrt.kmb'}
if set(members) != expected_names:
    raise ValueError('Unexpected source receipt')
for task, count in [('invsqrt', 200540928), ('dqi', 102400)]:
    result = source['verify'][task]
    if (result['status'] != 'PASS' or result['verified_shots'] != count or
            result['circuit_sha256'] != members[task + '.kmb']):
        raise ValueError(f'Invalid published verification for {task}')
    print(task, 'published check passed', count, 'shots')

temp = tempfile.TemporaryDirectory()
stage = Path(temp.name)
chem = stage / 'dfthcsos'
chem.mkdir()
with zipfile.ZipFile(parent) as z:
    if len(z.infolist()) != 18 or set(z.namelist()) != expected_names:
        raise ValueError('Unexpected archive entries')
    for name, expected in members.items():
        with z.open(name) as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Changed source file {name}')
        if name in angles:
            (stage / name).write_bytes(z.read(name))
print('Verified all 18 V25 source files')
"""

CHECK = """with threadpool_limits(limits=2):
    refit(params, stage / npz)
    reports = {}
    for salt in ['', 'recheck']:
        report = verify.verify(chem, salt=salt)
        stats = report['metrics']
        margins = [verify.ERROR_1_THRESHOLD - stats['error_1'],
                   verify.ERROR_2_THRESHOLD - stats['error_2'],
                   stats['E_gap'] - verify.E_GAP_FLOOR]
        if (report['status'] != 'PASS' or report['verified_shots'] != 78016
                or not report['score'] < source['verify']['dfthcsos']['score']
                or not min(margins) > 9e-10):
            raise ValueError(report)
        reports[salt or 'default'] = report
        print('Chemistry passed', salt or 'default', report['score'], 'margins', margins)
"""

PACKAGE_START = """members[npz] = sha(stage / npz)
archive = stage / 'submission.zip'
with zipfile.ZipFile(parent) as z, zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as dest:
    for name in z.namelist():
        with dest.open(name, 'w') as target:
            with ((stage / npz).open('rb') if name == npz else z.open(name)) as src:
                shutil.copyfileobj(src, target, length=4*1024*1024)
with zipfile.ZipFile(archive) as z:
    if len(z.infolist()) != 18 or set(z.namelist()) != expected_names:
        raise ValueError('Incorrect output files')
    for name, expected in members.items():
        with z.open(name) as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Output differs from verified bytes for {name}')
record = {'members': members, 'archive_sha256': sha(archive), 'chemistry': reports,
"""
PUBLISHED = """          'published_verification': {k: source['verify'][k] for k in ['invsqrt', 'dqi']}}
"""
RECEIPT = """(out / 'verification.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
shutil.copyfile(license_path, out / 'LICENSE')
"""
MARGIN_NOTICE = """extra = ('\\ngoodpjw2008 V25 decoder ordering. varianceofx positive-spectrum fit based on '
         'Kydyrbek Kozykorpesh. Modified W and H2_I with a fixed-support margin correction.\\n')
"""
PACKAGE_END = """(out / 'NOTICE').write_text(notice_path.read_text(encoding='utf-8') + extra, encoding='utf-8')
shutil.copyfile(archive, out / 'submission.zip')
print('Archive verified', record['archive_sha256'])
temp.cleanup()
"""


def build(name, slug, title, sources, intro, setup_input, check, notice, notice_digest=V24_NOTICE):
    setup = SETUP_START + setup_input + SETUP_END.replace('NOTICE_DIGEST', notice_digest)
    write_notebook(name, slug, title, sources, intro, setup, name, check, PUBLISHED, notice)


def write_notebook(name, slug, title, sources, intro, setup, model_name, check, evidence, notice,
                   *, datasets=None, model_source=None, package_start=PACKAGE_START):
    target = f"{name}_submission.ipynb"
    model = model_source or (HERE / f"{model_name}.py").read_text(
        encoding="utf-8").split('if __name__ ==')[0]
    package = package_start + evidence + RECEIPT + notice + PACKAGE_END
    cells = [cell("markdown", intro), cell("code", setup), cell("code", model),
             cell("code", check), cell("code", package)]
    notebook = {"cells": cells, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}
    hosted = HERE / "kernel" / name
    hosted.mkdir(exist_ok=True, parents=True)
    metadata = {
        "id": f"shreyanshsingh7777/{slug}",
        "title": title, "code_file": target,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": datasets or [], "kernel_sources": sources,
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    }
    for path, payload in [(HERE / target, notebook), (hosted / target, notebook),
                          (hosted / "kernel-metadata.json", metadata)]:
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main():
    build("margin_refit", "qcc-chemistry-margin-refit-dec16", "QCC Chemistry Margin Refit Dec16",
          SOURCES, INTRO, MARGIN_INPUT, CHECK, MARGIN_NOTICE)


if __name__ == "__main__":
    main()
