"""Rebuild the verified 15-loader portfolio from two immutable input snapshots."""
from pathlib import Path
import shutil
import tempfile
import json
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import numpy as np
from threadpoolctl import threadpool_limits
from dfthcsos import verify
from build_accuracy import sha, require, read_checked, verify_members
from loader_signs import check_loaders


V40_REPORT = 'e18ecc9382494a9cc76eb0b42094b72ed7a0fd6a263728b0643ac3531426b6ac'
# Both manifests were checked independently. The hosted fit has floating
# point differences from the Windows fit, so verify its metrics again.
FIT_REPORTS = {
    'c1d240d7c962ac6fb9c95db7836a163cf187d43aa4bfc16cb9b391563dbe9c09',
    '21a47ce958181d657103155d0017a0b49a1ae3d4e49eb3e3d5fd89cf62c82170',
}
CREDITS = {
    'LICENSE': 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30',
    'LICENSE.kozykappa': '50e6751797c50dedd75ef1b8a0d9e42f5f8472e9fbce91f34718e9f97b0c780a',
    'NOTICE': '7594a55ae8a67e7cae8a38887964140f3a89aaf0eef08473995c6098425fad66',
}
NOTICE = (
    "Original circuit builder Syed Asad Ali. Shreyansh Singh combined the FeMoCo "
    "refit of #60809512 with Moran Zavdi V40, Borrun C31 and Atakan Aldemir "
    "V10. The binary circuits are unmodified. Full upstream notices follow.\n"
)
NPZ = 'dfthcsos/submission.npz'
VERIFIER = '0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'


def find_snapshot(root, allowed):
    for p in root.rglob('verification.json'):
        if (p.parent / 'submission.zip').is_file() and sha(p) in allowed:
            return p.parent
    raise ValueError(f"Missing pinned output. Expected a verification.json digest in {sorted(allowed)}")


def snapshot(folder, allowed):
    path = folder / 'verification.json'
    digest = sha(path)
    require(digest in allowed, f"Unrecognized input report in {folder}")
    report = read_checked(path, digest)
    archive = folder / 'submission.zip'
    require(sha(archive) == report['archive'], f"Wrong ZIP in {folder}")
    return report


def read_words(original, fit):
    with np.load(original, allow_pickle=False) as src, np.load(fit, allow_pickle=False) as refit:
        require(set(src.files) == set(refit.files), "Changed factorization schema")
        for key in src.files:
            a, b = src[key], refit[key]
            require(a.shape == b.shape and a.dtype == b.dtype, f"Changed {key} representation")
            require(np.all(np.isfinite(b)), f"Non-finite {key}")
            if key not in ('W', 'H2_I'):
                require(np.array_equal(a, b), f"Changed {key}")
        return refit['angle_words']


def check_panel(report, gates, width=405):
    require(report['status'] == 'PASS' and report['verified_shots'] == 78016,
            "Incomplete chemistry verification")
    require(report['toffoli_count'] == gates and report['num_qubits'] == width,
            "Unexpected chemistry cost")
    metrics = report['metrics']
    require(metrics['gap_in_domain'] and all(0 <= metrics[key] <= 0.0199960001
            for key in ('error_1', 'error_2')), "Fit lost its accuracy margin")
    require(0 < report['score'] < 242175000, "Chemistry score regression")


def rebuild(src, fit, output, members):
    with ZipFile(src) as original, ZipFile(output, 'x', ZIP_DEFLATED, compresslevel=3) as dst:
        for name in sorted(members):
            info = ZipInfo(name, (2027, 1, 2, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            with (fit.open('rb') if name == NPZ else original.open(name)) as f:
                with dst.open(info, 'w') as w:
                    shutil.copyfileobj(f, w, 1 << 22)
    verify_members(output, members)


def build_loader_refit(base, previous, out):
    """Keep published non-chemistry checks separate from fresh measurements."""
    base, previous, out = map(Path, (base, previous, out))
    require(sha(Path(verify.__file__)) == VERIFIER, "Chemistry verifier changed")
    require(not (out / 'submission.zip').exists(), "Choose an unused output directory")
    source = snapshot(base, {V40_REPORT})
    old = snapshot(previous, FIT_REPORTS)
    for name, digest in CREDITS.items():
        require(sha(base / name) == digest, f"Upstream {name} changed")
    for key, member, shots in [('inverse', 'invsqrt.kmb', 200540928), ('dqi', 'dqi.kmb', 102400)]:
        result = source['tasks'][key]
        require(result['circuit_sha256'] == source['members'][member] and
                result['status'] == 'PASS' and result['verified_shots'] == shots,
                f"Incomplete published check for {key}")
    for check in [source['tasks']['dqi'], *source['decoder_samples']]:
        require(check['value_errors'] == check['phase_errors'] == 0, "Published errors")
    members = {**source['members'], NPZ: old['members'][NPZ]}
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        fit = work / 'refit.npz'
        with ZipFile(base / 'submission.zip') as src, ZipFile(previous / 'submission.zip') as prev:
            for name in source['members']:
                if name.startswith('dfthcsos/'):
                    src.extract(name, work)
            fit.write_bytes(prev.read(NPZ))
        require(sha(fit) == members[NPZ], "Missing or corrupted refit")
        words = read_words(work / NPZ, fit)
        chem = work / 'dfthcsos'
        loaders = check_loaders(chem, words)
        require(sum(item['toffolis'] for item in loaders) == 3169, "Unexpected loader cost")
        reports = {}
        with threadpool_limits(limits=1):
            for salt in ('', 'second-panel'):
                report = verify.verify(chem, factorization=fit, salt=salt)
                check_panel(report, 12760)
                reports[salt or 'default'] = report
        archive = work / 'submission.zip'
        rebuild(base / 'submission.zip', fit, archive, members)
        record = dict(archive=sha(archive), source=source['archive'], members=members,
                      chemistry=reports, published=source['tasks'], loaders=loaders)
        for name in CREDITS:
            shutil.copyfile(base / name, out / name)
        (out / 'NOTICE').write_bytes(NOTICE.encode() + (base / 'NOTICE').read_bytes())
        for folder, target in [(previous, 'credits'), (base, 'carry_credits')]:
            if (folder / 'credits').is_dir():
                shutil.copytree(folder / 'credits', out / target, dirs_exist_ok=True)
        (out / 'verification.json').write_text(json.dumps(record, indent=2), encoding='utf8')
        archive.rename(out / 'submission.zip')
        return record


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('carry', 'accuracy', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(build_loader_refit(args.carry, args.accuracy, args.output)['archive'])
