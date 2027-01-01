"""Build and verify a chemistry refit against pinned Measure Early V5, V6 or V7 archives.

The circuit sources and accompanying Apache 2.0 credits are available from
https://www.kaggle.com/code/atakanaldemir/qcc-measure-early-fix-the-phase-later
Original builder Syed Asad Ali. Credits are carried through alongside the ZIP.
"""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from accuracy_path import fit_path
from dfthcsos import verify
from threadpoolctl import threadpool_limits


RELEASES = {
    "V5": {
        "audit": "bc2cc1c3e09135b86a280466f0d962ef642bc8dbd6650053ffeed4c0ef11ac47",
        "parent": "6c2471a79cadd2b8e78dfb54642b1d43c1dbc0550b51997600e7f9d4b4102a30",
        "dqi-full.json": "fcf639ffdcc1a72796de7addf3b2c74473bf06a0569aec58172dd9a2e06f3655",
        "dqi-alternate-full.json": "8327e9e5195a13b41d2bc62587c857a4b859b9697a8105da55d68044c7e9b1f9",
    },
    "V6": {
        "audit": "95e9b3a87c41fe48da4af2f01738f42eed58dbe4b66b613da237dffc5bf40307",
        "parent": "522817d4e4c1e0f0c9d32cc050bdbc0e5140f9b7f2911b28cf900f5fdd06af32",
        "dqi-full.json": "419f910baa23ffb3e0e5abb45e95c4bd09f7692a7cf78589e50364c08a995f2a",
        "dqi-alternate-full.json": "ea7c83b3df61943757ea3882a9cbf875e00f958433f9df0f1aab093b73ac9ac9",
    },
    "V7": {
        "audit": "8adb13f47f00508786ff1499f93518daf4fbc579450f9b5556d8b85c282f5052",
        "parent": "a1ba8d81aa00652fb32acf620ca540233a304c86ec7a5c9dc4791fbc7236cf6b",
        "dqi-full.json": "352129bf3b7be692ca9671d2926ad6f5c5a6fa24a0e54b0fefe70b28dc1c5105",
        "dqi-alternate-full.json": "13c3c00f602e283936b003220f544beeda5f923eaed40f8da204b063149cd9bb",
    },
}
INVERSE_REPORTS = {
    "invsqrt-full.json": "4774806fe10ac75159ccb4df9c6f8d72468cfc5c7903d8e20b63a414a45f31e9",
    "invsqrt-alternate-full.json": "56ed8a84abfdf12b8404307a94620c0d130e77cf466a8dce97fe8b50401dda1f",
}
NOTICE = (
    "Original circuit builder Syed Asad Ali. Atakan Aldemir's Measure Early {version} "
    "inverse and decoder, Borrun C27 loaders and upstream chemistry weights. "
    "Shreyansh Singh refit the chemistry weights using a sequence of tighter "
    "residual bounds. Circuit files are unchanged from Measure Early {version}.\n"
    "https://www.kaggle.com/code/atakanaldemir/qcc-measure-early-fix-the-phase-later\n"
)


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_checked(path, digest):
    require(sha(path) == digest, f"Digest mismatch for {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_members(path, expected):
    with ZipFile(path) as archive:
        require(len(archive.namelist()) == len(expected) == 18, "Archive length changed")
        require(set(archive.namelist()) == set(expected), "Archive layout changed")
        for name, digest in expected.items():
            with archive.open(name) as member:
                actual = hashlib.file_digest(member, "sha256").hexdigest()
                require(actual == digest, f"Unexpected contents for {name}")


def publish_archive(archive, out, summary):
    """Create the final file in the destination so it inherits its access rules."""
    destination = out / 'submission.zip'
    with archive.open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst, 4194304)
    require(sha(destination) == summary['archive'], "Output archive changed during copy")
    (out/'verification.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


def release_version(base):
    digest = sha(base / 'phase_audit.json')
    for version, release in RELEASES.items():
        if release['audit'] == digest:
            return version
    raise ValueError("Unrecognized Measure Early release")


def check_source(base):
    release = RELEASES[release_version(base)]
    audit = read_checked(base / 'phase_audit.json', release['audit'])
    require(sha(base / 'submission.zip') == audit['sha256'] == release['parent'],
            "Archive differs from the pinned source")
    require(sha(Path(verify.__file__)) == audit['verifier_sha256']['dfthcsos'],
            "Chemistry verifier changed")
    verify_members(base / 'submission.zip', audit["members"])
    checks = {}
    reports = dict(INVERSE_REPORTS)
    for name in ('dqi-full.json', 'dqi-alternate-full.json'):
        reports[name] = release[name]
    for name, digest in reports.items():
        task = name.split('-')[0]
        check = read_checked(base / name, digest)
        require(check['status'] == 'PASS' and
                check['circuit_sha256'] == audit["members"][task + ".kmb"], name)
        if task == 'dqi':
            require(check['verified_shots'] == 102400 and
                    check['value_errors'] == check['phase_errors'] == 0, name)
        else:
            require(check["verified_shots"] == 200540928 and
                    check["worst_error_over_tolerance"] < 1, name)
        checks[name] = check
    return audit, checks


def copy_sources(base, out, audit):
    credits = {p.relative_to(base).as_posix(): sha(p) for p in base.rglob('*')
               if p.is_file() and (p.relative_to(base).as_posix() in
               ('BUNDLE_LICENSE', 'LICENSE', 'NOTICE') or '_credits/' in p.relative_to(base).as_posix())}
    receipt = hashlib.sha256(json.dumps(credits, sort_keys=True).encode()).hexdigest()
    require(receipt == audit['credit_digest'], "Credit files missing or changed")
    for name in list(credits) + ["carry_origin.txt", "phase_origin.txt"]:
        dest = out / 'credits' / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(base / name, dest)
    notice = NOTICE.format(version=release_version(base))
    (out / "NOTICE").write_text(notice + (base / 'NOTICE').read_text(encoding='utf8'),
                                encoding='utf8')


def evaluate_fit(chem, fitted):
    reports = {}
    with threadpool_limits(limits=1):
        for salt in ("", "recheck"):
            record = verify.verify(chem, factorization=fitted, salt=salt)
            metrics = record['metrics']
            require(record['status'] == 'PASS' and record['verified_shots'] == 78016,
                    "Verification failed")
            require(max(metrics['error_1'], metrics['error_2']) <= .0199960001,
                    "Lost accuracy target")
            require(metrics['E_gap'] > verify.E_GAP_FLOOR + 1e-7, "Energy gap too small")
            require(record['score'] < 242896100, "Exceeded chemistry cost budget")
            reports[salt or 'default'] = record
            print("Verified", salt or 'default', record['score'], metrics, flush=True)
    return reports


def build(base, out):
    require(base.resolve() != out.resolve(), "Use a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/'submission.zip').exists(), "Output ZIP already exists")
    audit, records = check_source(base)
    copy_sources(base, out, audit)
    with tempfile.TemporaryDirectory(dir=out) as tmp, ZipFile(base/'submission.zip') as src:
        workspace = Path(tmp)
        chem = workspace/'dfthcsos'
        for name in audit['members']:
            if name.startswith("dfthcsos/"):
                src.extract(name, workspace)
        fitted = fit_path(chem/'submission.npz', workspace)[-1]
        checks = evaluate_fit(chem, fitted)
        expected = dict(audit['members'])
        expected["dfthcsos/submission.npz"] = sha(fitted)
        archive = workspace / 'submission.zip'
        with ZipFile(archive, 'x', ZIP_DEFLATED, compresslevel=3) as dst:
            for name in sorted(expected):
                if name == 'dfthcsos/submission.npz':
                    dst.writestr(name, fitted.read_bytes())
                else:
                    with src.open(name) as reader, dst.open(name, 'w') as writer:
                        shutil.copyfileobj(reader, writer, 4194304)
        verify_members(archive, expected)
        summary = dict(archive=sha(archive), parent=audit["sha256"],
                       version=release_version(base), members=expected,
                       published_checks=records, chemistry=checks)
        publish_archive(archive, out, summary)
    print("Verified 18 files", summary['archive'])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('out', type=Path)
    arguments = parser.parse_args()
    build(arguments.base, arguments.out)
