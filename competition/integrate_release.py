"""Attach a verified public circuit release to the existing chemistry fit.

The parent manifest pins the measured two-panel chemistry results. All
unmodified members must match the parent before we carry over those checks.
"""
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

from build_accuracy import read_checked, require, sha, publish_archive
from build_loader_refit import CREDITS, NPZ, check_panel, rebuild, snapshot


PARENTS = {
    'df28ee1455b41242634738690e38bf847e0707ff5cf951cb3c84f15e3f026b0d',
    '7431e2cfa2f22ca511f6d7603ec80d45395215f65fcaab0dc6b347aeb1bd185e',
}
PUBLIC_AUDIT = 'cab0f75d1517487deff6fc467b2da8b583297aa5242ac1e4b02b250808766096'
PUBLIC_MODS = 'a76678307be995db81ac1179df40efddb915febea2a68a0b3ca29e48a19f9ad1'
RELEASE_NOTE = (
    'Original builder Syed Asad Ali. Shreyansh Singh combined the January 2 '
    'FeMoCo refit with the released circuit from varianceofx V2. The 17 '
    'binaries are unchanged from that release. See MODIFICATIONS.txt.\n'
)


def compare_release(parent, public):
    """Compare scores only for the same 17 other archive members."""
    before = parent['members']
    after = {**public['members'], NPZ: before[NPZ]}
    require(len(before) == len(after) == 18 and before.keys() == after.keys(),
            "Unexpected member layout")
    require([k for k in after if before[k] != after[k]] == ['dqi.kmb'],
            "The release changed additional circuits or duplicates the parent")
    require(public['tasks']['inverse'] == parent['published']['inverse'],
            "Published inverse checks disagree")
    old = parent['published']['dqi']
    new = public['tasks']['dqi']
    require(public['eligible'] and new['circuit_sha256'] == after['dqi.kmb'],
            "Release hash mismatch or ineligible source")
    require(new['status'] == 'PASS' and new['verified_shots'] == 102400
            and new['phase_errors'] == new['value_errors'] == 0, "Incomplete published check")
    require(0 < new['score'] < old['score'], "No projected gain")
    require(set(parent['chemistry']) == {'default', 'second-panel'}, "Missing chemistry panel")
    for result in parent['chemistry'].values():
        check_panel(result, 12760)
    return after


def integrate(parent_dir, public_dir, output):
    parent_dir, public_dir, output = map(Path, (parent_dir, public_dir, output))
    parent = snapshot(parent_dir, PARENTS)
    public = read_checked(public_dir / 'verification523.json', PUBLIC_AUDIT)
    require(sha(public_dir / 'submission.zip') == public['archive'], "Release archive changed")
    for name, digest in {**CREDITS, 'MODIFICATIONS.txt': PUBLIC_MODS}.items():
        require(sha(public_dir / name) == digest, f"Changed upstream {name}")
    members = compare_release(parent, public)
    require(not (output / 'submission.zip').exists(), "Choose a new output folder")
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        fit = work / 'refit.npz'
        with ZipFile(parent_dir / 'submission.zip') as archive:
            fit.write_bytes(archive.read(NPZ))
        require(sha(fit) == members[NPZ], "Changed fit")
        candidate = work / 'submission.zip'
        rebuild(public_dir / 'submission.zip', fit, candidate, members)
        for name in (*CREDITS, 'MODIFICATIONS.txt'):
            shutil.copyfile(public_dir / name, output / name)
        (output / 'NOTICE').write_bytes(RELEASE_NOTE.encode() + (parent_dir / 'NOTICE').read_bytes())
        for name in ('credits', 'carry_credits'):
            if (parent_dir / name).is_dir():
                shutil.copytree(parent_dir / name, output / name, dirs_exist_ok=True)
        estimate = public['estimate'] * (public['tasks']['chemistry']['score']
                                        / parent['chemistry']['default']['score']) ** (1 / 3)
        report = dict(archive=sha(candidate), parent=parent['archive'], source=public['archive'],
                      members=members, chemistry=parent['chemistry'], loaders=parent['loaders'],
                      published=public['tasks'], estimate=estimate)
        publish_archive(candidate, output, report)
        return report


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'public', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(integrate(args.parent, args.public, args.output)['archive'])
