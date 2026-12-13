"""Assemble the pinned, credited Apex V10 DQI with the cheaper verified chemistry fit.

The two input ZIPs are public Apache-2.0 Kaggle notebook outputs. This script
does not claim to generate the upstream quantum circuits. It checks every
source member and streams the 1 GB DQI member while creating the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


APEX_SHA = "48ef0aa97df4b7d95383a5d15ed7ac24b50e18035b03097e74cc7bc0a73d1d9a"
CHEM_SHA = "a8af277fc6b2d41f679730f8154a95e2a0ba7c74379858081b93fcc5762298c2"
CHEM_LATEST_SHA = "23b5b1b6e3a822ebbd719ece6d676f0107cc5c56344133e72b8e59e8061421da"
DQI_SHA = "de246c6aac93e971d46258b0a556933ad56beb9ef889d8310aa628b28a2ac470"
INVSQRT_SHA = "316ef8cfe6649921ff1459765ca98537da7a93bd72807747c5616d356411cedf"
MEMBERS = {"invsqrt.kmb", "dqi.kmb", "dfthcsos/submission.npz"} | {
    f"dfthcsos/angle_k_{i}.kmb" for i in range(15)
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def member_hash(archive: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    with archive.open(name) as stream:
        while chunk := stream.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def build(apex_path: Path, chemistry_path: Path, output_path: Path,
          chemistry_digest: str = CHEM_SHA) -> dict:
    if chemistry_digest not in {CHEM_SHA, CHEM_LATEST_SHA}:
        raise ValueError("Unknown chemistry source fingerprint")
    for path, expected in ((apex_path, APEX_SHA), (chemistry_path, chemistry_digest)):
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Wrong source ZIP {path}: {actual}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(".partial.zip")
    with zipfile.ZipFile(apex_path) as apex, zipfile.ZipFile(chemistry_path) as chemistry:
        if set(apex.namelist()) != MEMBERS or set(chemistry.namelist()) != MEMBERS:
            raise ValueError("Source archive member set differs from the 18 required files")
        if member_hash(apex, "dqi.kmb") != DQI_SHA:
            raise ValueError("Unexpected Apex DQI")
        if member_hash(apex, "invsqrt.kmb") != INVSQRT_SHA:
            raise ValueError("Unexpected Apex inverse circuit")
        loader_names = sorted(n for n in MEMBERS if n.endswith(".kmb") and n.startswith("dfthcsos/"))
        for name in loader_names:
            if member_hash(apex, name) != member_hash(chemistry, name):
                raise ValueError(f"Loader changed between sources: {name}")
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as output:
            for name in sorted(MEMBERS):
                source = chemistry if name == "dfthcsos/submission.npz" else apex
                with source.open(name) as src, output.open(name, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, 4 << 20)
    with zipfile.ZipFile(partial) as check:
        if set(check.namelist()) != MEMBERS or check.testzip() is not None:
            raise ValueError("Output ZIP failed member/CRC validation")
    partial.replace(output_path)
    return {
        "archive_sha256": sha256(output_path),
        "bytes": output_path.stat().st_size,
        "members": len(MEMBERS),
        "dqi_sha256": DQI_SHA,
        "invsqrt_sha256": INVSQRT_SHA,
        "chemistry_source_sha256": chemistry_digest,
        "apex_source_sha256": APEX_SHA,
        "sources": {
            "apex": "https://www.kaggle.com/code/kalidenaiarys/vqcc-33-63299-lb-apex-adaptive-invsqrt-dqi",
            "chemistry": "https://www.kaggle.com/code/alexchilton/33-63-lb-which-circuits-survive-private-salt",
            "original_generators": "Syed Asad Ali",
            "dqi_method": "Kaliden Aiarys; upstream Vladislav Lavrentev",
            "chemistry_method": "goodpjw2008 refit or Dennis6886 v15 refit; maoxin123 loaders",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apex", type=Path)
    parser.add_argument("chemistry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.apex, args.chemistry, args.output), indent=2))


if __name__ == "__main__":
    main()
