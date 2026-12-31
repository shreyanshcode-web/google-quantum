"""Rebuild the uploaded archive from the exact local parent, preserving weights."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import kickmix as km

from fused_sign import fused_sign, require


PARENT_ZIP = "9cf00f666fbd79ad93b1213c57c424b48b3621bbeedefe7da16e2f2b7b22a61e"
INVERSE = "a25f9d1ef2b3e118f4e674bc3964ba9e1927dbc8464b62a543a1c509d7196d44"
UPLOADED = "0dbdd587de87fc592a083cb25439a7807358cc74b90c6b6394b3e36aaf3cb47a"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def members(archive):
    require(len(archive.namelist()) == len(set(archive.namelist())) == 18, "bad portfolio")
    result = {}
    for name in archive.namelist():
        with archive.open(name) as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def rebuild(parent, output):
    require(digest(parent) == PARENT_ZIP, "use the local archive of submission 60726789")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, ZipFile(parent) as src:
        checks = members(src)
        inverse = Path(tmp) / "invsqrt.kmb"
        inverse.write_bytes(src.read(inverse.name))
        updated = fused_sign(str(km.Circuit.from_file(str(inverse))).splitlines())
        km.Circuit("\n".join(updated) + "\n").to_file(str(inverse), format="kmb")
        require(digest(inverse) == INVERSE, "unexpected compiled binary")
        checks[inverse.name] = INVERSE
        archive = Path(tmp) / "rebuilt.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as dst:
            for name in sorted(checks):
                # Match the Windows ZIP metadata of the uploaded archive.
                entry = ZipInfo(name)
                entry.create_system = 0
                entry.external_attr = 0o600 << 16
                entry.compress_type = ZIP_DEFLATED
                if hasattr(entry, "compress_level"):
                    entry.compress_level = 1
                else:
                    entry._compresslevel = 1
                if name == inverse.name:
                    entry.date_time = (2026, 12, 31, 18, 57, 34)
                    entry.external_attr = 0o100666 << 16
                    source = inverse.open("rb")
                    block = 8192
                else:
                    source = src.open(name)
                    block = 4194304
                with source, dst.open(entry, "w") as target:
                    shutil.copyfileobj(source, target, block)
        with ZipFile(archive) as result:
            require(members(result) == checks, "member digest mismatch")
        # Never overwrite the source archive or an existing build.
        with archive.open("rb") as source, output.open("xb") as target:
            shutil.copyfileobj(source, target, 4194304)
    sha = digest(output)
    print("All 18 members matched. Archive SHA-256", sha)
    if sha != UPLOADED:
        print("Archive encoding differs from the uploaded ZIP. Check the compression library.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild(args.parent, args.output)
