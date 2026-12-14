"""Build the attributed inverse, chemistry, and DQI circuit hybrid."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def member_pins(manifest):
    return manifest['members']


def build(sources, output, manifest):
    """Stream pinned members into a deterministic, checked ZIP."""
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix('.partial')
    pins = member_pins(manifest)
    try:
        for label, path in sources.items():
            expected = manifest['sources'][label].get('archive_sha256')
            if expected and sha256(path) != expected:
                raise ValueError(f'Source archive digest changed: {label}')
        from contextlib import ExitStack

        with ExitStack() as stack:
            readers = {label: stack.enter_context(zipfile.ZipFile(path)) for label, path in sources.items()}
            with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                for name, expected in sorted(pins.items()):
                    label = manifest['overrides'].get(name, 'base')
                    source = readers[label]
                    if source.namelist().count(name) != 1:
                        raise ValueError(f'Expected one {name} in {label}')
                    info = zipfile.ZipInfo(name)
                    info.compress_type = zipfile.ZIP_DEFLATED
                    digest = hashlib.sha256()
                    with source.open(name) as old, archive.open(info, 'w', force_zip64=True) as new:
                        while block := old.read(4 << 20):
                            digest.update(block)
                            new.write(block)
                    if digest.hexdigest() != expected:
                        raise ValueError(f'Member digest changed: {name}')
        with zipfile.ZipFile(partial) as archive:
            if len(archive.namelist()) != 18 or set(archive.namelist()) != pins.keys() or archive.testzip():
                raise ValueError('The resulting archive failed integrity checks')
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return {'archive_sha256': sha256(output), 'members': pins, 'bytes': output.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'decoder', 'chemistry', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name('silver_hybrid_manifest.json').read_text(encoding='utf-8'))
    sources = {name: getattr(args, name) for name in ('base', 'decoder', 'chemistry')}
    print(json.dumps(build(sources, args.output, manifest), indent=2))


if __name__ == '__main__':
    main()
