"""Repair CI OpenBLAS wheels using already installed libraries and notices.

This is only a cibuildwheel release hook. Ordinary pip/CMake builds neither
invoke auditwheel nor bundle a BLAS provider.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile


def inspect_wheel(path: Path, *, repaired: bool = False) -> None:
    from elftools.elf.elffile import ELFFile

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata = [name for name in names if name.endswith('/ifdft-build.json')]
        if len(metadata) != 1:
            raise ValueError('Wheel must contain exactly one ifdft-build.json')
        info = json.loads(archive.read(metadata[0]))
        if info.get('model_blas') != 'OpenBLAS' or info.get('blas_integer_bytes') != 4:
            raise ValueError('Release wheels require verified LP64 OpenBLAS')
        dependencies = set()
        for name in names:
            if '.so' not in Path(name).name:
                continue
            data = archive.read(name)
            if not data.startswith(b'\x7fELF'):
                continue
            elf = ELFFile(io.BytesIO(data))
            for segment in elf.iter_segments():
                if segment.header.p_type == 'PT_DYNAMIC':
                    dependencies.update(tag.needed for tag in segment.iter_tags()
                                        if tag.entry.d_tag == 'DT_NEEDED')
        if any('mkl' in name.lower() for name in [*names, *dependencies]):
            raise ValueError('MKL must not be included in release wheels')
        if not any('openblas' in name.lower() for name in dependencies):
            raise ValueError('Release wheels must link shared OpenBLAS for auditwheel repair')
        if repaired and not any('.libs/' in name and 'openblas' in name.lower() for name in names):
            raise ValueError('auditwheel did not bundle the OpenBLAS runtime')


def add_notices(wheel: Path, license_dir: Path) -> None:
    """Add supplied notices and regenerate wheel RECORD with standard hashes."""
    with zipfile.ZipFile(wheel) as archive:
        # pip uninstalls every path in RECORD. Listing a shared namespace
        # directory here would remove files owned by other distributions.
        contents = {entry.filename: archive.read(entry)
                    for entry in archive.infolist() if not entry.is_dir()}
    record, = [name for name in contents if name.endswith('.dist-info/RECORD')]
    destination = str(Path(record).parent / 'licenses' / 'native-runtime')
    for path in sorted(license_dir.rglob('*')):
        if path.is_file():
            contents[destination + '/' + path.relative_to(license_dir).as_posix()] = path.read_bytes()
    rows = []
    for name, data in sorted(contents.items()):
        if name != record:
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
            rows.append((name, 'sha256=' + digest, str(len(data))))
    rows.append((record, '', ''))
    output = io.StringIO(newline='')
    csv.writer(output, lineterminator='\n').writerows(rows)
    contents[record] = output.getvalue().encode()
    replacement = wheel.with_suffix('.tmp')
    with zipfile.ZipFile(replacement, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    replacement.replace(wheel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--license-dir', type=Path,
                        default=os.environ.get('IFDFT_WHEEL_LICENSE_DIR'))
    args = parser.parse_args()
    if args.license_dir is None or not args.license_dir.is_dir():
        parser.error('Set IFDFT_WHEEL_LICENSE_DIR to notices for OpenBLAS and its bundled runtime dependencies')
    if not any(path.is_file() and 'openblas' in str(path.relative_to(args.license_dir)).lower()
               for path in args.license_dir.rglob('*')):
        parser.error('The notice directory must include a file or directory named for OpenBLAS')
    inspect_wheel(args.wheel)
    args.destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ifdft-wheel-repair-') as directory:
        subprocess.run(['auditwheel', 'repair',
                        '--wheel-dir', directory, str(args.wheel.resolve())], check=True)
        repaired, = Path(directory).glob('*.whl')
        inspect_wheel(repaired, repaired=True)
        add_notices(repaired, args.license_dir)
        destination = args.destination / repaired.name
        if destination.exists():
            raise FileExistsError(destination)
        # The temporary directory may be on a different filesystem.
        import shutil
        shutil.copy2(repaired, destination)


if __name__ == '__main__':
    main()
