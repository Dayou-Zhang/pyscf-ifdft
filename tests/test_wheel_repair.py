"""Release artifacts retain verifiable RECORD entries and provider metadata."""
import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest


@pytest.fixture
def repair():
    path = Path(__file__).resolve().parents[1] / 'tools/repair_wheel.py'
    if not path.exists():
        pytest.skip('requires source wheel-repair helper')
    spec = importlib.util.spec_from_file_location('ifdft_wheel_repair', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notices_preserve_contents_and_update_record(tmp_path, repair):
    wheel = tmp_path / 'fixture.whl'
    notices = tmp_path / 'notices'
    notices.mkdir()
    (notices / 'OpenBLAS.txt').write_text('fixture notice')
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('pyscf/', b'')
        archive.writestr('pyscf/lib/', b'')
        archive.writestr('pyscf/lib/fixture.so', b'unchanged native contents')
        archive.writestr('fixture.dist-info/RECORD', '')
    repair.add_notices(wheel, notices)
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read('pyscf/lib/fixture.so') == b'unchanged native contents'
        assert archive.read('fixture.dist-info/licenses/native-runtime/OpenBLAS.txt') == b'fixture notice'
        rows = list(csv.reader(io.StringIO(archive.read('fixture.dist-info/RECORD').decode())))
        assert len(rows) == 3
        for name, digest, size in rows:
            if digest:
                data = archive.read(name)
                assert digest == 'sha256=' + base64.urlsafe_b64encode(
                    hashlib.sha256(data).digest()).rstrip(b'=').decode()
                assert int(size) == len(data)


@pytest.mark.parametrize('provider,integer_bytes', [('MKL', 4), ('scalar', 0), ('OpenBLAS', 8)])
def test_release_rejects_incompatible_provider(tmp_path, repair, provider, integer_bytes):
    pytest.importorskip('elftools')
    wheel = tmp_path / 'fixture.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('pyscf/lib/ifdft-build.json', json.dumps(
            dict(model_blas=provider, blas_integer_bytes=integer_bytes)))
    with pytest.raises(ValueError, match='verified LP64 OpenBLAS'):
        repair.inspect_wheel(wheel)
