"""Source-build capability checks; no installed native library is required."""
from pathlib import Path
import json
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not shutil.which('cmake') or not (ROOT / 'cmake/CheckIFXCBLAS.cmake').exists(),
    reason='requires source build helpers and CMake',
)


@pytest.mark.parametrize('enabled,provider,products,requested,want_blas,success', [
    ('ON', 'OpenBLAS', 'energy;gradient;hessian', 'AUTO', 'ON', True),
    ('ON', 'MKL', 'energy;gradient;hessian', 'MKL', 'ON', True),
    ('ON', 'MKL', 'energy;gradient;hessian', 'OpenBLAS', 'ON', False),
    ('OFF', 'scalar', 'energy;gradient;hessian', 'AUTO', 'ON', False),
    ('OFF', 'scalar', 'energy;gradient;hessian', 'AUTO', 'OFF', True),
    ('ON', 'OpenBLAS', 'hessian', 'AUTO', 'ON', False),
    ('ON', 'OpenBLAS', 'energy;gradient;hessian', 'AUTO', 'OFF', False),
    ('', '', '', 'AUTO', 'ON', False),
])
def test_installed_ifxc_capabilities(tmp_path, enabled, provider, products, requested, want_blas, success):
    (tmp_path / 'CMakeLists.txt').write_text('''
cmake_minimum_required(VERSION 3.22)
project(capabilities NONE)
add_library(ifxc INTERFACE)
set_target_properties(ifxc PROPERTIES IFXC_MODEL_BLAS_ENABLED "${ENABLED}"
 IFXC_BLAS_PROVIDER "${PROVIDER}" IFXC_BLAS_INTEGER_BYTES 4
 IFXC_MODEL_BLAS_PRODUCTS "${PRODUCTS}")
include("${HELPER}")
ifdft_check_ifxc_blas()
''')
    result = subprocess.run([
        'cmake', '-S', str(tmp_path), '-B', str(tmp_path / 'build'),
        '-DHELPER=' + str(ROOT / 'cmake/CheckIFXCBLAS.cmake'),
        '-DENABLED=' + enabled, '-DPROVIDER=' + provider, '-DPRODUCTS=' + products,
        '-DIFXC_BLAS_VENDOR=' + requested, '-DIFXC_MODEL_BLAS=' + want_blas,
    ], capture_output=True, text=True)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    if success:
        metadata = json.loads((tmp_path / 'build/ifdft-build.json').read_text())
        assert metadata['ao_blas'] == (provider if want_blas == 'ON' else 'PySCF')


def test_release_wheel_rejects_scalar_configuration(tmp_path):
    result = subprocess.run([
        'cmake', '-S', str(ROOT), '-B', str(tmp_path / 'build'),
        '-DIFDFT_RELEASE_WHEEL=ON', '-DIFXC_MODEL_BLAS=OFF',
        '-DIFXC_BLAS_VENDOR=OpenBLAS',
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Release wheels require' in result.stderr


@pytest.mark.parametrize('library_type,integer_bytes,message', [
    ('STATIC', 4, 'requires a shared libifxc'),
    ('SHARED', 8, 'verified LP64 BLAS'),
])
def test_incompatible_native_library(tmp_path, library_type, integer_bytes, message):
    (tmp_path / 'CMakeLists.txt').write_text('''
cmake_minimum_required(VERSION 3.22)
project(capabilities C)
add_library(ifxc ${LIBRARY_TYPE} IMPORTED)
set_target_properties(ifxc PROPERTIES IFXC_MODEL_BLAS_ENABLED ON
 IFXC_BLAS_PROVIDER OpenBLAS IFXC_BLAS_INTEGER_BYTES "${INTEGER_BYTES}"
 IFXC_MODEL_BLAS_PRODUCTS "energy;gradient;hessian")
include("${HELPER}")
ifdft_check_ifxc_blas()
''')
    result = subprocess.run([
        'cmake', '-S', str(tmp_path), '-B', str(tmp_path / 'build'),
        '-DHELPER=' + str(ROOT / 'cmake/CheckIFXCBLAS.cmake'),
        '-DLIBRARY_TYPE=' + library_type, '-DINTEGER_BYTES=' + str(integer_bytes),
        '-DIFXC_BLAS_VENDOR=AUTO', '-DIFXC_MODEL_BLAS=ON',
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert message in result.stderr
