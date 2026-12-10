"""Check dense BLAS accumulation and preservation of the sparse path."""
import numpy as np
import pytest
from pyscf import lib
from pyscf.dft import numint

from pyscf.ifdft import _ao_contraction as contraction


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('points,nao', [(0, 5), (57, 7), (4096, 67)])
def test_dense_contraction_accumulates(weighted, points, nao):
    rng = np.random.default_rng(8)
    a, b = [np.asfortranarray(rng.normal(size=(points, nao))) for _ in range(2)]
    w = rng.normal(size=points) if weighted else None
    initial = rng.normal(size=(nao, nao))
    expected = initial + np.einsum('gi,g,gj->ij', a,
                                  np.ones(points) if w is None else w, b)
    for threads in (1, 3):
        with lib.with_omp_threads(threads):
            out = initial.copy()
            result = contraction._dot_ao_ao_sparse(a, b, w, 100, None, None, None, out=out)
        assert result is out
        np.testing.assert_allclose(out, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('same_ao', [True, False])
def test_parallel_weighted_contraction_with_hermi_hint(monkeypatch, same_ao):
    # Force the parallel fallback, including a partial block of AO columns.
    monkeypatch.setattr(contraction, '_contract', lambda *args: 0)
    rng = np.random.default_rng(14)
    ao = np.asfortranarray(rng.normal(size=(256, 69)))
    ket = ao.view() if same_ao else np.asfortranarray(rng.normal(size=ao.shape))
    weights = rng.normal(size=len(ao))
    out = rng.normal(size=(69, 69))
    expected = out + ao.T @ (weights[:, None] * ket)
    contraction._dot_ao_ao_sparse(ao, ket, weights, 100, None, None, None,
                                  hermi=1, out=out)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-11)


def test_tau_contraction_uses_all_three_components():
    rng = np.random.default_rng(11)
    a, b = [np.asarray([np.asfortranarray(rng.normal(size=(57, 7))) for _ in range(4)])
            for _ in range(2)]
    # Preserve the F-order layout of each component without flattening it.
    a, b = [np.ascontiguousarray(x.transpose(0, 2, 1)).transpose(0, 2, 1) for x in (a, b)]
    w = rng.normal(size=57)
    expected = np.einsum('kgi,g,kgj->ij', a[1:4], w, b[1:4])
    out = contraction._tau_dot_sparse(a, b, w, 100, None, None, None)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def test_screened_blocks_retain_pyscf_screening():
    rng = np.random.default_rng(12)
    a, b = [np.asfortranarray(rng.normal(size=(112, 4))) for _ in range(2)]
    screen = np.full((2, 2), 101, dtype=np.uint8)
    screen[:, 1] = 0
    pairs = np.ones((2, 2), dtype=np.uint8)
    loc = np.array([0, 2, 4], dtype=np.int32)
    expected = numint._dot_ao_ao_sparse(a, b, None, 100, screen, pairs, loc)
    result = contraction._dot_ao_ao_sparse(a, b, None, 100, screen, pairs, loc)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert not np.allclose(result, a.T @ b)


def test_dense_output_must_not_alias_inputs():
    if contraction._contract is None:
        pytest.skip('requires rebuilt BLAS-enabled bridge')
    a = np.eye(4, order='F')
    with pytest.raises(ValueError, match='separate writable'):
        contraction._dot_ao_ao_sparse(a, a, None, 100, None, None, None, out=a.T)
