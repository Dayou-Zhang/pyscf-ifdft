"""Check seeded stability against complete small orbital Hessians."""

from types import SimpleNamespace
import sys

import numpy as np
import pytest
from pyscf import gto, ifdft, lib
from pyscf.soscf import newton_ah
from pyscf.ifdft import _stability


@pytest.mark.parametrize('method', [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize('xc', ['ML25', 'ML26'])
@pytest.mark.parametrize('nroots', [1, 3])
def test_seeded_internal_stability_matches_full_hessian(method, xc, nroots, monkeypatch):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = method(mol, xc=xc)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.conv_tol = 1e-11
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    builder = newton_ah.gen_g_hop_uhf if method is ifdft.UIF else newton_ah.gen_g_hop_rhf
    gradient, hop, _ = builder(mf, mf.mo_coeff, mf.mo_occ)
    matrix = np.column_stack([2 * hop(x).real for x in np.eye(gradient.size)])
    expected = np.linalg.eigvalsh(matrix)[:nroots]
    measured = []

    def solve(*args, **kwargs):
        result = lib.davidson(*args, **kwargs)
        measured.append(np.atleast_1d(result[0]))
        return result

    def solve_block(*args, **kwargs):
        result = lib.davidson1(*args, **kwargs)
        measured.append(np.atleast_1d(result[1]))
        return result

    monkeypatch.setattr(_stability, 'lib', SimpleNamespace(davidson=solve, davidson1=solve_block))
    coefficients = np.array(mf.mo_coeff, copy=True)
    orbitals, external, stable, external_status = mf.stability(
        return_status=True, nroots=nroots, tol=1e-9)
    assert measured
    np.testing.assert_allclose(measured[-1], expected, rtol=1e-7, atol=1e-8)
    assert stable == (expected[0] >= -1e-5)
    assert external is None and external_status is None
    assert np.shape(orbitals) == np.shape(mf.mo_coeff)
    np.testing.assert_allclose(mf.mo_coeff, coefficients, rtol=0, atol=0)


def test_stationary_reference_does_not_confine_search_to_low_gap_rotations(monkeypatch):
    # The unstable root lies outside the selected coordinate seeds. A zero
    # orbital gradient must not permit convergence in only that subspace.
    n = 12
    eigenvalues = np.linspace(.2, 2, n)
    eigenvalues[-1] = -.4
    mf = SimpleNamespace(mol=SimpleNamespace(symmetry=False), verbose=0, stdout=sys.stdout,
                         mo_coeff=np.eye(n+1), mo_occ=np.r_[2, np.zeros(n)])
    monkeypatch.setattr(_stability, 'newton_ah', SimpleNamespace(
        gen_g_hop_rhf=lambda *args: (np.zeros(n), lambda x: .5*eigenvalues*x,
                                   np.arange(1, n+1, dtype=float))))
    orbitals, _, stable, _ = _stability.stability(mf, return_status=True, tol=1e-10)
    assert not stable
    assert not np.allclose(orbitals, mf.mo_coeff, rtol=1e-12, atol=1e-12)


def test_initial_subspace_is_deterministic_and_respects_symmetry():
    diagonal = np.array([2., 0., 1., 0., 3.])
    gradient = np.zeros(5)
    first = _stability._initial_subspace(gradient, diagonal, 1, True)
    second = _stability._initial_subspace(gradient, diagonal, 1, True)
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(first)[:, [1, 3]], 0, rtol=0, atol=1e-12)
    assert not np.allclose(np.asarray(first)[:, 4], 0, rtol=0, atol=1e-12)
