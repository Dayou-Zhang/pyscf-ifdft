"""External-stability regressions at fixed orbitals, not timing benchmarks."""

import numpy as np
import pytest
from scipy.linalg import expm

from pyscf import gto, ifdft
from pyscf.scf import stability


@pytest.fixture(params=["ML25", "ML26", "MLX26", "MoE26"])
def closed_shell(request):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc=request.param)
    # Small numerical-test grids; every comparison uses these same grids.
    mf.grids.level = mf.nlcgrids.level = 0
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    return mf


def _unrestricted_reference(mf):
    uif = ifdft.UIF(mf.mol, xc=mf.xc)
    uif.grids, uif.nlcgrids = mf.grids, mf.nlcgrids
    uif.mo_coeff = np.asarray([mf.mo_coeff, mf.mo_coeff])
    uif.mo_occ = np.asarray([mf.mo_occ / 2, mf.mo_occ / 2])
    return uif


@pytest.mark.parametrize("singlet", [False, True], ids=["triplet", "singlet"])
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batch"])
def test_restricted_spin_response_matches_unrestricted(closed_shell, singlet, batched):
    mf = closed_shell
    uif = _unrestricted_reference(mf)
    nao = mf.mol.nao_nr()
    trials = np.random.default_rng(103).normal(size=(3, nao, nao)) * .01
    trials += trials.swapaxes(-1, -2)
    if not batched:
        trials = trials[0]
    spin_trials = np.asarray([trials / 2, trials / 2 if singlet else -trials / 2])

    expected = uif.gen_response(hermi=1)(spin_trials)
    actual = mf.gen_response(singlet=singlet, hermi=1)(trials)
    np.testing.assert_allclose(actual, expected[0], rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(expected[1], expected[0] if singlet else -expected[0],
                               rtol=2e-9, atol=2e-10)


def _external_hessians(mf):
    complex_hop, diagonal, spin_hop, _ = stability._gen_hop_rhf_external(mf)
    basis = np.eye(diagonal.size)
    return tuple(np.column_stack([hop(x) for x in basis])
                 for hop in (complex_hop, spin_hop))


def test_external_spin_hessian_matches_orbital_gradient_difference(closed_shell):
    mf = closed_shell
    uif = _unrestricted_reference(mf)
    occupied = np.flatnonzero(mf.mo_occ > 0)
    virtual = np.flatnonzero(mf.mo_occ == 0)
    nrotations = len(occupied) * len(virtual)
    assert nrotations == 8
    _, _, hop, _ = stability._gen_hop_rhf_external(mf)
    basis = np.eye(nrotations)
    # PySCF's external spin operator is one quarter of the energy Hessian
    # for equal-and-opposite alpha/beta orbital rotation parameters.
    hessian = np.column_stack([4 * hop(x) for x in basis])
    np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=1e-8)

    def orbital_gradient(displacement):
        generator = np.zeros((mf.mo_occ.size, mf.mo_occ.size))
        generator[np.ix_(virtual, occupied)] = displacement.reshape(
            len(virtual), len(occupied))
        generator -= generator.T
        rotated = np.asarray([mf.mo_coeff @ expm(generator),
                              mf.mo_coeff @ expm(-generator)])
        dm = uif.make_rdm1(rotated, uif.mo_occ)
        fock = uif.get_hcore() + uif.get_veff(dm=dm)
        grad_alpha, grad_beta = uif.get_grad(rotated, uif.mo_occ, fock).reshape(2, -1)
        return 2 * (grad_alpha - grad_beta)

    for step in (1e-5, 5e-6):
        finite_difference = np.column_stack([
            (orbital_gradient(step * x) - orbital_gradient(-step * x)) / (2 * step)
            for x in basis
        ])
        np.testing.assert_allclose(hessian, finite_difference, rtol=2e-5, atol=2e-6,
                                   err_msg=f"{mf.xc}, orbital step={step}")


def test_external_stability_preserved_by_response_optimizations(closed_shell):
    mf = closed_shell
    coefficients, occupations = mf.mo_coeff.copy(), mf.mo_occ.copy()
    evaluator = mf._numint.ifxc
    variants = [(False, False), (True, False)]
    if mf.xc == "ML26":
        variants += [(False, True), (True, True)]
    results = []
    for cached, native in variants:
        mf.if_quadrature_cache = "auto" if cached else "off"
        evaluator._cache_semilocal_response = cached
        if mf.xc == "ML26":
            evaluator._cache_vv10_response = cached
            evaluator._native_r35 = evaluator._native_vv10 = native
            evaluator._compact_spin_replay = native
            evaluator._nonlocal_cache = None
        mf._numint._if_reference_state = None
        hessians = _external_hessians(mf)
        mo_i, mo_e, stable_i, stable_e = mf.stability(
            internal=False, external=True, return_status=True)
        assert mo_i is None and stable_i is None
        assert isinstance(stable_e, (bool, np.bool_))
        assert np.shape(mo_e) == (2,) + coefficients.shape
        assert np.all(np.isfinite(mo_e))
        # No SCF rerun, required verdict, or unstable-root fixture: compare
        # implementations at exactly the same orbitals and occupations.
        np.testing.assert_allclose(mf.mo_coeff, coefficients, rtol=0, atol=0)
        np.testing.assert_allclose(mf.mo_occ, occupations, rtol=0, atol=0)
        results.append((hessians, stable_e))

    reference_hessians, reference_status = results[0]
    for hessians, status in results[1:]:
        for actual, expected in zip(hessians, reference_hessians):
            np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-9)
        assert status == reference_status
