import numpy as np
import pytest

from pyscf import gto, ifdft


@pytest.mark.parametrize("method,singlet", [
    (ifdft.RIF, None), (ifdft.RIF, True), (ifdft.RIF, False),
    (ifdft.UIF, None),
])
@pytest.mark.parametrize("batched", [False, True])
def test_ml25_nonsymmetric_response_has_only_exchange_antisymmetric_part(
    method, singlet, batched
):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = method(mol, xc="ML25")
    mf.grids.level = 0  # Numerical regression, not a timing benchmark.
    mf.kernel()
    assert mf.converged
    unrestricted = method is ifdft.UIF
    shape = np.shape(mf.make_rdm1())
    if batched:
        shape = (2, 3) + shape[-2:] if unrestricted else (3,) + shape
    trial = np.random.default_rng(13).normal(size=shape) * .01
    symmetric = .5 * (trial + trial.swapaxes(-1, -2))
    antisymmetric = trial - symmetric
    options = {} if unrestricted else {"singlet": singlet}
    response = mf.gen_response(hermi=0, **options)
    exchange_response = mf.gen_response(hermi=2, **options)

    # A real antisymmetric density has zero local density, gradient and tau.
    # Only exact orbital exchange responds to it. This covers the complete
    # nonlinear feature chain, including PySCF's restricted singlet/triplet adapters.
    np.testing.assert_allclose(
        response(trial), response(symmetric) + exchange_response(antisymmetric),
        atol=2e-11, rtol=2e-11,
    )


def test_if_rks_response_matches_finite_difference():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    mf = ifdft.RIF(mol, xc="ML25")
    mf.grids.level = 1
    mf.conv_tol = 1e-9
    mf.max_cycle = 50
    mf.kernel()
    assert mf.converged

    dm0 = np.asarray(mf.make_rdm1(), dtype=float)
    dm1 = dm0 / np.linalg.norm(dm0)

    vind = mf.gen_response(singlet=None, hermi=1)
    vresp = np.asarray(vind(dm1), dtype=float)

    eps = 1e-2
    v_plus = np.asarray(mf.get_veff(dm=dm0 + eps * dm1), dtype=float)
    v_minus = np.asarray(mf.get_veff(dm=dm0 - eps * dm1), dtype=float)
    fd = (v_plus - v_minus) / (2 * eps)

    assert np.allclose(vresp, fd, rtol=5e-3, atol=5e-3)


def test_if_rks_response_accepts_trial_batches():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    mf = ifdft.RIF(mol, xc="ML25")
    mf.grids.level = 1
    mf.conv_tol = 1e-9
    mf.max_cycle = 50
    mf.kernel()
    assert mf.converged

    dm0 = np.asarray(mf.make_rdm1(), dtype=float)
    rng = np.random.default_rng(61)
    dm1 = rng.normal(size=dm0.shape)
    dm1 = 0.5 * (dm1 + dm1.T)
    dms = np.asarray([dm0 / np.linalg.norm(dm0), dm1 / np.linalg.norm(dm1)])

    vind = mf.gen_response(singlet=None, hermi=1)
    vbatch = np.asarray(vind(dms), dtype=float)
    expected = np.asarray([vind(dms[0]), vind(dms[1])], dtype=float)

    assert vbatch.shape == expected.shape
    assert np.allclose(vbatch, expected, rtol=1e-10, atol=1e-10)


def test_if_uks_response_matches_finite_difference():
    mol = gto.M(atom="Li 0 0 0", basis="sto-3g", spin=1, verbose=0)
    mf = ifdft.UIF(mol, xc="ML25")
    mf.grids.level = 1
    mf.conv_tol = 1e-9
    mf.max_cycle = 50
    mf.kernel()
    assert mf.converged

    # Li's integer-occupation tail is numerically near LAK correlation's hard
    # alpha clipping boundary. Roundoff can move the finite-difference samples
    # to different branches, where they do not test a smooth Hessian. Give
    # virtual orbitals a small occupation while preserving both spin counts.
    # The backend separately checks the boundary regimes against independent
    # high-precision LAK correlation derivatives (tests/test_lakc.c).
    occupations = np.array(mf.mo_occ, copy=True)
    for occ in occupations:
        occupied = occ > 0
        virtual = ~occupied
        occ[virtual] = 1e-3
        occ[occupied] -= 1e-3 * virtual.sum() / occupied.sum()
    dm0 = np.asarray(mf.make_rdm1(mf.mo_coeff, occupations), dtype=float)
    dm1 = dm0 / np.linalg.norm(dm0)

    vind = mf.gen_response(mo_occ=occupations, hermi=1)
    vresp = np.asarray(vind(dm1), dtype=float)

    errors = []
    for eps in (1e-3, 3e-4):
        v_plus = np.asarray(mf.get_veff(dm=dm0 + eps * dm1), dtype=float)
        v_minus = np.asarray(mf.get_veff(dm=dm0 - eps * dm1), dtype=float)
        fd = (v_plus - v_minus) / (2 * eps)
        errors.append(np.max(np.abs(vresp - fd)))
    assert errors[1] < 0.15 * errors[0]
    assert np.allclose(vresp, fd, rtol=1e-7, atol=1e-8)


def test_simultaneous_response_closures_keep_independent_reference_caches():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc="ML25")
    mf.grids.level = 0
    mf.kernel()

    dm0 = np.asarray(mf.make_rdm1(), dtype=float)
    dm1 = dm0 / np.linalg.norm(dm0)
    vind1 = mf.gen_response(hermi=1)
    expected = np.asarray(vind1(dm1))

    # Replace the small NumInt reference state, then create a second closure.
    mf.get_veff(dm=dm0 + 1e-4 * dm1)
    vind2 = mf.gen_response(hermi=1)
    vind2(0.25 * dm1)
    actual = np.asarray(vind1(dm1))

    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-12)
