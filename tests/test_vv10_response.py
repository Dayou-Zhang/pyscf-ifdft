"""Independent checks of the VV10 Hessian, including its grid chain rule."""

import ctypes
import numpy as np
import pytest
from pyscf import lib
from pyscf.ifdft._vv10_response import VV10Response, _call
from pyscf.ifdft.functionals.ml26 import _vv10_energy_and_potential


def reference_fields(rho, xyz, weights):
    """PySCF reference preparation, independent of the new native preparation."""
    keep = rho[0] >= 1e-8
    r = np.ascontiguousarray(rho[0, keep])
    grad = np.ascontiguousarray(rho[1:4, keep])
    xyz, weights = np.ascontiguousarray(xyz[keep]), np.ascontiguousarray(weights[keep])
    n = len(r)
    gamma = np.sum(grad**2, axis=0)
    kfac = 5.9*1.5*np.pi*(9*np.pi)**(-1/6)
    omega = np.sqrt(.0093*gamma**2/r**4 + 4*np.pi/3*r)
    kappa = kfac*r**(1/6)
    uwabce, deriv = np.zeros((6, n)), np.zeros((5, n))
    if n:
        _call('VXC_vv10nlc_hessian_eval_UWABCE',
              [*uwabce, xyz, weights, r, omega, kappa], ctypes.c_int(n))
        _call('VXC_vv10nlc_hessian_eval_omega_derivative',
              [*deriv, r, gamma], ctypes.c_double(.0093), ctypes.c_int(n))
    return dict(keep=keep, r=r, grad=grad, xyz=xyz, weights=weights,
                omega=omega, kappa=kappa, uwabc=uwabce[:5].copy(),
                omega_deriv=deriv, dk=kfac/6*r**(-5/6), d2k=-5*kfac/36*r**(-11/6),
                f_gamma=r*deriv[1]*uwabce[1], factor=1.)


def sample_grid(n):
    rng = np.random.default_rng(917+n)
    rho = np.empty((4, n))
    rho[0] = np.geomspace(1e-8, 2., n)
    rho[1:] = rho[0]*rng.normal(size=(3, n))*.3
    rho[1:, ::3] = 0
    xyz = rng.normal(size=(n, 3))
    if n > 1:
        xyz[1] = xyz[0]  # Coincident distinct points are not diagonal pairs.
    weights = rng.uniform(-.1, .2, n)
    weights[::5] = 0
    return rho, xyz, weights


def response_fields(ref, trial, *, native=True, algorithm='legacy', memory=100):
    operator = object.__new__(VV10Response)
    operator._native, operator.algorithm = native, algorithm
    operator.stats = {}
    return operator._direction_fields(ref, trial, memory)


@pytest.mark.parametrize('algorithm', ['legacy', 'batched'])
def test_vv10_isolated_potential_finite_difference(algorithm):
    rho, xyz, weights = sample_grid(17)
    # Keep both finite differences strictly within the same active set.
    rho[0] = np.geomspace(.02, 2., 17)
    ref = reference_fields(rho, xyz, weights)
    direction = np.random.default_rng(819).normal(size=(2, 4, 17))*.002
    analytic = response_fields(ref, direction, algorithm=algorithm)
    for step in (2e-3, 1e-3, 5e-4):
        finite = []
        for d in direction:
            vp = _vv10_energy_and_potential(rho+step*d, xyz, weights)[1]
            vm = _vv10_energy_and_potential(rho-step*d, xyz, weights)[1]
            finite.append(weights*(vp-vm)/(2*step))
        np.testing.assert_allclose(analytic, finite, rtol=3e-6, atol=3e-8)
    # Weighting is essential: unweighted grid potentials are not self-adjoint.
    lhs = np.sum(direction[0]*analytic[1])
    rhs = np.sum(direction[1]*analytic[0])
    np.testing.assert_allclose(lhs, rhs, rtol=2e-11, atol=1e-12)


@pytest.mark.parametrize('n', [0, 1, 17, 255, 256, 257, 513])
@pytest.mark.parametrize('memory', [0, 100])
def test_vv10_pair_response_oracle_and_batching(n, memory):
    rho, xyz, weights = sample_grid(n)
    if n == 1:
        weights[:] = .17  # Exercise a nonzero self-pair.
    ref = reference_fields(rho, xyz, weights)
    trial = np.random.default_rng(25).normal(size=(8, 4, n))*rho[0]*.01
    expected = response_fields(ref, trial, native=False)
    for count in (1, 2, 4, 8):
        actual = response_fields(ref, trial[:count], algorithm='batched', memory=memory)
        np.testing.assert_allclose(actual, expected[:count], rtol=2e-11, atol=1e-10)
    if n:
        combined = response_fields(ref, trial[:1]-2*trial[1:2], algorithm='batched', memory=memory)
        np.testing.assert_allclose(combined, expected[:1]-2*expected[1:2], rtol=2e-11, atol=1e-10)


def test_vv10_pair_response_threaded_and_repeatable():
    rho, xyz, weights = sample_grid(513)
    ref = reference_fields(rho, xyz, weights)
    trial = np.random.default_rng(57).normal(size=(4, 4, 513))*rho[0]*.01
    original = lib.num_threads()
    try:
        lib.num_threads(1)
        expected = response_fields(ref, trial, algorithm='batched')
        lib.num_threads(3)
        actual = response_fields(ref, trial, algorithm='batched')
        repeated = response_fields(ref, trial, algorithm='batched')
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-10)
        np.testing.assert_allclose(actual, repeated, rtol=2e-12, atol=2e-12)
    finally:
        lib.num_threads(original)


def test_vv10_threshold_and_bounded_pair_batches():
    from pyscf.ifdft._native_ml26 import vv10_prepare, vv10_hessian
    rho, xyz, weights = sample_grid(257)
    rho[0, :4] = [0, np.nextafter(1e-8, 0), 1e-8, np.nextafter(1e-8, 1)]
    ref = reference_fields(rho, xyz, weights)
    np.testing.assert_array_equal(ref['keep'][:4], [False, False, True, True])
    trial = np.random.default_rng(39).normal(size=(8, 4, 257))*rho[0]*.01
    expected = response_fields(ref, trial, native=False)
    actual = response_fields(ref, trial, algorithm='batched')
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-10)
    np.testing.assert_allclose(actual[..., :2], 0, rtol=0, atol=1e-12)
    ref.update(vv10_prepare(ref))
    rt = np.ascontiguousarray(trial[:, 0, ref['keep']])
    gt = np.ascontiguousarray(2*np.einsum('dg,tdg->tg', ref['grad'], trial[:, 1:4, ref['keep']]))
    memory = .02
    stats = {}
    split = vv10_hessian(ref, rt, gt, max_memory=memory, stats=stats)
    full = vv10_hessian(ref, rt, gt, max_memory=100)
    np.testing.assert_allclose(split, full, rtol=2e-11, atol=1e-10)
    assert stats['pair_scratch_bytes'] <= memory*1e6
    stats = {}
    streamed = vv10_hessian(ref, rt, gt, max_memory=0, stats=stats)
    np.testing.assert_allclose(streamed, full, rtol=2e-11, atol=1e-10)
    assert stats['pair_scratch_bytes'] == 0


@pytest.fixture(params=[False, True])
def molecular_reference(request):
    from pyscf import gto, ifdft
    spin = int(request.param)
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', charge=spin, spin=spin, verbose=0)
    mf = (ifdft.UIF if spin else ifdft.RIF)(mol, xc='ML26')
    mf.grids.level = mf.nlcgrids.level = 0  # Numerical checks, never timing evidence.
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('memory', [0, 100])
def test_vv10_only_projected_response_and_reference_lifetime(molecular_reference, memory):
    mf = molecular_reference
    cs = mf.mo_coeff if np.ndim(mf.mo_occ) == 2 else [mf.mo_coeff]
    os = mf.mo_occ if np.ndim(mf.mo_occ) == 2 else [mf.mo_occ]
    # Freeze one occupied orbital in alpha/the restricted channel only.
    co = tuple(c[:, o > 0][:, int(s == 0):] for s, (c, o) in enumerate(zip(cs, os)))
    cv = tuple(c[:, o == 0] for c, o in zip(cs, os))
    rng = np.random.default_rng(983)
    xs = tuple(rng.normal(size=(3, v.shape[1], c.shape[1]))*.01 for c, v in zip(co, cv))
    ys = tuple(rng.normal(size=x.shape)*.01 for x in xs)
    dms = sum((v @ x) @ c.T+c @ (v @ y).transpose(0, 2, 1)
              for c, v, x, y in zip(co, cv, xs, ys))
    oracle = VV10Response(mf._numint, mf.mol, mf.nlcgrids, mf.make_rdm1(), 100, native=False)
    expected = oracle.apply(dms)
    op = VV10Response(mf._numint, mf.mol, mf.nlcgrids, mf.make_rdm1(), memory)
    for _ in range(2):
        values = op.apply_orbitals(co, cv, xs, ys)
        for c, v, actual in zip(co, cv, values):
            np.testing.assert_allclose(actual, v.T @ expected @ c, atol=1e-10, rtol=2e-11)
    assert op.stats['retained_bytes'] <= memory*1e6
    mf.nlcgrids.coords[0, 0] += 1e-7
    with pytest.raises(RuntimeError, match='reference changed'):
        op.apply_orbitals(co, cv, xs, ys)


@pytest.mark.parametrize('change', ['weights', 'nlc_grid'])
def test_projected_operator_invalidates_nlc_reference(molecular_reference, change):
    from pyscf.ifdft._orbital_response import make_orbital_response
    mf = molecular_reference
    op = make_orbital_response(mf)
    if change == 'weights':
        mf.nlcgrids.weights[0] += 1e-7
    else:
        mf.nlcgrids = mf.nlcgrids.copy()
    with pytest.raises(RuntimeError, match='reference changed'):
        op.apply(tuple(np.zeros((1, v.shape[1], c.shape[1])) for c, v in zip(op.co, op.cv)))
