"""Numerical kernel tests, not molecular timing benchmarks."""
import os
import subprocess
import sys

import numpy as np
import pytest
from pyscf import gto, ifdft, lib
from pyscf.ifdft._native_ml26 import R35Block, vv10
from pyscf.ifdft._vv10_response import VV10Response
from pyscf.ifdft.functionals import ml26 as reference


def test_vv10_response_does_not_modify_pyscf_library_bindings(monkeypatch):
    from pyscf.dft import numint
    from pyscf.ifdft import _vv10_response
    assert _vv10_response._libdft is not numint.libdft
    for name in ('VXC_vv10nlc_hessian_eval_UWABCE',
                 'VXC_vv10nlc_hessian_eval_omega_derivative',
                 'VXC_vv10nlc_hessian_eval_f_t'):
        original = getattr(numint.libdft, name)
        private = getattr(_vv10_response._libdft, name)
        assert private is not original
        restype, argtypes = original.restype, original.argtypes
        monkeypatch.setattr(private, 'restype', None)
        assert original.restype is restype and original.argtypes is argtypes


@pytest.mark.parametrize('seed', ['0', '1', '16'])
def test_stretched_checkpoint_preserves_shell_offsets(tmp_path, seed):
    mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='def2-tzvp', verbose=0)
    path = tmp_path / 'molecule.chk'
    lib.chkfile.save_mol(mol, str(path))
    code = '''
import sys, numpy as np
from pyscf import lib
from pyscf.ifdft.functionals.ml26 import _stretch_ao_molecule
m = lib.chkfile.load_mol(sys.argv[1]); before = m._env.copy()
for beta in (.1, .2, 1., 3.):
    s = _stretch_ao_molecule(m, beta)
    np.testing.assert_array_equal(s._bas, m._bas)
    for shell in range(m.nbas):
        x = m.bas_exp(shell)
        np.testing.assert_allclose(s.bas_exp(shell), x*beta/(x+beta), atol=1e-15, rtol=1e-15)
    np.testing.assert_allclose(before, m._env, rtol=0, atol=0)
    assert not np.shares_memory(s._env, m._env)
'''
    subprocess.run([sys.executable, '-c', code, str(path)], check=True, timeout=30,
                   env=dict(os.environ, PYTHONHASHSEED=seed))


@pytest.mark.parametrize('deriv', [False, True])
@pytest.mark.parametrize('beta', [.1, .2, 1., 3.])
def test_native_r35_matches_reference_and_clipped_branches(deriv, beta):
    rng = np.random.default_rng(521)
    rho = rng.uniform(.01, 2, (2, 7, 513))
    rho[:, 1:4] -= 1
    rho[:, 6] -= 1
    rho[:, 0, :4] = [0, 1e-12, 1e-10, 1.1e-10]
    rho[:, 5, 4:8] = [0, 1e-12, 1e-10, 1.1e-10]
    rho[:, 6, 8:14] = [-1.1e-10, -1e-10, 0, 1e-12, 1e-10, 1.1e-10]
    rho[:, 1:4, 14:17] = 0
    before = rho.copy()
    block = R35Block(rho, deriv=deriv)
    actual = block.evaluate(rho, beta)
    expected = (reference._r35_values_and_derivatives if deriv else reference._r35_values)(rho, beta)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=3e-11, rtol=3e-11)
    np.testing.assert_allclose(rho, before, rtol=0, atol=0)
    assert block.prepared.shape == (2, rho.shape[-1], 25 if deriv else 8)
    assert len(actual) == (4 if deriv else 2)


@pytest.mark.parametrize('beta', reference._BETAS)
@pytest.mark.parametrize('size', [1, 17, 257])
def test_native_r35_hvp_batch_spin_coupling_and_symmetry(beta, size):
    rng = np.random.default_rng(3527)
    # Small eta keeps B05 away from saturated gates, exposing cross-spin terms.
    rho = rng.uniform(.15, .8, (2, 7, size))
    rho[:, 1:4] = rng.normal(scale=.1, size=(2, 3, size))
    rho[:, 6] = rng.uniform(.01, .08, (2, size))
    rho[1, 6] *= -1
    directions = rng.normal(scale=.1, size=(3, 2, 7, size))
    directions[0, 1] = 0  # alpha only
    directions[1, 0] = 0  # beta only
    before = rho.copy(), directions.copy()
    block = R35Block(rho, deriv=True)
    actual = block.hessian_direction(rho, directions, beta)
    compact = directions[:, :, [0, 1, 2, 3, 5, 6]]
    for t, direction in enumerate(directions):
        expected = reference._r35_values_and_derivatives(
            rho + 1e-20j * direction, beta)[2:]
        single = block.hessian_direction(rho, direction[None], beta)
        for value, oracle, one in zip(actual, expected, single):
            np.testing.assert_allclose(value[t], oracle.imag / 1e-20,
                                       rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(value[t], one[0], rtol=2e-12, atol=2e-12)
    # The two local-hybrid features have no cross-spin curvature; B05 does.
    np.testing.assert_allclose(actual[0][0, 1], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[0][1, 0], 0, rtol=0, atol=1e-12)
    assert np.max(np.abs(actual[1][0, 1])) > 1e-9
    assert np.max(np.abs(actual[1][1, 0])) > 1e-9
    for value in actual:
        for left, right in ((0, 1), (0, 2), (1, 2)):
            np.testing.assert_allclose(
                np.sum(compact[left] * value[right], axis=(0, 1)),
                np.sum(compact[right] * value[left], axis=(0, 1)),
                rtol=2e-12, atol=2e-12)
    combined = block.hessian_direction(
        rho, (2 * directions[0] - .3 * directions[2])[None], beta)
    zero = np.zeros_like(directions[:1])
    zero[:, :, 4] = 123  # unused input slot must have no effect
    zeros = block.hessian_direction(rho, zero, beta)
    for value, linear, empty in zip(actual, combined, zeros):
        np.testing.assert_allclose(linear[0], 2 * value[0] - .3 * value[2],
                                   rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(empty, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rho, before[0], rtol=0, atol=0)
    np.testing.assert_allclose(directions, before[1], rtol=0, atol=0)


@pytest.mark.parametrize('beta', reference._BETAS)
def test_native_r35_hvp_clipping_branches(beta):
    rho = np.zeros((2, 7, 20))
    rho[:, 0] = .4
    rho[:, 1] = .1
    rho[:, 5] = .3
    rho[:, 6] = .04
    rho[1, 6] *= -1
    # Below, exactly at, and above the density/tau/absolute-eta floors.
    rho[:, 0, :3] = [0, 1e-10, 1.1e-10]
    rho[:, 5, 3:6] = [0, 1e-10, 1.1e-10]
    rho[:, 6, 6:13] = [-1.1e-10, -1e-10, -.5e-10, 0, .5e-10, 1e-10, 1.1e-10]
    rho[:, 1, 13:17] = [0, .5e-6, 1e-6, 1.1e-6]
    # Low density and gradient include both NGA normalization branches.
    rho[:, 0, 17:] = [1e-10, 1e-5, .01]
    rho[:, 1, 17:] = 0
    nga = reference._nga_energy(rho, beta)
    assert np.any(nga >= -1e-10) and np.any(nga < -1e-10)
    direction = np.random.default_rng(73).normal(scale=.03, size=rho.shape)
    actual = R35Block(rho, deriv=True).hessian_direction(rho, direction[None], beta)
    oracle = reference._r35_values_and_derivatives(rho + 1e-20j * direction, beta)[2:]
    # Complex-step follows the selected branch even at the exact thresholds.
    for value, expected in zip(actual, oracle):
        assert np.all(np.isfinite(value))
        np.testing.assert_allclose(value[0], expected.imag / 1e-20,
                                   rtol=2e-11, atol=2e-11)
        for slot, points in ((0, [0, 1]), (4, [3, 4]), (5, [7, 8, 9, 10, 11])):
            np.testing.assert_allclose(value[0, :, slot, points], 0, rtol=0, atol=1e-12)


def test_native_r35_hvp_inputs_and_empty_batches():
    rho = np.full((2, 7, 6), .2)[:, :, ::2]
    directions = np.ones((2, 2, 7, 6))[:, :, :, ::2]
    block = R35Block(rho, deriv=True)
    actual = block.hessian_direction(rho, directions, .2)
    expected = block.hessian_direction(
        np.ascontiguousarray(rho), np.ascontiguousarray(directions), .2)
    for value, contiguous in zip(actual, expected):
        np.testing.assert_allclose(value, contiguous, rtol=2e-12, atol=2e-12)
    for bad_rho, bad_direction, beta in (
        (rho.astype(complex), directions, .2),
        (rho, directions.astype(complex), .2),
        (rho[:, :6], directions, .2),
        (rho, directions[0], .2),
        (rho, directions[..., :1], .2),
        (rho, directions, 0), (rho, directions, np.nan),
        (rho, directions, np.inf),
    ):
        with pytest.raises(ValueError):
            block.hessian_direction(bad_rho, bad_direction, beta)
    with pytest.raises(ValueError):
        R35Block(rho, deriv=False).hessian_direction(rho, directions, .2)
    for value in block.hessian_direction(rho, directions[:0], .2):
        assert value.shape == (0, 2, 6, 3)
    empty_rho = rho[..., :0]
    for value in R35Block(empty_rho, deriv=True).hessian_direction(
            empty_rho, directions[..., :0], .2):
        assert value.shape == (2, 2, 6, 0)


def test_r35_values_and_curvature_with_distinct_beta_eta():
    rng = np.random.default_rng(6035)
    rho = rng.uniform(.1, .8, (2, 7, 257))
    rho[:, 1:4] = rng.normal(scale=.1, size=(2, 3, 257))
    # Include both density floors and an empty spin channel.
    rho[:, 0, :7] = [0, 1e-10, 1.1e-10, 1e-7, 1e-6, 1.1e-6, .5]
    rho[1, :, 7] = 0
    rho[:, 5, 8:11] = [0, 1e-10, 1.1e-10]
    rho[:, 1:4, 11:14] = 0
    directions = rng.normal(scale=.03, size=(2, 2, 7, 257))
    block = R35Block(rho, deriv=True)
    values_only = R35Block(rho, deriv=False)
    for beta in reference._BETAS:
        rho[:, 6] = rng.uniform(.01, .08, (2, 257))
        rho[1, 6] *= -1
        directions[:, :, 6] = rng.normal(scale=.03, size=(2, 2, 257))
        expected = reference._r35_values_and_derivatives(rho, beta)
        for value, oracle in zip(block.evaluate(rho, beta), expected):
            np.testing.assert_allclose(value, oracle, atol=3e-11, rtol=3e-11)
        for value, oracle in zip(values_only.evaluate(rho, beta), expected):
            np.testing.assert_allclose(value, oracle, atol=3e-11, rtol=3e-11)
        hvps = block.hessian_direction(rho, directions, beta)
        for t, direction in enumerate(directions):
            oracle = reference._r35_values_and_derivatives(rho + 1e-20j*direction, beta)[2:]
            for value, expected_hvp in zip(hvps, oracle):
                np.testing.assert_allclose(value[t], expected_hvp.imag/1e-20,
                                           atol=3e-11, rtol=3e-11)


@pytest.mark.parametrize('memory', [0, 100])
@pytest.mark.parametrize('size', [0, 1, 255, 257, 513])
def test_native_vv10_pair_tails_threshold_and_fallback(memory, size):
    rng = np.random.default_rng(351)
    rho = rng.uniform(.01, 1, (4, size))
    coords = rng.normal(size=(size, 3))
    weights = rng.uniform(-.01, .1, size)
    if size > 3:
        rho[0, :3] = [0, .99e-8, 1e-8]
    e, v, _ = vv10(rho, coords, weights, deriv=True, max_memory=memory)
    if size:
        er, vr = reference._vv10_energy_and_potential(rho, coords, weights)
        np.testing.assert_allclose(e, er, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(v, vr, atol=2e-12, rtol=2e-12)
    else:
        np.testing.assert_allclose(e, 0.0, rtol=0, atol=1e-12)
        assert v.shape == (4, 0)
    repeated_e, repeated_v, _ = vv10(rho, coords, weights, deriv=True, max_memory=memory)
    np.testing.assert_allclose(repeated_e, e, rtol=2e-12, atol=2e-12, equal_nan=False)
    np.testing.assert_allclose(repeated_v, v, rtol=2e-12, atol=2e-12)
    e0, v0, _ = vv10(rho, coords, weights, deriv=False, max_memory=memory)
    assert v0 is None
    np.testing.assert_allclose(e0, e, atol=2e-12, rtol=2e-12)


def test_vv10_zero_gradient_limit_is_finite():
    rho = np.zeros((4, 3)); rho[0] = [.2, .5, 1.]
    xyz = np.eye(3); weights = np.ones(3)*.1
    energy, v, _ = vv10(rho, xyz, weights, deriv=True, max_memory=1)
    assert np.all(np.isfinite(v)) and np.isfinite(energy)
    np.testing.assert_allclose(v[1:], 0, rtol=0, atol=1e-12)
    step = 1e-5
    for i in range(3):
        plus, minus = rho.copy(), rho.copy()
        plus[0, i] += step; minus[0, i] -= step
        ep = vv10(plus, xyz, weights, deriv=False, max_memory=1)[0]
        em = vv10(minus, xyz, weights, deriv=False, max_memory=1)[0]
        np.testing.assert_allclose(
            (ep-em)/(2*step), weights[i]*v[0, i], rtol=0, atol=1e-10, equal_nan=False
        )


def test_native_fixed_density_postscf_matches_reference(monkeypatch):
    from pyscf import dft
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    source = dft.RKS(mol, xc='MN15')
    source.grids.level = 0
    source.kernel()
    assert source.converged
    density = np.array(source.make_rdm1(), copy=True)

    def no_scf(*args, **kwargs):
        raise AssertionError('Fixed-density evaluation must not rerun the source SCF')

    monkeypatch.setattr(source, 'kernel', no_scf)
    post = ifdft.IFPostRKS(source, xc='ML26', grids=source.grids)
    configure(post, native=False)
    post.nlcgrids.level = 0
    expected = post.kernel().e_tot
    configure(post)
    np.testing.assert_allclose(post.kernel().e_tot, expected, rtol=0, atol=2e-10, equal_nan=False)
    np.testing.assert_allclose(source.make_rdm1(), density, rtol=0, atol=0)


@pytest.mark.parametrize('fail_at', [2, 3, 4])
def test_compact_native_replay_allocation_failure(fail_at, monkeypatch):
    from pyscf.ifdft import _quadrature
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = configure(ifdft.RIF(mol, xc='ML26'), native=False)
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    expected = mf.get_veff(dm=dm)
    configure(mf)
    allocate = _quadrature._allocate
    calls = 0
    def fail(shape):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise MemoryError('simulated compact replay allocation failure')
        return allocate(shape)
    monkeypatch.setattr(_quadrature, '_allocate', fail)
    mf._numint._if_reference_state = None
    mf._numint.ifxc._nonlocal_cache = None
    actual = mf.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    stats = mf._numint.last_timing
    assert stats['cache_allocation_failures'] == 1
    assert stats['cache_peak_bytes'] <= stats['cache_budget_bytes']


def configure(mf, native=True):
    for name in ('_compact_spin_replay', '_native_r35', '_native_vv10', '_cache_vv10_response',
                 '_cache_semilocal_response'):
        setattr(mf._numint.ifxc, name, native)
    return mf


@pytest.mark.parametrize('method', [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize('memory', [0, 4000])
def test_native_complete_potential_and_compact_cache(method, memory):
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = configure(method(mol, xc='ML26'), native=False)
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    expected = mf.get_veff(dm=dm)
    configure(mf); mf.max_memory = memory
    mf._numint._if_reference_state = None; mf._numint.ifxc._nonlocal_cache = None
    actual = mf.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    stats = mf._numint.last_timing
    assert stats['cache_peak_bytes'] <= stats['cache_budget_bytes']


@pytest.mark.parametrize('method', [ifdft.RIF, ifdft.UIF])
def test_native_scf_and_complete_response(method):
    # Use the established response-regression molecule. Minimal-basis H2 can
    # give different response values at roundoff-different SCF densities;
    # its implementation comparison is instead made at one frozen state below.
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    results = []
    for native in [False, True]:
        mf = method(mol, xc='ML26')
        mf.grids.level = mf.nlcgrids.level = 0
        mf.conv_tol = 1e-9
        mf.max_cycle = 150
        configure(mf, native=native)
        mf.kernel(); assert mf.converged
        trial = mf.make_rdm1()*.001
        response = mf.gen_response(hermi=1)(trial)
        stable = mf.stability(return_status=True)[2]
        results.append((mf.e_tot, response, stable))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, atol=2e-9, rtol=2e-9)


@pytest.mark.parametrize('singlet', [True, False])
def test_native_h2_response_at_identical_orbitals(singlet):
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = configure(ifdft.RIF(mol, xc='ML26'), native=False)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel()
    trial = np.asarray(mf.make_rdm1())*.001
    baseline = mf.gen_response(hermi=1, singlet=singlet)(trial)
    configure(mf)
    mf._numint._if_reference_state = None
    mf._numint.ifxc._nonlocal_cache = None
    actual = mf.gen_response(hermi=1, singlet=singlet)(trial)
    np.testing.assert_allclose(actual, baseline, atol=1e-10, rtol=1e-10)


def test_native_open_shell_batched_response():
    mol = gto.M(atom='Li 0 0 0', basis='sto-3g', spin=1, verbose=0)
    mf = configure(ifdft.UIF(mol, xc='ML26'), native=False)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel(); assert mf.converged
    dm = np.asarray(mf.make_rdm1())
    rng = np.random.default_rng(82)
    trial = rng.normal(size=dm.shape)*.001
    trial += trial.transpose(0, 2, 1)
    batch = np.stack([trial, trial*.3], axis=1)
    potential = mf.get_veff(dm=dm)
    baseline = mf.gen_response(hermi=1)(batch)
    configure(mf)
    mf._numint._if_reference_state = None
    mf._numint.ifxc._nonlocal_cache = None
    np.testing.assert_allclose(mf.get_veff(dm=dm), potential, atol=2e-9, rtol=2e-9)
    response = mf.gen_response(hermi=1)
    np.testing.assert_allclose(response(batch), baseline, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(response(trial), baseline[:, 0], atol=2e-9, rtol=2e-9)


@pytest.mark.parametrize('memory', [0, 100])
def test_vv10_response_reference_lifetime_and_batching(memory):
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = ifdft.RIF(mol, xc='ML26')
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel()
    dm = mf.make_rdm1()
    # Real non-Hermitian trials exercise both AO-contraction halves.
    trial = np.random.default_rng(4).normal(size=dm.shape)*.001
    expected = reference._vv10_response(mol, mf.nlcgrids, dm, trial,
        mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, max_memory=100)
    prepared = VV10Response(mf._numint, mol, mf.nlcgrids, dm, memory)
    for _ in range(2):
        np.testing.assert_allclose(prepared.apply([trial, trial*2]), [expected, expected*2], atol=1e-10, rtol=1e-10)
    assert prepared.stats['retained_bytes'] <= memory * 1e6
    mf.nlcgrids.weights[0] += 1e-9
    with pytest.raises(RuntimeError, match='reference changed'):
        prepared.apply(trial)


def test_triplet_has_zero_vv10_feature_response():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = ifdft.RIF(mol, xc='ML26')
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel()
    dm = np.asarray(mf.make_rdm1())
    trial = np.random.default_rng(29).normal(size=dm.shape) * .001
    trial += trial.T
    mf.gen_response(hermi=1, singlet=False)(trial)
    np.testing.assert_allclose(mf._numint.last_response_dfeatures[..., -2], 0, atol=1e-12)
    # Opposite spin variations cancel in the total density used by VV10.
    total_trial = .5 * trial - .5 * trial
    vv_response = VV10Response(mf._numint, mol, mf.nlcgrids, dm, 100)
    np.testing.assert_allclose(vv_response.apply(total_trial), 0, atol=1e-12)


@pytest.mark.parametrize('n', [1, 17, 257, 513])
@pytest.mark.parametrize('memory', [0, 100])
def test_native_vv10_direction_matches_pyscf_pairs(n, memory):
    import ctypes
    from pyscf.ifdft._native_ml26 import vv10_direction
    from pyscf.ifdft._vv10_response import _call

    rng = np.random.default_rng(319)
    r = np.ascontiguousarray(np.geomspace(1e-8, 2., n))
    gamma = r**2 * rng.uniform(0, 1, n)
    gamma[::3] = 0
    xyz = rng.normal(size=(n, 3))
    weights = rng.uniform(-.1, .2, n)
    b, c = 5.9, .0093
    kfac = b*1.5*np.pi*(9*np.pi)**(-1./6.)
    omega = np.sqrt(c*gamma**2/r**4 + 4*np.pi/3*r)
    kappa = kfac*r**(1./6.)
    uwabce = np.zeros((6, n))
    deriv = np.zeros((5, n))
    _call('VXC_vv10nlc_hessian_eval_UWABCE',
          [*uwabce, xyz, weights, r, omega, kappa], ctypes.c_int(n))
    _call('VXC_vv10nlc_hessian_eval_omega_derivative',
          [*deriv, r, gamma], ctypes.c_double(c), ctypes.c_int(n))
    dk, d2k = kfac/6*r**(-5./6.), -5*kfac/36*r**(-11./6.)
    ref = dict(r=r, weights=weights, xyz=xyz, omega=omega, kappa=kappa,
               uwabc=uwabce[:5], omega_deriv=deriv, dk=dk, d2k=d2k)
    rt = np.ascontiguousarray(r * rng.normal(size=(2, n)))
    gt = np.ascontiguousarray(gamma * rng.normal(size=(2, n)))
    expected = np.empty((2, 2, n))
    dwdr, dwdg, d2wdr2, d2wdg2, d2wdrdg = deriv
    _call('VXC_vv10nlc_hessian_eval_f_t',
          [*expected, xyz, weights, r, omega, kappa, *uwabce[:5],
           dwdr, dwdg, dk, d2wdr2, d2wdg2, d2wdrdg, d2k, rt, gt],
          ctypes.c_int(n), ctypes.c_int(2))
    stats = {}
    actual = vv10_direction(ref, rt, gt, max_memory=memory, stats=stats)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-10)
