"""Numerical regressions for the cached feature kernel (not timing grids)."""
import numpy as np
import pytest
from pyscf import gto, ifdft
from pyscf.ifdft.ifxc import IFXCEvaluator
from pyscf.ifdft._semilocal_response import SemilocalResponse


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('first,second', [(True, False), (False, True), (True, True)])
def test_parallel_derivative_block_matches_serial(spin, first, second):
    from pyscf import lib
    evaluator = IFXCEvaluator('ml26')
    rng = np.random.default_rng(912)
    rho = rng.uniform(.1, 1, (2, 5, 1051) if spin else (5, 1051))
    inputs = evaluator._semilocal_input(rho, spin=spin)
    weights = rng.uniform(-.1, .2, 1051)
    previous = lib.num_threads()
    try:
        results = []
        for threads in (1, 4):
            lib.num_threads(threads)
            name = 'vxc_fxc' if first and second else ('vxc' if first else 'fxc')
            results.append(getattr(evaluator._backend, name)(*inputs, spin=spin))
        for name in ('vrho', 'vsigma', 'vtau', 'v2rho2', 'v2rhosigma',
                     'v2rhotau', 'v2sigma2', 'v2sigmatau', 'v2tau2'):
            expected, actual = getattr(results[0], name), getattr(results[1], name)
            if expected is None:
                assert actual is None
            else:
                np.testing.assert_allclose(expected, actual, rtol=2e-12, atol=2e-12)
    finally:
        lib.num_threads(previous)


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('feature_set', ['ml25', 'ml26'])
@pytest.mark.parametrize('memory', [.2, 100])
def test_cached_kernel_matches_native_batch(spin, feature_set, memory):
    rng = np.random.default_rng(401)
    n = 29
    rho = rng.uniform(.1, 1., (spin+1, 5, n))
    rho[:, :, 0] = 0
    rho[:, :, 1] = 1e-20
    rho[0, :, 2] = 1e-20
    trials = rng.normal(size=(spin+1, 3, 5, n)) * .01
    if not spin:
        rho, trials = rho[0], trials[0]
    weights = rng.uniform(-.1, .2, n)
    evaluator = IFXCEvaluator(feature_set)
    coeff = rng.normal(size=evaluator.nfeatures)
    expected = evaluator.eval_response_batch(rho, trials, weights, coeff, spin=spin)
    prepared = SemilocalResponse(evaluator, coeff, spin, n, memory)
    actual = prepared.apply(0, rho, trials, weights)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=2e-12, rtol=2e-12)
    assert 0 < prepared.retained_bytes <= prepared.budget

    repeated = prepared.apply(0, rho, trials * .7, weights)
    for a, b in zip(repeated, expected):
        np.testing.assert_allclose(a, b * .7, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize('allocation_failure', [False, True])
def test_cache_memory_fallback(allocation_failure, monkeypatch):
    evaluator = IFXCEvaluator('ml26')
    rho = np.ones((5, 7)) * .2
    weights = np.ones(7)
    trials = rho[None] * .01
    coeff = np.ones(evaluator.nfeatures)
    expected = evaluator.eval_response_batch(rho, trials, weights, coeff, spin=0)
    prepared = SemilocalResponse(evaluator, coeff, 0, 7, 10 if allocation_failure else 0)
    if allocation_failure:
        def fail(*args, **kwargs):
            raise MemoryError('simulated allocation failure')
        monkeypatch.setattr(prepared, '_prepare', fail)
    actual = prepared.apply(0, rho, trials, weights)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=2e-12, rtol=2e-12)
    assert prepared.retained_bytes == 0 and not prepared.blocks


@pytest.mark.parametrize('method,singlet', [(ifdft.RIF, None), (ifdft.RIF, False), (ifdft.UIF, None)])
@pytest.mark.parametrize('xc', ['ML25', 'ML26'])
def test_complete_response_cache_matches_uncached_and_independent_closures(method, singlet, xc):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = method(mol, xc=xc)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel()
    dm = np.asarray(mf.make_rdm1())
    trial = np.random.default_rng(9).normal(size=dm.shape) * .001
    trial += trial.swapaxes(-1, -2)
    options = dict(hermi=1)
    if method is ifdft.RIF:
        options['singlet'] = singlet
    evaluator = mf._numint.ifxc
    evaluator._cache_semilocal_response = False
    expected = mf.gen_response(**options)(trial)
    evaluator._cache_semilocal_response = True
    first = mf.gen_response(**options)
    np.testing.assert_allclose(first(trial), expected, atol=2e-10, rtol=2e-10)
    # The second closure has a different reference and must not overwrite the first.
    occ = np.array(mf.mo_occ, copy=True) * .9
    second = mf.gen_response(mo_occ=occ, **options)
    second(trial)
    np.testing.assert_allclose(first(trial), expected, atol=2e-10, rtol=2e-10)
    mf.grids.weights[0] += 1e-9
    if xc == 'ML26':
        with pytest.raises(RuntimeError, match='reference changed'):
            first(trial)
    else:
        # The generic NumInt API rebuilds mismatched reference caches.
        refreshed = mf.gen_response(**options)(trial)
        np.testing.assert_allclose(first(trial), refreshed, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('feature_set', ['ml25', 'ml26'])
def test_cached_first_derivatives_cross_block_boundaries(spin, feature_set):
    rng = np.random.default_rng(901)
    n = 31
    rho = rng.uniform(.1, 1., (2, 5, n) if spin else (5, n))
    weights = rng.uniform(-.2, .3, n)
    evaluator = IFXCEvaluator(feature_set)
    coefficients = rng.normal(size=(3, evaluator.nfeatures))
    cache = SemilocalResponse(evaluator, coefficients[0], spin, n, 100)
    trials = rho[:, None] if spin else rho[None]
    cache.apply(0, rho[..., :11], trials[..., :11], weights[:11])
    assert cache.first_derivatives(5, rho[..., 5:23], coefficients) is None
    cache.apply(11, rho[..., 11:], trials[..., 11:], weights[11:])
    expected = evaluator.eval_weighted_first_derivatives_batch(
        rho[..., 5:23], weights[5:23], coefficients, spin=spin)
    actual = cache.first_derivatives(5, rho[..., 5:23], coefficients)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    actual *= .5  # AO contractions scale their input arrays in place.
    np.testing.assert_allclose(cache.first_derivatives(5, rho[..., 5:23], coefficients),
                               expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize('xc', ['ML25', 'ML26'])
@pytest.mark.parametrize('method,singlet', [(ifdft.RIF, None), (ifdft.RIF, False), (ifdft.UIF, None)])
def test_cached_nonlinear_response_matches_uncached_batches(xc, method, singlet):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = method(mol, xc=xc)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel()
    evaluator = mf._numint.ifxc
    dm = np.asarray(mf.make_rdm1())
    trial = np.random.default_rng(32).normal(size=dm.shape) * .001
    trial += trial.swapaxes(-1, -2)
    batch = np.stack([trial, trial*.3, trial*-.2], axis=1 if dm.ndim == 3 else 0)
    options = dict(hermi=1)
    if method is ifdft.RIF:
        options['singlet'] = singlet
    evaluator._cache_semilocal_response = False
    expected = mf.gen_response(**options)(batch)
    evaluator._cache_semilocal_response = True
    response = mf.gen_response(**options)
    np.testing.assert_allclose(response(batch), expected, atol=2e-10, rtol=2e-10)
    assert not np.allclose(mf._numint.last_feature_hessian, 0, rtol=0, atol=1e-12)

    np.testing.assert_allclose(response(batch*.7), expected*.7, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize('spin', [0, 1])
def test_ml25_cache_uses_application_memory_and_falls_back(spin):
    from pyscf.ifdft.response import apply_if_response, build_if_response_cache

    mol = gto.M(atom='Li' if spin else 'He', spin=spin, basis='sto-3g', verbose=0)
    mf = (ifdft.UIF if spin else ifdft.RIF)(mol, xc='ML25')
    mf.grids.level = 0
    mf.kernel()
    ni = mf._numint
    dm = np.asarray(mf.make_rdm1())
    trial = np.random.default_rng(72).normal(size=dm.shape) * .001
    trial += trial.swapaxes(-1, -2)
    cache = build_if_response_cache(ni, mol, mf.grids, dm, spin=spin)
    ni.ifxc._cache_semilocal_response = False
    expected = apply_if_response(ni, mol, mf.grids, dm, trial, spin=spin, cache=cache)
    ni.ifxc._cache_semilocal_response = True
    for memory in (100, .1):
        actual = apply_if_response(ni, mol, mf.grids, dm, trial, spin=spin,
                                   cache=cache, max_memory=memory)
        prepared = cache._semilocal['response']
        assert prepared.budget <= memory * 1e6
        assert prepared.retained_bytes <= prepared.budget
        np.testing.assert_allclose(actual.vmat, expected.vmat, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(actual.dfeatures, expected.dfeatures, atol=2e-10, rtol=2e-10)
