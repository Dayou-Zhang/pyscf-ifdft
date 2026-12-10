"""Cached Jacobian contractions preserve the complete nonlinear chain rule."""
import numpy as np
import pytest
from pyscf import lib
from pyscf.ifdft.ifxc import IFXCEvaluator
from pyscf.ifdft._semilocal_response import SemilocalResponse


@pytest.mark.parametrize('feature_set', ['ml25', 'ml26'])
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('nonlinear', [True, False])
def test_cached_nonlinear_response_matches_potential_finite_difference(feature_set, spin, nonlinear):
    rng = np.random.default_rng(215)
    n, ntrial = 47, 3
    rho = rng.uniform(.3, .6, (spin+1, 5, n))
    rho[:, 1:4] *= .15
    rho[:, 4] *= .4
    trials = rng.normal(size=(spin+1, ntrial, 5, n))*.005
    if not spin:
        rho, trials = rho[0], trials[0]
    weights = rng.uniform(.005, .02, n)
    with IFXCEvaluator(feature_set) as evaluator, lib.with_omp_threads(1):
        nf = evaluator.nfeatures
        linear = rng.normal(size=nf)*.1
        factor = rng.normal(size=(7, nf))*.01
        hessian = factor.T @ factor if nonlinear else np.zeros((nf, nf))
        features = evaluator.eval_integral_features(rho, weights, spin=spin)
        coefficients = linear + hessian @ features
        cache = SemilocalResponse(evaluator, coefficients, spin, n, 100)
        cache.chunk_size = 13  # Strided Jacobian writes and a partial final chunk.
        direct, directions = cache.apply(0, rho, trials, weights)
        outer = cache.first_derivatives(0, rho, directions @ hessian.T)
        if nonlinear:
            assert not np.allclose(outer, 0, rtol=0, atol=1e-12)
        else:
            np.testing.assert_allclose(outer, 0, rtol=0, atol=1e-12)
        analytic = direct + outer

        expected = []
        step = 1e-4
        for index in range(ntrial):
            trial = trials[:, index] if spin else trials[index]
            potentials = []
            for sign in (1, -1):
                displaced = rho+sign*step*trial
                values = evaluator.eval_integral_features(displaced, weights, spin=spin)
                potentials.append(evaluator.eval_weighted_first_derivatives(
                    displaced, weights, linear+hessian @ values, spin=spin))
            expected.append((potentials[0]-potentials[1])/(2*step))
        np.testing.assert_allclose(analytic, expected, atol=2e-8, rtol=2e-6)

        # Reusing the cache and slicing its coefficient contraction must agree
        # with the corresponding part of the full mixer-Hessian potential.
        repeated, repeated_directions = cache.apply(0, rho, trials*.7, weights)
        np.testing.assert_allclose(repeated, direct*.7, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(repeated_directions, directions*.7, atol=2e-12, rtol=2e-12)
        sliced = cache.first_derivatives(7, rho[..., 7:39], directions @ hessian.T)
        np.testing.assert_allclose(sliced, outer[..., 7:39], atol=2e-12, rtol=2e-12)
