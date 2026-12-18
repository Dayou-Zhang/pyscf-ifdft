"""Newton's response caches survive potential evaluations on its base method."""

import numpy as np
import pytest
from pyscf import gto, ifdft, scf
from pyscf.ifdft.registry import get_functional


def _reference(method, decoration='plain', functional='ML26'):
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    seed = (scf.UHF if method is ifdft.UIF else scf.RHF)(mol)
    seed.chkfile = None
    seed.kernel()
    mf = method(mol, xc=functional)
    mf.chkfile = None
    # These are numerical regression tests, not production timing measurements.
    mf.grids.level = mf.nlcgrids.level = 0
    if decoration == 'density_fit':
        mf = mf.density_fit(auxbasis='weigend')
    elif decoration == 'x2c':
        mf = mf.x2c()
    mf.mo_coeff = seed.mo_coeff.copy()
    mf.mo_occ = seed.mo_occ.copy()
    return mf


def _rotated_density(mf, angle=.15):
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    return mf.make_rdm1(mf.mo_coeff @ rotation, mf.mo_occ)


@pytest.mark.parametrize('method', [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize('functional', ['ML26', 'MLX26', 'MoE26'])
@pytest.mark.parametrize('decoration', ['plain', 'density_fit', 'x2c'])
def test_response_survives_newton_base_potential(method, functional, decoration):
    base = _reference(method, decoration, functional)
    mf = base.newton()
    assert mf._numint is base._numint
    response = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)
    dm = mf.make_rdm1()
    trial = _rotated_density(mf, .02) - dm
    expected = response(trial)
    assert np.linalg.norm(expected) > 1e-6
    identity = mf._numint._evaluator_identity()
    # Newton evaluates a keyframe potential at a different density using _scf,
    # then reuses the same fixed-reference Hessian response operator.
    base.get_veff(base.mol, _rotated_density(mf))
    assert mf._numint._evaluator_identity() == identity
    np.testing.assert_allclose(response(trial), expected, atol=1e-11, rtol=1e-11)
    # Repeated wrapper/base switches must not discard a valid response cache.
    mf.get_veff(mf.mol, dm)
    base.get_veff(base.mol, dm)
    np.testing.assert_allclose(response(trial), expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize('method', [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML26", "MLX26", "MoE26"])
def test_newton_kernel_from_perturbed_orbitals(method, functional):
    mf = _reference(method, functional=functional).newton()
    dm = _rotated_density(mf)
    mf.max_stepsize = .02
    mf.kf_interval = 1
    mf.max_cycle = 30
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-6
    energy = mf.kernel(dm0=dm)
    assert mf.converged
    assert np.isfinite(energy)
    # Reusing the Newton object is the stability loop's restart path.
    restarted_energy = mf.kernel(dm0=_rotated_density(mf, .1))
    assert mf.converged
    np.testing.assert_allclose(restarted_energy, energy, atol=1e-9, rtol=0)


@pytest.mark.parametrize('change', ['molecule', 'grid', 'cutoff', 'functional',
                                  'x2c', 'direct_scf_tol'])
def test_response_still_rejects_reference_changes(change):
    mf = _reference(ifdft.UIF).newton()
    response = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)
    trial = _rotated_density(mf, .02) - mf.make_rdm1()
    response(trial)
    if change == 'molecule':
        mf.mol.set_geom_('H 0 0 0; H 0 0 0.8')
    elif change == 'grid':
        mf.grids.weights[0] += 1e-6
    elif change == 'cutoff':
        mf._numint.cutoff *= 10
    elif change == 'functional':
        mf._numint.set_functional(get_functional('ML25'))
    elif change == 'x2c':
        mf.x2c()._sync_if_method_identity()
    else:
        mf.direct_scf_tol *= 10
        mf._sync_if_method_identity()
    with pytest.raises(RuntimeError, match='reference changed'):
        response(trial)


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML26", "MLX26", "MoE26"])
@pytest.mark.parametrize("grid_name", ["grids", "nlcgrids"])
def test_replacing_grid_invalidates_only_its_methods_responses(method, functional, grid_name):
    mf = _reference(method, functional=functional)
    first = mf.gen_response(hermi=1)
    second = mf.gen_response(hermi=1)
    other = mf.copy()
    independent = other.gen_response(hermi=1)
    trial = _rotated_density(mf)
    baseline = first(trial)

    grid = getattr(mf, grid_name)
    setattr(mf, grid_name, grid)
    np.testing.assert_allclose(first(trial), baseline, atol=1e-11, rtol=0)
    replacement = grid.copy()
    replacement.weights = 0.8 * grid.weights
    setattr(mf, grid_name, replacement)
    for response in (first, second):
        with pytest.raises(RuntimeError, match="reference changed"):
            response(trial)
    np.testing.assert_allclose(independent(trial), baseline, atol=1e-11, rtol=0)
    updated = mf.gen_response(hermi=1)(trial)
    assert np.linalg.norm(updated - baseline) > 1e-8


@pytest.mark.parametrize('change', ['auxbasis', 'only_dfj', 'df_object'])
@pytest.mark.parametrize('functional', ['ML26', 'MLX26', 'MoE26'])
def test_response_still_rejects_density_fitting_changes(change, functional):
    mf = _reference(ifdft.UIF, 'density_fit', functional).newton()
    response = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)
    trial = _rotated_density(mf, .02) - mf.make_rdm1()
    response(trial)
    if change == 'auxbasis':
        mf.with_df.auxbasis = 'def2-universal-jkfit'
    elif change == 'only_dfj':
        mf.only_dfj = not mf.only_dfj
    else:
        mf.with_df = mf.with_df.copy()
    mf._sync_if_method_identity()
    with pytest.raises(RuntimeError, match='reference changed'):
        response(trial)
