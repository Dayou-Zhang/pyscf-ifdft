"""Numerical screening regressions, not molecular performance benchmarks."""
import numpy as np
import pytest
from pyscf import gto, ifdft
from pyscf.dft import numint
from pyscf.ifdft.functionals import ml26


def test_original_mask_does_not_bound_stretched_basis():
    mol = gto.M(atom='H 0 0 0', spin=1,
                basis={'H': [[0, [100., 1.]], [0, [.1, 1.]]]}, verbose=0)
    stretched = ml26._stretch_ao_molecule(mol, .1)
    coords = np.zeros((56, 3)); coords[:, 0] = np.linspace(5, 7, 56)
    primary = numint.make_mask(mol, coords, cutoff=1e-15)
    target = numint.make_mask(stretched, coords, cutoff=1e-15)
    mixed = ml26._mixed_ao_screen(stretched, coords, primary, 1e-15)
    assert np.any((primary == 0) & (target != 0))
    assert np.all(mixed >= primary) and np.all(mixed >= target)
    correct = numint.eval_ao(stretched, coords, deriv=1, cutoff=1e-15)
    wrong = numint.eval_ao(stretched, coords, deriv=1, non0tab=primary, cutoff=1e-15)
    actual = numint.eval_ao(stretched, coords, deriv=1, non0tab=mixed, cutoff=1e-15)
    assert np.max(abs(wrong-correct)) > 1e-8
    np.testing.assert_allclose(actual, correct, rtol=1e-12, atol=1e-15)
    assert ml26._mixed_ao_screen(stretched, coords, None, 1e-15) is None


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('atom,spin', [
    ('O 0 0 0; H 0 -.757 .587; H 0 .757 .587', 0), ('N 0 0 0', 3)])
def test_screened_energy_and_response_match_dense(atom, spin, native, monkeypatch):
    mol = gto.M(atom=atom, spin=spin, basis='def2-tzvp', verbose=0)
    mf = (ifdft.UIF if spin else ifdft.RIF)(mol, xc='ML26')
    mf.grids.level = mf.nlcgrids.level = 0
    mf.max_cycle = 150
    for flag in ('_native_r35', '_native_vv10', '_compact_spin_replay', '_cache_vv10_response'):
        setattr(mf._numint.ifxc, flag, native)
    block_loop = mf._numint.block_loop
    screened = False
    def blocks(ao_mol, grids, *args, **kwargs):
        kwargs['blksize'] = 224
        for ao, _, weight, coords in block_loop(ao_mol, grids, *args, **kwargs):
            mask = numint.make_mask(ao_mol, coords, cutoff=grids.cutoff) if screened else None
            yield ao, mask, weight, coords
    monkeypatch.setattr(mf._numint, 'block_loop', blocks)
    mf.kernel(); assert mf.converged
    dm = mf.make_rdm1()
    trial = np.random.default_rng(73).normal(size=dm.shape)*.0001
    symmetric_trial = .5*(trial+trial.swapaxes(-1, -2))
    results = []
    corrected_blocks = 0
    original_screen = ml26._mixed_ao_screen
    def counted_screen(stretched, coords, primary, cutoff):
        nonlocal corrected_blocks
        mixed = original_screen(stretched, coords, primary, cutoff)
        if primary is not None and np.any(mixed > primary[:len(mixed)]):
            corrected_blocks += 1
        return mixed
    monkeypatch.setattr(ml26, '_mixed_ao_screen', counted_screen)
    for screened in (False, True):
        mf._numint._if_reference_state = None
        mf._numint.ifxc._nonlocal_cache = None
        potential = mf.get_veff(dm=dm)
        response = np.asarray([mf.gen_response(hermi=0)(trial),
                               mf.gen_response(hermi=1)(symmetric_trial)])
        results.append((potential.exc, potential, response))
    assert corrected_blocks > 0
    for index, (dense, sparse) in enumerate(zip(*results)):
        np.testing.assert_allclose(dense, sparse, atol=2e-10 if index == 0 else 2e-9, rtol=2e-9)
