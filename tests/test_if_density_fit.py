"""DF setting changes must invalidate IF energies and response references."""

import numpy as np
import pytest
from pyscf import dft, gto, ifdft


def small_method(method, *, only_dfj=False):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = method(mol, xc="ML26").density_fit(auxbasis="weigend", only_dfj=only_dfj)
    # Small numerical regressions, not performance measurements.
    mf.grids.atom_grid = mf.nlcgrids.atom_grid = (10, 14)
    return mf


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("initial", [False, True])
def test_only_dfj_invalidates_caches_and_recomputes_exchange(method, initial):
    mf = small_method(method, only_dfj=initial)
    dm = mf.get_init_guess()
    before = mf.get_veff(dm=dm)
    mf.energy_tot(dm=dm, vhf=before)
    mf._cache_fixed_density_energy(dm)
    ni = mf._numint
    assert ni._if_reference_state is not None
    assert ni.ifxc._nonlocal_cache is not None
    assert mf._ifdft_fixed_density_cache is not None
    old_exchange = ni.last_feat_e[0, -1]

    reference = ni._if_reference_state
    mf.only_dfj = initial
    assert ni._if_reference_state is reference
    mf.only_dfj = not initial
    assert ni._if_reference_state is None
    assert ni.ifxc._nonlocal_cache is None
    assert mf._ifdft_fixed_density_cache is None

    actual = mf.get_veff(dm=dm)
    exchange = ni.last_feat_e[0, -1]
    assert abs(exchange - old_exchange) > 1e-6
    fresh = small_method(method, only_dfj=not initial)
    expected = fresh.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(actual.exc, expected.exc, atol=1e-11, rtol=0)
    np.testing.assert_allclose(exchange, fresh._numint.last_feat_e[0, -1], atol=1e-12)


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
def test_only_dfj_rejects_existing_response_operators(method):
    from pyscf.ifdft._orbital_response import make_orbital_response

    mf = small_method(method)
    mf.kernel()
    assert mf.converged
    ao_response = mf.gen_response(hermi=1)
    orbital_response = make_orbital_response(mf)
    assert orbital_response is not None
    mf.only_dfj = True
    with pytest.raises(RuntimeError, match="reference changed"):
        ao_response(np.asarray(mf.make_rdm1()) * .01)
    with pytest.raises(RuntimeError, match="reference changed"):
        orbital_response.apply(())


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
def test_only_dfj_setter_survives_wrappers_without_modifying_pyscf(method):
    from pyscf.ifdft._density_fit import _IFDensityFit
    from pyscf.df.df_jk import _DFHF

    mf = small_method(method)
    for wrapped in (mf.copy(), mf.x2c(), mf.as_scanner(), mf.density_fit(only_dfj=True)):
        assert isinstance(wrapped, _IFDensityFit)
        wrapped.get_veff(dm=wrapped.get_init_guess())
        wrapped.only_dfj = not wrapped.only_dfj
        assert wrapped._numint._if_reference_state is None
    plain = mf.undo_df()
    assert not isinstance(plain, _DFHF)
    assert not hasattr(plain, "only_dfj")
    ordinary = dft.RKS(mf.mol).density_fit(auxbasis="weigend")
    assert not isinstance(ordinary, _IFDensityFit)
    assert _DFHF.only_dfj is None
