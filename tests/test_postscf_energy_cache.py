"""Fixed-density energy reuse must preserve the current Hamiltonian."""

import numpy as np
import pytest
from pyscf import gto, ifdft
from pyscf.ifdft.postscf import _classical_energy_and_hf_exchange


@pytest.mark.parametrize("method,post_method", [
    (ifdft.RIF, ifdft.IFPostRKS), (ifdft.UIF, ifdft.IFPostUKS),
])
@pytest.mark.parametrize("change", ["x2c", "density_fit", "geometry", "hcore"])
def test_postscf_rejects_energy_cache_from_different_hamiltonian(
    method, post_method, change
):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    source = method(mol, xc="ML25")
    source.grids.level = 0
    source.kernel()
    assert source.converged
    dm = source.make_rdm1()
    cache = source._ifdft_fixed_density_cache
    assert cache is not None
    if change == "x2c":
        post = post_method(source, grids=source.grids).x2c()
    else:
        changed = source.copy()
        if change == "density_fit":
            changed = changed.density_fit(auxbasis="weigend")
        elif change == "geometry":
            changed.mol = mol.set_geom_("Li 0 0 0; H 0 0 2.0", inplace=False)
            changed._eri = None
        else:
            hcore = source.get_hcore() + .02 * source.get_ovlp()
            changed.get_hcore = lambda mol=None: hcore
        post = post_method(changed, dm=dm)
        post.grids.atom_grid = (20, 86)

    result = post.kernel()
    expected, exchange = _classical_energy_and_hf_exchange(
        result.density_mf.mol, dm, method is ifdft.UIF,
        template=result.density_mf, hf_coeff=source.if_model.hf_coeff,
    )
    assert abs(expected - cache["e_classical"]) > 1e-7
    np.testing.assert_allclose(result.e_classical, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        result.e_hf_exchange, exchange,
        atol=1e-11, rtol=0,
    )
    assert source._ifdft_fixed_density_cache is cache
