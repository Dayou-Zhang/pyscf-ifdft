"""Exchange support at IF registration and on fixed-density calculations."""

from dataclasses import replace

import numpy as np
import pytest
from pyscf import gto, ifdft, scf
from pyscf.ifdft import registry


@pytest.fixture
def isolated_registry(monkeypatch):
    for name in ("_SPECS", "_MODELS", "_ALIASES"):
        monkeypatch.setattr(registry, name, getattr(registry, name).copy())


def _register_global_hybrid(name, fraction):
    ifdft.register_functional(ifdft.IFModelSpec(
        name=name, feature_set="ml25",
        mixer=ifdft.mixers.LinearMixer(np.linspace(.001, .002, 66)),
        hf_coeff=fraction, rsh_coeff=(0., fraction, 0.),
    ))
    return name


@pytest.mark.parametrize("name", ["ML25", "ML26"])
@pytest.mark.parametrize("rsh", [(.3, .8, -.6), (.3, 0., .4), (-.3, .7, 0.)])
def test_register_rejects_range_separated_if_model(name, rsh, isolated_registry):
    model = ifdft.get_functional(name)
    spec = ifdft.describe_functional(name)
    with pytest.raises(ValueError, match="omega must be zero"):
        ifdft.register_functional(replace(spec, rsh_coeff=rsh), aliases=("TEST_RSH",))
    assert ifdft.describe_functional(name) is spec
    assert ifdft.get_functional(name) is model
    with pytest.raises(KeyError):
        ifdft.describe_functional("TEST_RSH")


def test_range_separated_pyscf_density_source():
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    post = ifdft.IFPostRKS(mol, xc="ML25", density_xc="CAM-B3LYP")
    post.grids.atom_grid = (10, 14)
    result = post.kernel()
    assert result.converged_density
    assert result.density_mf.xc == "CAM-B3LYP"
    assert np.isfinite(result.e_tot)


@pytest.mark.parametrize("unrestricted", [False, True])
def test_global_hybrid_postscf_matches_direct_exchange_and_scf(
    unrestricted, isolated_registry, monkeypatch
):
    fraction = .3
    name = _register_global_hybrid("TEST_GLOBAL", fraction)
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g",
                spin=int(unrestricted), charge=int(unrestricted), verbose=0)
    method = ifdft.UIF if unrestricted else ifdft.RIF
    post_method = ifdft.IFPostUKS if unrestricted else ifdft.IFPostRKS
    source = method(mol, xc=name)
    source.grids.level = 0
    source.max_cycle = 0
    dm = source.get_init_guess()
    scf_energy = source.kernel(dm0=dm)
    factor = -.5 if unrestricted else -.25
    exchange = fraction * source.get_k(mol, dm)
    expected_exchange = factor * np.sum(dm * exchange.swapaxes(-1, -2))

    # An ordinary reference forces an independent value-only calculation;
    # the IF reference exercises the energy cache without rebuilding J/K.
    plain = (scf.UHF if unrestricted else scf.RHF)(mol)
    direct = post_method(plain, xc=name, dm=dm, grids=source.grids).kernel()
    np.testing.assert_allclose(direct.e_hf_exchange, expected_exchange, atol=1e-11, rtol=0)
    np.testing.assert_allclose(direct.e_tot, scf_energy, atol=1e-10, rtol=0)

    def fail_rebuild(*args, **kwargs):
        raise AssertionError("matching SCF exchange should be reused")

    with monkeypatch.context() as patch:
        patch.setattr("pyscf.ifdft.postscf._classical_energy_and_hf_exchange", fail_rebuild)
        cached = post_method(source, xc=name, dm=dm, grids=source.grids).kernel()
    np.testing.assert_allclose(cached.e_tot, direct.e_tot, atol=1e-10, rtol=0)
    np.testing.assert_allclose(cached.e_hf_exchange, expected_exchange, atol=1e-11, rtol=0)

    other = _register_global_hybrid("TEST_OTHER_GLOBAL", .1)
    changed = post_method(source, xc=other, dm=dm, grids=source.grids).kernel()
    fresh = post_method(plain, xc=other, dm=dm, grids=source.grids).kernel()
    np.testing.assert_allclose(changed.e_tot, fresh.e_tot, atol=1e-10, rtol=0)
