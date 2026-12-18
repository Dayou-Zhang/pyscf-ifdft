from dataclasses import fields

import numpy as np
import pytest

from pyscf import dft, gto, ifdft


def test_public_api_surface():
    assert {"ML25", "ML26", "MLX26", "MoE26"} <= set(ifdft.available_functionals())
    assert hasattr(ifdft, "RIF")
    assert hasattr(ifdft, "UIF")
    assert hasattr(ifdft, "IFPostRKS")
    assert hasattr(ifdft, "IFPostUKS")
    assert hasattr(ifdft, "IFModelSpec")
    assert hasattr(ifdft, "register_functional")
    assert hasattr(ifdft, "describe_functional")
    assert hasattr(ifdft, "mixers")
    result_fields = {field.name for field in fields(ifdft.IFDFTEnergyResult)}
    assert "e_hf_exchange" in result_fields


@pytest.mark.parametrize("name", [
    "MN15", "UNKNOWN_FUNCTIONAL",
])
def test_unknown_if_functional(name):
    with pytest.raises(KeyError, match="Unknown IF functional"):
        ifdft.get_functional(name)


def test_uif_public_api_xc():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    mf = ifdft.UIF(mol, xc="ML25")

    assert mf.if_xc == "ML25"
    assert mf.xc == "ML25"
    assert mf.if_model.name == "ML25"


def test_if_numint_hooks_use_if_model_metadata():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    mf = ifdft.UIF(mol, xc="ML25")
    ni = mf._numint

    assert ni._xc_type(mf.xc) == mf.if_model.xctype
    assert ni.libxc.xc_type(mf.xc) == mf.if_model.xctype
    np.testing.assert_allclose(
        ni.hybrid_coeff(mf.xc, spin=mol.spin), mf.if_model.hf_coeff,
        rtol=1e-6, atol=1e-12, equal_nan=False,
    )
    np.testing.assert_allclose(
        ni.libxc.hybrid_coeff(mf.xc, spin=mol.spin), mf.if_model.hf_coeff,
        rtol=1e-6, atol=1e-12, equal_nan=False,
    )
    np.testing.assert_allclose(ni.rsh_coeff(mf.xc), mf.if_model.rsh_coeff, rtol=0, atol=1e-12)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    np.testing.assert_allclose((omega, alpha), mf.if_model.rsh_coeff[:2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(hyb, mf.if_model.hf_coeff, rtol=1e-6, atol=1e-12, equal_nan=False)
    assert ni.nlc_coeff(mf.xc) == ()
    assert ni.libxc.is_nlc(mf.xc) is False


def test_postuks_public_api_xc():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    base = dft.UKS(mol, xc="MN15")
    post = ifdft.IFPostUKS(base, xc="ML25")

    assert post.if_xc == "ML25"
    assert post.if_model.name == "ML25"
    assert post.density_xc is None


@pytest.mark.parametrize("mf_cls", (ifdft.RIF, ifdft.UIF))
def test_if_scf_x2c_uses_pyscf_wrapper(mf_cls):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    mf = mf_cls(mol, xc="ML25")
    x2c_mf = mf.x2c()

    assert x2c_mf is not mf
    assert x2c_mf.if_model is mf.if_model
    assert getattr(x2c_mf, "with_x2c", None) is not None
    assert not hasattr(mf, "with_x2c")


@pytest.mark.parametrize(
    "post_cls, spin",
    ((ifdft.IFPostRKS, 0), (ifdft.IFPostUKS, 1)),
)
def test_if_postscf_x2c_generates_x2c_density(post_cls, spin):
    atom = "H 0 0 0; H 0 0 0.74" if spin == 0 else "Li 0 0 0"
    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    post = post_cls(mol, xc="ML25", density_xc="MN15").x2c()
    post.grids.level = 1

    result = post.kernel()

    assert post._x2c_enabled is True
    assert getattr(result.density_mf, "with_x2c", None) is not None
    assert np.isfinite(result.e_tot)


@pytest.mark.parametrize("post_cls", (ifdft.IFPostRKS, ifdft.IFPostUKS))
def test_if_postscf_x2c_keeps_fixed_density_semantics(post_cls):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=0, verbose=0)
    source = dft.RKS(mol, xc="MN15").run()
    post = post_cls(source, xc="ML25").x2c()

    result = post.kernel()

    assert result.density_mf is not source
    assert getattr(result.density_mf, "with_x2c", None) is not None
    assert not hasattr(source, "with_x2c")
    assert np.isfinite(result.e_tot)
