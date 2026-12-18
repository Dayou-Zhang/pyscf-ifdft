import numpy as np
import pytest
from pyscf import gto, ifdft

def small_method(functional, unrestricted=False):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = (ifdft.UIF if unrestricted else ifdft.RIF)(mol, xc=functional)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.conv_tol = 1e-9
    mf.max_cycle = 100
    return mf


@pytest.mark.parametrize("functional", ["ML25", "ML26", "MLX26", "MoE26"])
@pytest.mark.parametrize("unrestricted", [False, True])
def test_scf_uses_exact_current_density_potentials(functional, unrestricted, monkeypatch):
    mf = small_method(functional, unrestricted)
    evaluate = mf.get_veff
    seen = []

    def checked(mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        actual = evaluate(mol, dm, dm_last, vhf_last, hermi)
        # Recompute from scratch at the same density, without incremental J/K
        # or retained IF/VV10 reference data. Every SCF build must be exact.
        mf._numint._if_reference_state = None
        if hasattr(mf._numint.ifxc, "_nonlocal_cache"):
            mf._numint.ifxc._nonlocal_cache = None
        expected = evaluate(mol, dm, hermi=hermi)
        np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
        np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-9, equal_nan=False)
        seen.append(1)
        return actual

    monkeypatch.setattr(mf, "get_veff", checked)
    energy = mf.kernel()
    assert mf.converged
    assert len(seen) >= mf.cycles
    dm = mf.make_rdm1()
    np.testing.assert_allclose(mf.energy_tot(dm=dm), energy, atol=2e-10, rtol=0)
    fock = mf.get_fock(dm=dm)
    assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)) < np.sqrt(mf.conv_tol)


@pytest.mark.parametrize("entry", ["kernel", "scf", "run"])
def test_standard_scf_entry_points(entry):
    mf = small_method("ML25")
    result = getattr(mf, entry)()
    assert mf.converged
    if entry == "run":
        assert result is mf
    else:
        np.testing.assert_allclose(result, mf.e_tot, rtol=0, atol=2e-10, equal_nan=False)


def test_inplace_grid_and_basis_changes_invalidate_reference():
    mf = small_method("ML26")
    mf.kernel()
    ni, dm = mf._numint, mf.make_rdm1()
    assert ni._matching_reference_state(mf.mol, mf.grids, dm, spin=0, nlcgrids=mf.nlcgrids)
    exponent = int(mf.mol._bas[0, gto.PTR_EXP])
    mf.mol._env[exponent] += 0.1
    assert ni._matching_reference_state(mf.mol, mf.grids, dm, spin=0) is None
    mf.mol._env[exponent] -= 0.1
    mf.nlcgrids.weights[0] += 0.1
    assert ni._matching_reference_state(mf.mol, mf.grids, dm, spin=0, nlcgrids=mf.nlcgrids) is None
    mf.grids.weights[1] += 0.1
    assert ni._matching_reference_state(mf.mol, mf.grids, dm, spin=0) is None


def test_ml26_low_memory_fallback():
    mf = small_method("ML26")
    mf.kernel()
    dm = mf.make_rdm1()
    expected = mf.get_veff(dm=dm)
    mf._numint._if_reference_state = None
    mf._numint.ifxc._nonlocal_cache = None
    mf.max_memory = 0
    actual = mf.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-9, equal_nan=False)
    assert mf._numint.ifxc._nonlocal_cache is None


def test_conv_check_false_keeps_exact_potentials():
    mf = small_method("ML25")
    mf.conv_check = False
    mf.kernel()
    assert mf.converged
    fock = mf.get_fock(dm=mf.make_rdm1())
    assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)) < np.sqrt(mf.conv_tol)


@pytest.mark.parametrize("instance", [False, True])
def test_custom_diis_is_preserved(instance):
    from pyscf.scf import diis
    calls = []
    class CustomDIIS(diis.CDIIS):
        def update(self, *args, **kwargs):
            calls.append(1)
            return super().update(*args, **kwargs)
    mf = small_method("ML25")
    if instance:
        mf.diis = CustomDIIS(mf)
    else:
        mf.DIIS = CustomDIIS
    mf.kernel()
    assert mf.converged
    assert calls
