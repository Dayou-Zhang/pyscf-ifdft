import numpy as np
import pytest
from pyscf import gto, ifdft, lib
from pyscf.ifdft._density import validated_density


def clear_reference(mf):
    mf._numint._if_reference_state = None
    if hasattr(mf._numint.ifxc, "_nonlocal_cache"):
        mf._numint.ifxc._nonlocal_cache = None


@pytest.mark.parametrize("spin", [0, 1])
def test_density_metadata_is_validated_without_mutation(spin):
    rng = np.random.default_rng(811)
    shape = (2, 5, 5) if spin else (5, 5)
    coeff = rng.normal(size=shape)
    occ = np.asarray([[1, .8, .2, 0, 0], [1, .4, 0, 0, 0]] if spin else [2, 1.7, .2, 0, 0])
    dm = lib.tag_array((coeff * occ[..., None, :]) @ coeff.swapaxes(-1, -2),
                       mo_coeff=coeff, mo_occ=occ)
    actual = validated_density(dm)
    np.testing.assert_allclose(actual, dm, rtol=0, atol=0)
    assert hasattr(actual, "mo_coeff")
    changed = lib.tag_array(np.asarray(dm) + .001 * np.eye(5),
                            mo_coeff=coeff, mo_occ=occ)
    assert hasattr(changed, "mo_coeff")
    assert not hasattr(validated_density(changed), "mo_coeff")
    assert changed.mo_coeff is coeff
    assert not hasattr(validated_density(np.asarray(dm)), "mo_coeff")
    malformed = lib.tag_array(np.asarray(dm), mo_coeff=coeff[..., :3], mo_occ=occ)
    assert not hasattr(validated_density(malformed), "mo_coeff")


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML25", "ML26"])
def test_scf_tagged_and_plain_densities_agree(method, functional, monkeypatch):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = method(mol, xc=functional)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    seen = []
    original = mf._numint._gen_rho_evaluator
    def record(mol, density, *args, **kwargs):
        seen.append(hasattr(density, "mo_coeff"))
        return original(mol, density, *args, **kwargs)
    monkeypatch.setattr(mf._numint, "_gen_rho_evaluator", record)
    tagged = mf.get_veff(dm=dm)
    assert any(seen)
    for density in (np.asarray(dm), dm + 1e-4 * np.eye(mol.nao_nr())):
        mf._numint._if_reference_state = None
        plain = mf.get_veff(dm=np.asarray(density))
        actual = mf.get_veff(dm=density)
        np.testing.assert_allclose(actual, plain, atol=2e-9, rtol=2e-9)
        np.testing.assert_allclose(actual.exc, plain.exc, rtol=0, atol=2e-10, equal_nan=False)
    baseline = mf.get_veff(dm=np.asarray(dm))
    np.testing.assert_allclose(tagged, baseline, atol=2e-9, rtol=2e-9)


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML25", "ML26"])
@pytest.mark.parametrize("tier", ["compact", "derivatives", "ao"])
def test_replay_preserves_potential_energy_and_density(method, functional, tier):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = method(mol, xc=functional, if_quadrature_cache="off")
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    before = np.array(dm)
    expected = mf.get_veff(dm=dm)
    clear_reference(mf)
    mf.if_quadrature_cache = "auto"
    mf._numint._if_quadrature_level = tier
    actual = mf.get_veff(dm=dm)
    stats = mf._numint.last_timing
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    np.testing.assert_allclose(dm, before, rtol=0, atol=0)
    assert 0 < stats["cache_bytes"] <= stats["cache_budget_bytes"]
    assert stats["cache_peak_bytes"] <= stats["cache_budget_bytes"]


@pytest.mark.parametrize("functional", ["ML25", "ML26"])
@pytest.mark.parametrize("failure", ["compact", "ao"])
def test_cache_allocation_failure_falls_back_exactly(functional, failure, monkeypatch):
    from pyscf.ifdft import _quadrature
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc=functional, if_quadrature_cache="off")
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    expected = mf.get_veff(dm=dm)
    clear_reference(mf)
    def reject(*args, **kwargs):
        raise MemoryError("simulated cache allocation failure")
    monkeypatch.setattr(_quadrature, "_allocate" if failure == "compact" else "_own_array", reject)
    mf.if_quadrature_cache = "auto"
    mf._numint._if_quadrature_level = "ao"
    actual = mf.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    assert mf._numint.last_timing["cache_allocation_failures"] > 0


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
def test_replay_configuration(method):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = method(mol)
    assert mf.if_quadrature_cache == "auto"
    assert "if_quadrature_cache" in mf._keys
    for value in (True, 1, None, "on", "disk"):
        with pytest.raises(ValueError, match="if_quadrature_cache"):
            method(mol, if_quadrature_cache=value)
        with pytest.raises(ValueError, match="if_quadrature_cache"):
            mf.if_quadrature_cache = value
    mf.if_quadrature_cache = "off"
    assert mf.copy().if_quadrature_cache == "off"
    assert mf.as_scanner().if_quadrature_cache == "off"


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML25", "ML26"])
@pytest.mark.parametrize("fail_at", [None, 8])
def test_replay_different_partitions_and_late_allocation_failure(method, functional, fail_at, monkeypatch):
    import weakref
    from pyscf.ifdft import _quadrature
    from pyscf.dft import numint
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = method(mol, xc=functional, if_quadrature_cache="off")
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    expected = mf.get_veff(dm=dm)
    original = mf._numint.block_loop
    calls = [0]
    def blocks(*args, **kwargs):
        calls[0] += 1
        kwargs["blksize"] = numint.BLKSIZE * (2 if calls[0] % 2 else 3)
        return original(*args, **kwargs)
    monkeypatch.setattr(mf._numint, "block_loop", blocks)
    own = _quadrature._own_array
    copies = [0]
    retained = []
    def fail_late(array):
        copies[0] += 1
        if copies[0] == fail_at:
            raise MemoryError("failure after several owned blocks")
        result = own(array)
        retained.append(weakref.ref(result))
        return result
    monkeypatch.setattr(_quadrature, "_own_array", fail_late)
    drop = _quadrature.QuadratureWorkspace._drop_ao
    def check_release(workspace):
        drop(workspace)
        assert all(reference() is None for reference in retained)
    monkeypatch.setattr(_quadrature.QuadratureWorkspace, "_drop_ao", check_release)
    mf.if_quadrature_cache = "auto"
    mf._numint._if_quadrature_level = "ao"
    clear_reference(mf)
    actual = mf.get_veff(dm=dm)
    assert copies[0] == 8 if fail_at else copies[0] > 8
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    assert mf._numint.last_timing.get("cache_allocation_failures", 0) == int(fail_at is not None)


@pytest.mark.parametrize("memory", [0, -1, .001, .1])
def test_workspace_budget_and_owned_buffers(memory):
    from pyscf.ifdft._quadrature import QuadratureWorkspace
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol)
    mf.grids.level = 0
    mf.initialize_grids()
    q = QuadratureWorkspace(mf._numint, mol, mf.grids, (mf.get_init_guess(),),
                            max_memory=memory, cache=True)
    q.enable_ao()
    assert q.allocated <= max(0, memory) * 1e6
    assert q.max_memory >= 0


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML25", "ML26"])
def test_fractional_and_stale_orbitals_with_replay(method, functional):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = method(mol, xc=functional)
    mf.grids.level = mf.nlcgrids.level = 0
    _, coeff = mf._eigh(mf.get_hcore(), mf.get_ovlp())
    occ = np.zeros(mol.nao_nr())
    occ[:3] = [1.8, 1.7, .5]
    if method is ifdft.UIF:
        coeff = np.asarray([coeff, coeff])
        occ = np.asarray([occ * .6, occ * .4])
    plain = (coeff * occ[..., None, :]) @ coeff.swapaxes(-1, -2)
    for delta in (0, 1e-4):
        dm = lib.tag_array(plain + delta * np.eye(mol.nao_nr()), mo_coeff=coeff, mo_occ=occ)
        before = np.array(dm)
        mf.if_quadrature_cache = "off"
        clear_reference(mf)
        expected = mf.get_veff(dm=np.asarray(dm))
        mf.if_quadrature_cache = "auto"
        clear_reference(mf)
        actual = mf.get_veff(dm=dm)
        np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
        np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
        np.testing.assert_allclose(dm, before, rtol=0, atol=0)
        assert dm.mo_coeff is coeff


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML25", "ML26"])
def test_replay_preserves_scf_and_response(method, functional):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    results = []
    for cache in ("off", "auto"):
        mf = method(mol, xc=functional, if_quadrature_cache=cache)
        mf.grids.level = mf.nlcgrids.level = 0
        mf.conv_tol = 1e-9
        mf.max_cycle = 150
        energy = mf.kernel()
        assert mf.converged
        dm = mf.make_rdm1()
        trial = np.ones_like(dm) * .01
        results.append((energy, mf.gen_response(hermi=1)(trial),
                        mf.stability(return_status=True)[2]))
    off, auto = results
    np.testing.assert_allclose(auto[0], off[0], rtol=0, atol=2e-10, equal_nan=False)
    np.testing.assert_allclose(auto[1], off[1], atol=2e-9, rtol=2e-9)
    assert auto[2] == off[2]


@pytest.mark.parametrize("fail_at", [2, 4])
def test_failed_ml26_compact_tier_releases_partial_allocation(fail_at, monkeypatch):
    from pyscf.ifdft import _quadrature
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc="ML26", if_quadrature_cache="off")
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    expected = mf.get_veff(dm=dm)
    allocate = _quadrature._allocate
    calls = [0]
    def fail(shape):
        calls[0] += 1
        if calls[0] == fail_at:
            raise MemoryError("incomplete compact tier")
        return allocate(shape)
    monkeypatch.setattr(_quadrature, "_allocate", fail)
    clear_reference(mf)
    mf.if_quadrature_cache = "auto"
    actual = mf.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    stats = mf._numint.last_timing
    assert stats["cache_allocation_failures"] == 1
    assert stats["cache_bytes"] <= stats["cache_budget_bytes"]
    assert stats["cache_peak_bytes"] <= stats["cache_budget_bytes"]


@pytest.mark.parametrize("functional", ["ML25", "ML26"])
def test_low_memory_potential_uses_exact_streaming(functional):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc=functional, if_quadrature_cache="off")
    mf.grids.level = mf.nlcgrids.level = 0
    dm = mf.get_init_guess()
    expected = mf.get_veff(dm=dm)
    clear_reference(mf)
    mf.if_quadrature_cache = "auto"
    mf.max_memory = 0
    actual = mf.get_veff(dm=dm)
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(actual.exc, expected.exc, rtol=0, atol=2e-10, equal_nan=False)
    assert mf._numint.last_timing["cache_bytes"] == 0
    assert mf._numint.last_timing["cache_budget_bytes"] == 0
