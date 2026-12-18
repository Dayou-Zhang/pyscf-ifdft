"""Composite direct-SCF JK increments preserve the full current-density chain."""

import numpy as np
import pytest
from pyscf import gto, ifdft, lib


def small_method(method, monkeypatch, *, functional="ML26", only_dfj=None):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = method(mol, xc=functional)
    if only_dfj is not None:
        mf = mf.density_fit(auxbasis="weigend", only_dfj=only_dfj)
    # Exercise the actual direct integral builder on a small numerical case.
    # These grids and basis are not used for timing measurements.
    monkeypatch.setattr(mf, "_is_mem_enough", lambda: False)
    mf.grids.atom_grid = mf.nlcgrids.atom_grid = (10, 14)
    original = mf.get_jk
    calls = []

    def record(mol=None, dm=None, *args, **kwargs):
        calls.append(dm)
        return original(mol, dm, *args, **kwargs)

    monkeypatch.setattr(mf, "get_jk", record)
    return mf, calls


def assert_same_potential(actual, expected):
    for left, right in ((actual, expected), (actual.vj, expected.vj),
                        (actual.vk, expected.vk), (actual.exc, expected.exc),
                        (actual.ecoul, expected.ecoul)):
        np.testing.assert_allclose(left, right, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML26", "MLX26", "MoE26"])
@pytest.mark.parametrize("only_dfj", [None, True])
def test_incremental_jk_uses_density_difference_and_raw_exchange(
    method, functional, only_dfj, monkeypatch
):
    mf, calls = small_method(method, monkeypatch, functional=functional, only_dfj=only_dfj)
    dm0 = mf.get_init_guess()
    previous = mf.get_veff(dm=dm0)
    assert mf._eri is None
    rng = np.random.default_rng(100)
    for scale in (.001, .002, .003):
        direction = rng.normal(size=dm0.shape)
        direction += direction.swapaxes(-1, -2)
        dm = np.asarray(dm0) + scale * direction
        saved = (np.array(previous), previous.vj.copy(), previous.vk.copy())
        actual = mf.get_veff(dm=dm, dm_last=dm0, vhf_last=previous)
        np.testing.assert_allclose(calls[-1], dm - dm0, rtol=0, atol=0)
        assert not hasattr(calls[-1], "mo_coeff")
        for before, after in zip(saved, (previous, previous.vj, previous.vk)):
            np.testing.assert_allclose(before, after, rtol=0, atol=0)
        features = mf._numint.last_feat_e.copy()
        mf._invalidate_if_caches()
        expected = mf.get_veff(dm=dm)
        np.testing.assert_allclose(calls[-1], dm, rtol=0, atol=0)
        assert_same_potential(actual, expected)
        np.testing.assert_allclose(features, mf._numint.last_feat_e, atol=2e-10, rtol=2e-10)
        dm0, previous = dm, actual


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("reason", ["direct_off", "incore", "missing_tags", "wrong_density", "hermi"])
def test_incremental_jk_falls_back_to_full_build(method, reason, monkeypatch):
    mf, calls = small_method(method, monkeypatch)
    dm0 = mf.get_init_guess()
    previous = mf.get_veff(dm=dm0)
    dm = np.asarray(dm0) + .001 * np.eye(mf.mol.nao)
    hermi = 1
    if reason == "direct_off":
        mf.direct_scf = False
    elif reason == "incore":
        mf._eri = mf.mol.intor("int2e", aosym="s8")
    elif reason == "missing_tags":
        previous = lib.tag_array(np.asarray(previous), vj=previous.vj, vk=previous.vk)
    elif reason == "wrong_density":
        # A caller may mutate its baseline array after the old potential build.
        dm0 = np.asarray(dm0) + .01 * np.eye(mf.mol.nao)
    else:
        hermi = 0
    actual = mf.get_veff(dm=dm, dm_last=dm0, vhf_last=previous, hermi=hermi)
    np.testing.assert_allclose(calls[-1], dm, rtol=0, atol=0)
    mf._invalidate_if_caches()
    expected = mf.get_veff(dm=dm, hermi=hermi)
    assert_same_potential(actual, expected)


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("change", ["only_dfj", "geometry", "tolerance"])
def test_incremental_jk_rejects_changed_integral_reference(method, change, monkeypatch):
    mf, calls = small_method(method, monkeypatch, only_dfj=True if change == "only_dfj" else None)
    dm0 = mf.get_init_guess()
    previous = mf.get_veff(dm=dm0)
    dm = np.asarray(dm0) + .001 * np.eye(mf.mol.nao)
    if change == "only_dfj":
        mf.only_dfj = False
        # Keep direct_scf enabled to check provenance, not the policy switch.
        assert mf.direct_scf
    elif change == "geometry":
        mf.reset(mf.mol.set_geom_("Li 0 0 0; H 0 0 1.7", inplace=False))
    else:
        mf.direct_scf_tol *= .1
    actual = mf.get_veff(dm=dm, dm_last=dm0, vhf_last=previous)
    np.testing.assert_allclose(calls[-1], dm, rtol=0, atol=0)
    mf._invalidate_if_caches()
    expected = mf.get_veff(dm=dm)
    assert_same_potential(actual, expected)


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
def test_df_jk_keeps_full_density_orbital_shortcut(method, monkeypatch):
    mf, calls = small_method(method, monkeypatch, only_dfj=False)
    mf.kernel()
    assert mf.converged
    assert not mf.direct_scf
    dm = mf.make_rdm1()
    previous = mf.get_veff(dm=dm)
    mf.get_veff(dm=dm, dm_last=dm, vhf_last=previous)
    np.testing.assert_allclose(calls[-1], dm, rtol=0, atol=0)
    assert hasattr(calls[-1], "mo_coeff")


@pytest.mark.parametrize("method", [ifdft.RIF, ifdft.UIF])
@pytest.mark.parametrize("functional", ["ML26", "MLX26", "MoE26"])
def test_direct_scf_incremental_and_full_builds_converge_equally(method, functional, monkeypatch):
    energies = []
    for incremental in (False, True):
        mf, calls = small_method(method, monkeypatch, functional=functional)
        mf.direct_scf = incremental
        mf.conv_tol = 1e-11
        energies.append(mf.kernel())
        assert mf.converged
        assert mf._eri is None
        final_dm = np.asarray(mf.make_rdm1())
        if incremental:
            assert any(np.linalg.norm(dm) < .01 * np.linalg.norm(final_dm) for dm in calls)
        else:
            assert all(np.linalg.norm(dm) > .1 * np.linalg.norm(final_dm) for dm in calls)
    np.testing.assert_allclose(*energies, atol=2e-10, rtol=0)
