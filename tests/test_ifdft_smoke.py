import h5py
import numpy as np
import pytest
from pyscf import dft, gto, ifdft, lib
from pyscf.ifdft.postscf import _classical_energy_and_hf_exchange


@pytest.mark.parametrize(
    "post_cls, density_cls, atom, spin",
    (
        (ifdft.IFPostRKS, dft.RKS, "H 0 0 0; H 0 0 0.74", 0),
        (ifdft.IFPostUKS, dft.UKS, "Li 0 0 0", 1),
    ),
)
def test_if_postscf_writes_integrated_features_h5(
    tmp_path, post_cls, density_cls, atom, spin
):
    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    density_mf = density_cls(mol)
    feature_file = tmp_path / "features.h5"
    post = post_cls(
        density_mf,
        xc="ML25",
        dm=density_mf.get_init_guess(),
    )
    post.grids.level = 1
    assert post.run(feature_file=feature_file) is post
    result = post.results

    with h5py.File(feature_file, "r") as fh5:
        assert set(fh5) == {
            "e_classical",
            "ml25_features",
            "nelec",
        }
        features = fh5["ml25_features"]
        assert result.feature_version is None
        assert "feature_version" not in features.attrs
        np.testing.assert_allclose(features[()], result.features, rtol=0, atol=0)
        np.testing.assert_array_equal(
            features.attrs["feature_labels"].astype(str), result.feature_labels
        )
        assert fh5["e_classical"].shape == ()
        np.testing.assert_allclose(
            fh5["e_classical"][()], result.e_classical, rtol=0, atol=0, equal_nan=False
        )
        assert fh5["nelec"].shape == ()
        assert np.issubdtype(fh5["nelec"].dtype, np.integer)
        assert fh5["nelec"][()] == int(np.rint(result.nelec))
        assert np.isscalar(result.nelec)
        assert bool(features.attrs["spin_polarized"]) is post.spin_polarized
        assert "density_xc" not in features.attrs


@pytest.mark.parametrize("contents", ["empty", "text", "unrelated_hdf5", "existing_export"])
def test_feature_file_must_be_new_before_density_generation(tmp_path, monkeypatch, contents):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    feature_file = tmp_path / "features.h5"
    post = ifdft.IFPostRKS(mol, density_xc="MN15", feature_file=feature_file)
    if contents == "existing_export":
        post.grids.atom_grid = (10, 14)
        post.kernel()
    elif contents == "unrelated_hdf5":
        with h5py.File(feature_file, "x") as archive:
            archive["unrelated"] = 7
    else:
        feature_file.write_bytes(b"" if contents == "empty" else b"not an HDF5 file")
    original = feature_file.read_bytes()
    monkeypatch.setattr(post, "_resolve_density_source",
                        lambda **kw: pytest.fail("density generation started"))
    with pytest.raises(FileExistsError) as error:
        post.kernel()
    assert error.value.filename == str(feature_file)
    assert feature_file.read_bytes() == original


@pytest.mark.parametrize("stage", ["calculate", "write"])
def test_feature_file_removed_on_failure_and_retry_succeeds(tmp_path, monkeypatch, stage):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    path = tmp_path / "features.h5"
    post = ifdft.IFPostRKS(mol, dm=dft.RKS(mol).get_init_guess(), feature_file=path)
    post.grids.atom_grid = (10, 14)

    def fail_calculation(**kwargs):
        assert path.exists()
        raise RuntimeError("calculation failed")

    def fail_write(archive, result, **kwargs):
        archive["partial"] = 7
        raise RuntimeError("export failed")

    with monkeypatch.context() as patch:
        if stage == "calculate":
            patch.setattr(post, "_resolve_density_source", fail_calculation)
        else:
            patch.setattr("pyscf.ifdft.postscf._write_feature_file", fail_write)
        with pytest.raises(RuntimeError, match="failed"):
            post.kernel()
    assert not path.exists()
    assert post.results is None
    result = post.kernel()
    with h5py.File(path) as archive:
        assert "partial" not in archive
        np.testing.assert_allclose(archive["ml25_features"][()], result.features, rtol=0, atol=0)


def test_second_writer_stops_while_first_is_calculating(tmp_path, monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    path = tmp_path / "features.h5"
    first = ifdft.IFPostRKS(mol, dm=dft.RKS(mol).get_init_guess(), feature_file=path)
    first.grids.atom_grid = (10, 14)
    second = ifdft.IFPostRKS(mol, density_xc="MN15", feature_file=path)
    monkeypatch.setattr(second, "_resolve_density_source",
                        lambda **kw: pytest.fail("second calculation started"))
    resolve = first._resolve_density_source

    def resolve_during_export(**kwargs):
        with pytest.raises(FileExistsError):
            second.kernel()
        return resolve(**kwargs)

    monkeypatch.setattr(first, "_resolve_density_source", resolve_during_export)
    result = first.kernel()
    with h5py.File(path) as archive:
        np.testing.assert_allclose(archive["ml25_features"][()], result.features, rtol=0, atol=0)


def test_explicit_feature_export_with_in_memory_pyscf_scratch(tmp_path):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    path = tmp_path / "features.h5"
    post = ifdft.IFPostRKS(mol, dm=dft.RKS(mol).get_init_guess(), feature_file=path)
    post.grids.atom_grid = (10, 14)
    with lib.temporary_env(lib.param, H5F_WRITE_KWARGS={"driver": "core", "backing_store": False}):
        result = post.kernel()
        before = path.read_bytes()
        with pytest.raises(FileExistsError):
            post.kernel()
        assert path.read_bytes() == before
    with h5py.File(path) as archive:
        np.testing.assert_allclose(archive["ml25_features"][()], result.features, rtol=0, atol=0)


def test_if_postscf_smoke():
    mol = gto.M(
        atom="O 0 0 0; H 0 0 0.958; H 0 0.926 -0.239",
        basis="sto-3g",
        spin=0,
        verbose=0,
    )

    mf = dft.UKS(mol, xc="MN15").run()
    post = ifdft.IFPostUKS(mol, xc="ML25", density_xc="MN15")
    assert post.grids is not None
    post.grids.level = 1
    dm = post.make_rdm1(mf.mo_coeff, mf.mo_occ)
    assert dm.shape[0] == 2
    assert dm.shape[1] == dm.shape[2]
    assert np.isfinite(ifdft.IFPostUKS(mol, xc="ML25", density_xc="MN15", grids=post.grids).kernel(dm=dm).e_tot)

    fixed = ifdft.IFPostUKS(mf, xc="ML25").kernel()
    assert np.isfinite(fixed.e_tot)
    assert fixed.density_mf is mf
    assert not np.allclose(fixed.e_hf_exchange, 0.0, rtol=0, atol=1e-12)

    generated = ifdft.IFPostUKS(mol, xc="ML25", density_xc="MN15").kernel()
    assert np.isfinite(generated.e_tot)
    assert generated.density_xc == "MN15"
    assert generated.converged_density is True


@pytest.mark.parametrize(
    "mf_cls, post_cls, atom, spin",
    (
        (ifdft.RIF, ifdft.IFPostRKS, "H 0 0 0; H 0 0 0.74", 0),
        (ifdft.UIF, ifdft.IFPostUKS, "Li 0 0 0", 1),
    ),
)
@pytest.mark.parametrize("functional", ["ML25", "ML26", "MLX26"])
def test_if_postscf_matches_if_scf_for_fixed_density(
    mf_cls, post_cls, atom, spin, functional, monkeypatch
):
    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    mf = mf_cls(mol, xc=functional)
    mf.grids.level = mf.nlcgrids.level = 1
    e_scf = mf.kernel()
    assert mf.converged
    density = np.array(mf.make_rdm1(), copy=True)

    def no_scf(*args, **kwargs):
        raise AssertionError("Fixed-density evaluation must not rerun the source SCF")

    monkeypatch.setattr(mf, "kernel", no_scf)
    post = post_cls(mf, xc=functional, grids=mf.grids, nlcgrids=mf.nlcgrids)
    for _ in range(2):
        result = post.kernel()
        assert result.density_mf is mf
        assert result.density_xc is None
        assert result.converged_density is True
        np.testing.assert_allclose(result.e_tot, e_scf, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(mf.make_rdm1(), density, rtol=0, atol=0)


def test_if_postscf_rdm1_from_restricted_mo():
    mol = gto.M(
        atom="O 0 0 0; H 0 0 0.958; H 0 0.926 -0.239",
        basis="sto-3g",
        spin=0,
        verbose=0,
    )

    mf = dft.RKS(mol, xc="MN15").run()
    post = ifdft.IFPostUKS(mol, xc="ML25")
    dm = post.make_rdm1(mf.mo_coeff, mf.mo_occ)

    assert dm.shape[0] == 2
    assert np.allclose(dm[0], dm[1])
    assert np.isfinite(post.kernel(dm=dm).e_tot)


def test_if_postscf_classical_energy_matches_hf_summary():
    mol = gto.M(
        atom="O 0 0 0; H 0 0 0.958; H 0 0.926 -0.239",
        basis="sto-3g",
        spin=0,
        verbose=0,
    )

    density = dft.UKS(mol, xc="MN15").run()
    post = ifdft.IFPostUKS(mol, xc="ML25")
    res = post.kernel(dm=density.make_rdm1())

    hf = dft.UKS(mol, xc="HF")
    hf.energy_tot(density.make_rdm1())
    summary = hf.scf_summary
    expected_classical = summary["nuc"] + summary["e1"] + summary["coul"]
    expected_exchange = post.if_model.hf_coeff * summary["exc"]

    assert np.allclose(res.e_classical, expected_classical)
    assert np.allclose(res.e_hf_exchange, expected_exchange)


def test_if_postscf_classical_energy_with_zero_exchange():
    mol = gto.M(atom="Li 0 0 0", basis="sto-3g", spin=1, verbose=0)
    template = dft.UKS(mol)
    dm = template.get_init_guess()
    total_dm = dm.sum(axis=0)
    coulomb = template.get_j(mol, total_dm)
    expected = (mol.energy_nuc() + np.einsum("ij,ji", total_dm, template.get_hcore())
                + .5 * np.einsum("ij,ji", total_dm, coulomb))
    e_classical, e_hf_exchange = _classical_energy_and_hf_exchange(
        mol, dm, True, template=template, hf_coeff=0.0
    )
    np.testing.assert_allclose(e_classical, expected, rtol=0, atol=1e-10, equal_nan=False)
    np.testing.assert_allclose(e_hf_exchange, 0.0, rtol=0, atol=1e-12)
