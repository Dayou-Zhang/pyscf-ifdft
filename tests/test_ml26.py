from dataclasses import replace

import h5py
import numpy as np
import pytest
from pyscf import dft, gto, ifdft, scf

from pyscf.ifdft.features import build_context
from pyscf.ifdft.functionals import ml26 as ml26_mod
from pyscf.ifdft.mixers import LinearMixer
from pyscf.ifdft.models import IFContext


ML26_EXTRA_LABELS = (
    "r35_2_beta0p1_local_hybrid",
    "r35_2_beta0p1_b05",
    "r35_2_beta0p2_local_hybrid",
    "r35_2_beta0p2_b05",
    "r35_2_beta1p0_local_hybrid",
    "r35_2_beta1p0_b05",
    "r35_2_beta3p0_local_hybrid",
    "r35_2_beta3p0_b05",
    "cs1_same_spin_1",
    "cs1_same_spin_2",
    "cs1_opposite_spin",
    "vv10",
    "e_hf_exchange",
)


def _small_grids(mol):
    grids = dft.Grids(mol)
    grids.level = 0
    grids.prune = None
    return grids


def _small_scf(mf):
    mf.grids.level = 0
    mf.grids.prune = None
    mf.nlcgrids.level = 0
    mf.nlcgrids.prune = None
    mf.conv_tol = 1e-9
    return mf


def test_ml26_registration_metadata_labels_and_derivative_contract():
    spec = ifdft.describe_functional("MGGA_XC_ML26")
    model = ifdft.get_functional("ML26")

    assert spec.name == "ML26"
    assert spec.feature_set == "ml26"
    np.testing.assert_allclose(spec.hf_coeff, 0.0, rtol=0, atol=1e-12)
    assert spec.supports_scf is True
    assert spec.supports_gradients is False
    assert spec.supports_response is True
    assert model.supports_scf is True
    assert model.nfeatures == 79
    assert model.feature_labels[:66] == ifdft.get_functional("ML25").feature_labels
    assert model.feature_labels[66:] == ML26_EXTRA_LABELS
    assert model.backend.info.max_deriv_order == 0

    result = model.evaluate(np.zeros(79), order=1, need_energy=True)
    np.testing.assert_allclose(result.energy, 0.0071464477572750484, rtol=0, atol=1e-14)
    assert result.gradient.shape == (79,)
    assert np.all(np.isfinite(result.gradient))
    assert result.hessian is None
    second = model.evaluate(np.zeros(79), order=2, need_energy=False)
    assert second.gradient.shape == (79,)
    assert second.hessian.shape == (79, 79)
    np.testing.assert_allclose(second.hessian, second.hessian.T, atol=1e-13)
    with pytest.raises(NotImplementedError, match="private"):
        model.backend.eval_weighted_first_derivatives(
            np.zeros((5, 1)), np.ones(1), np.zeros(79), spin=0
        )


def test_ml26_native_model_and_onnx_golden_energy():
    normalized = np.linspace(-1.5, 0.75, 79)
    context = IFContext(
        mol=object(), spin_polarized=False, nelec=7, grids=None
    )
    result = ifdft.get_functional("ML26").evaluate(
        normalized * 7.0,
        order=0,
        need_energy=True,
        context=context,
    )
    np.testing.assert_allclose(result.energy, -80.60368404948929, rtol=0, atol=1e-12)

    no_energy = ifdft.get_functional("ML26").evaluate(
        normalized,
        order=0,
        need_energy=False,
        context=context,
    )
    assert no_energy.energy is None


@pytest.mark.parametrize("mf_cls", (ifdft.RIF, ifdft.UIF))
def test_ml26_rejects_unavailable_properties(mf_cls):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = mf_cls(mol, xc="ML26")

    for method in (mf, mf.density_fit()):
        for factory in (method.nuc_grad_method, method.Gradients, method.TDA, method.TDDFT):
            with pytest.raises(NotImplementedError):
                factory()


@pytest.mark.parametrize("nelec", [1.0, 3.0, 11.0])
def test_ml26_mixer_gradient_matches_centered_energy_difference(nelec):
    rng = np.random.default_rng(2601 + int(nelec))
    features = rng.normal(size=79)
    direction = rng.normal(size=79)
    context = IFContext(
        mol=object(), spin_polarized=False, nelec=nelec, grids=None
    )
    model = ifdft.get_functional("ML26")
    result = model.evaluate(
        features, order=1, need_energy=True, context=context
    )
    step = 2e-6
    plus = model.evaluate(
        features + step * direction,
        order=0,
        need_energy=True,
        context=context,
    ).energy
    minus = model.evaluate(
        features - step * direction,
        order=0,
        need_energy=True,
        context=context,
    ).energy
    finite_difference = (plus - minus) / (2.0 * step)
    np.testing.assert_allclose(
        np.dot(result.gradient, direction), finite_difference, rtol=2e-7, atol=2e-8, equal_nan=False
    )


@pytest.mark.parametrize("nelec", [1.0, 7.0])
def test_ml26_mixer_hessian_matches_centered_gradient_difference(nelec):
    rng = np.random.default_rng(2660 + int(nelec))
    features = rng.normal(size=79)
    direction = rng.normal(size=79)
    context = IFContext(
        mol=object(), spin_polarized=True, nelec=nelec, grids=None
    )
    model = ifdft.get_functional("ML26")
    result = model.evaluate(
        features, order=2, need_energy=False, context=context
    )
    step = 2e-5
    plus = model.evaluate(
        features + step * direction,
        order=1,
        need_energy=False,
        context=context,
    ).gradient
    minus = model.evaluate(
        features - step * direction,
        order=1,
        need_energy=False,
        context=context,
    ).gradient
    finite_difference = (plus - minus) / (2.0 * step)
    np.testing.assert_allclose(
        result.hessian @ direction,
        finite_difference,
        rtol=2e-7,
        atol=2e-8,
    )


@pytest.mark.parametrize("beta", ml26_mod._BETAS)
def test_ml26_r35_analytic_derivatives_match_pointwise_differences(beta):
    rng = np.random.default_rng(2626 + int(10 * beta))
    rho = np.zeros((2, 7, 4))
    rho[:, 0] = rng.uniform(0.15, 0.9, size=(2, 4))
    rho[:, 1:4] = rng.normal(scale=0.2, size=(2, 3, 4))
    rho[:, 5] = rng.uniform(0.1, 0.8, size=(2, 4))
    rho[:, 6] = rng.normal(scale=0.3, size=(2, 4))
    direction = rng.normal(size=(2, 6, 4))
    rho_direction = np.zeros_like(rho)
    rho_direction[:, :4] = direction[:, :4]
    rho_direction[:, 5] = direction[:, 4]
    rho_direction[:, 6] = direction[:, 5]

    local, b05, dlocal, db05 = ml26_mod._r35_values_and_derivatives(
        rho, beta
    )
    expected_local, expected_b05 = ml26_mod._r35_values(rho, beta)
    np.testing.assert_allclose(local, expected_local, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(b05, expected_b05, rtol=2e-14, atol=2e-14)

    step = 1e-6
    plus = ml26_mod._r35_values(rho + step * rho_direction, beta)
    minus = ml26_mod._r35_values(rho - step * rho_direction, beta)
    fd_local = (plus[0] - minus[0]) / (2.0 * step)
    fd_b05 = (plus[1] - minus[1]) / (2.0 * step)
    np.testing.assert_allclose(
        np.sum(dlocal * direction, axis=1),
        fd_local,
        rtol=2e-6,
        atol=2e-8,
    )
    np.testing.assert_allclose(
        np.sum(db05 * direction, axis=(0, 1)),
        fd_b05,
        rtol=2e-6,
        atol=2e-8,
    )


def test_ml26_r35_clamped_branches_have_zero_derivatives():
    rho = np.zeros((2, 7, 2))
    rho[:, 0] = 0.5e-10
    rho[:, 1] = 0.1
    rho[:, 5] = 0.5e-10
    rho[:, 6] = 0.5e-10
    _, _, dlocal, db05 = ml26_mod._r35_values_and_derivatives(rho, 0.2)
    for derivative_slot in (0, 4, 5):
        np.testing.assert_allclose(
            dlocal[:, derivative_slot], np.zeros((2, 2)), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            db05[:, derivative_slot], np.zeros((2, 2)), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("beta", ml26_mod._BETAS)
def test_ml26_r35_hessian_direction_matches_complex_step_oracle(beta):
    rng = np.random.default_rng(3526 + int(10 * beta))
    rho = np.zeros((2, 7, 8))
    rho[:, 0] = rng.uniform(0.15, 0.9, size=(2, 8))
    rho[:, 1:4] = rng.normal(scale=0.2, size=(2, 3, 8))
    rho[:, 5] = rng.uniform(0.1, 0.8, size=(2, 8))
    rho[:, 6] = rng.uniform(0.05, 0.4, size=(2, 8))
    rho[1, 6] *= -1.0
    direction = rng.normal(scale=0.1, size=rho.shape)
    direction[:, 4] = 0.0

    # Representative inactive branches.  Directions in variables with tiny
    # thresholds stay on the same side of the branch for the finite difference.
    rho[:, 0, 0] = 0.5e-10
    direction[:, 0, 0] = 1e-12
    rho[:, 5, 1] = 0.5e-10
    direction[:, 5, 1] = 1e-12
    rho[0, 6, 2], rho[1, 6, 2] = 0.5e-10, -0.5e-10
    direction[:, 6, 2] = 1e-12
    rho[:, 1:4, 3] = 0.0

    actual = ml26_mod._r35_hessian_direction(rho, direction, beta)
    complex_step = 1e-20
    complex_result = ml26_mod._r35_values_and_derivatives(
        rho + 1j * complex_step * direction, beta
    )
    expected = tuple(
        np.imag(derivative) / complex_step
        for derivative in complex_result[2:]
    )
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value, reference, rtol=2e-12, atol=2e-12)

    # Use only smooth interior points for an independent subtractive check.
    step = 2e-6
    plus = ml26_mod._r35_values_and_derivatives(
        rho + step * direction, beta
    )[2:]
    minus = ml26_mod._r35_values_and_derivatives(
        rho - step * direction, beta
    )[2:]
    for value, upper, lower in zip(actual, plus, minus):
        finite_difference = (upper - lower) / (2.0 * step)
        np.testing.assert_allclose(
            value[..., 4:], finite_difference[..., 4:],
            rtol=3e-5, atol=3e-7,
        )


@pytest.mark.parametrize(
    "mf_cls,atom,spin",
    (
        (ifdft.RIF, "H 0 0 0; H 0 0 0.74", 0),
        (ifdft.UIF, "Li 0 0 0", 1),
    ),
)
@pytest.mark.parametrize("native", [False, True])
def test_ml26_isolated_r35_response_matches_potential_difference(
    mf_cls, atom, spin, native, monkeypatch
):
    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    mf = _small_scf(mf_cls(mol, xc="ML26"))
    mf.initialize_grids()
    ni = mf._numint
    evaluator = ni.ifxc
    evaluator._native_r35 = native
    original_derivatives = ml26_mod._r35_values_and_derivatives

    def real_derivatives(rho, beta):
        assert not np.iscomplexobj(rho), "Response must not use complex-step"
        return original_derivatives(rho, beta)

    monkeypatch.setattr(ml26_mod, "_r35_values_and_derivatives", real_derivatives)
    dm = np.asarray(mf.get_init_guess(), dtype=np.float64)
    rng = np.random.default_rng(735 + spin)
    direction = rng.normal(size=dm.shape)
    direction += np.swapaxes(direction, -1, -2)
    direction /= np.linalg.norm(direction)

    coefficients = np.zeros(79)
    coefficients[66:74] = np.linspace(-0.31, 0.29, 8)
    direct, feature_direction = evaluator._primary_response(
        ni,
        mol,
        mf.grids,
        dm,
        direction,
        spin=spin,
        coefficients=coefficients,
        hermi=1,
        max_memory=mf.max_memory,
    )
    analytic = direct[0] if spin == 0 else direct[:, 0]

    def r35_potential(trial_dm):
        _, potential = evaluator._primary_vmat(
            ni,
            mol,
            mf.grids,
            trial_dm,
            coefficients,
            spin=spin,
            max_memory=mf.max_memory,
        )
        return potential[0] if spin == 0 else potential[:, 0]

    # The open-shell beta channel has sharp but smooth curvature, so use a
    # small density step to keep centered-difference truncation below the
    # response tolerance.
    step = 1e-6
    finite_difference = (
        r35_potential(dm + step * direction)
        - r35_potential(dm - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic, finite_difference, rtol=3e-6, atol=3e-8
    )

    def r35_features(trial_dm):
        return evaluator.integrate_features(
            ni, mol, mf.grids, trial_dm, spin=spin, method=mf,
            nlcgrids=mf.nlcgrids, max_memory=mf.max_memory,
        )[1][66:74]

    feature_difference = (
        r35_features(dm + step * direction)
        - r35_features(dm - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        feature_direction[0, 66:74], feature_difference, rtol=3e-6, atol=3e-8)


@pytest.mark.parametrize(
    "mf_cls,post_cls,mol",
    (
        (
            ifdft.RIF,
            ifdft.IFPostRKS,
            gto.M(
                atom="H 0 0 0; H 0 0 0.74",
                basis="sto-3g",
                verbose=0,
            ),
        ),
        (
            ifdft.UIF,
            ifdft.IFPostUKS,
            gto.M(
                atom="H 0 0 0",
                basis="sto-3g",
                spin=1,
                verbose=0,
            ),
        ),
    ),
)
@pytest.mark.parametrize("functional", ["ML26", "MLX26", "MoE26"])
def test_ml26_scf_converges_and_fixed_density_reevaluation_matches(
    functional, mf_cls, post_cls, mol
):
    mf = _small_scf(mf_cls(mol, xc=functional))
    if mf_cls is ifdft.RIF:
        energy = mf.kernel()
    else:
        assert mf.run() is mf
        energy = mf.e_tot

    assert mf.converged
    assert np.isfinite(energy)
    assert mf._numint.last_feat_e.shape == (1, mf.if_model.nfeatures)
    assert mf._numint.last_feature_derivative.shape == (1, mf.if_model.nfeatures)
    fixed = post_cls(
        mf,
        xc=functional,
        dm=mf.make_rdm1(),
        grids=mf.grids,
    ).kernel()
    assert fixed.feature_labels == mf.if_model.feature_labels
    np.testing.assert_allclose(
        fixed.e_ifxc + fixed.e_hf_exchange, mf.scf_summary["exc"],
        rtol=0, atol=2e-12, equal_nan=False,
    )
    np.testing.assert_allclose(fixed.e_tot, energy, rtol=0, atol=2e-12, equal_nan=False)


@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("feature_group", ["semilocal", "r35", "vv10", "hfx"])
def test_ml26_composite_feature_group_potentials_match_dm_differences(
    spin, feature_group
):
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        verbose=0,
    )
    if spin:
        mf = _small_scf(ifdft.UIF(mol, xc="ML26"))
        dm = dft.UKS(mol).get_init_guess()
    else:
        mf = _small_scf(ifdft.RIF(mol, xc="ML26"))
        dm = dft.RKS(mol).get_init_guess()
    if feature_group == "vv10":
        mf.nlcgrids = dft.Grids(mol)
        mf.nlcgrids.atom_grid = (10, 14)
        mf.nlcgrids.prune = None
    mf.initialize_grids()

    coefficients = np.zeros(79)
    if feature_group == "semilocal":
        coefficients[12] = 0.31
        coefficients[74:77] = (0.13, -0.21, 0.17)
    elif feature_group == "r35":
        coefficients[66:74] = np.linspace(-0.2, 0.3, 8)
    elif feature_group == "vv10":
        coefficients[77] = 0.4
    else:
        coefficients[78] = -0.3
    linear_model = replace(mf.if_model, spec=replace(mf.if_model.spec, mixer=LinearMixer(coefficients)))

    raw_k = mf.get_jk(mol, dm, hermi=1)[1]
    context = build_context(
        mol, spin_polarized=bool(spin), grids=mf.grids
    )
    result = mf._numint.ifxc.evaluate_scf(
        mf._numint,
        mol,
        mf.grids,
        dm,
        spin=spin,
        raw_k=raw_k,
        model=linear_model,
        context=context,
        nlcgrids=mf.nlcgrids,
        max_memory=mf.max_memory,
        xctype="MGGA",
    )
    potential = result[-1]

    rng = np.random.default_rng(875 + spin)
    direction = rng.normal(size=np.shape(dm))
    direction = 0.5 * (
        direction + np.swapaxes(direction, -1, -2)
    )
    direction /= np.linalg.norm(direction)
    analytic = float(
        np.sum(potential * np.swapaxes(direction, -1, -2))
    )

    def feature_energy(trial_dm):
        _, features = mf._numint.ifxc.integrate_features(
            mf._numint,
            mol,
            mf.grids,
            trial_dm,
            spin=spin,
            max_memory=mf.max_memory,
            xctype="MGGA",
            method=mf,
            nlcgrids=mf.nlcgrids,
        )
        return float(np.dot(coefficients, features))

    step = 2e-5
    finite_difference = (
        feature_energy(dm + step * direction)
        - feature_energy(dm - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic, finite_difference, rtol=2e-7, atol=2e-9, equal_nan=False
    )


@pytest.mark.parametrize(
    "mf_cls,post_cls,density_cls",
    (
        (ifdft.RIF, ifdft.IFPostRKS, dft.RKS),
        (ifdft.UIF, ifdft.IFPostUKS, dft.UKS),
    ),
)
def test_ml26_complete_nonlinear_potential_matches_dm_difference(
    mf_cls, post_cls, density_cls
):
    spin = int(mf_cls is ifdft.UIF)
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        verbose=0,
    )
    mf = _small_scf(mf_cls(mol, xc="ML26"))
    mf.initialize_grids()
    dm = density_cls(mol).get_init_guess()
    rng = np.random.default_rng(956 + spin)
    direction = rng.normal(size=np.shape(dm))
    direction = 0.5 * (
        direction + np.swapaxes(direction, -1, -2)
    )
    direction /= np.linalg.norm(direction)

    veff = mf.get_veff(dm=dm)
    if_potential = np.asarray(veff) - np.asarray(veff.vj)
    analytic = float(
        np.sum(if_potential * np.swapaxes(direction, -1, -2))
    )

    def if_energy(trial_dm):
        return post_cls(
            mf,
            xc="ML26",
            dm=trial_dm,
            grids=mf.grids,
        ).kernel().e_ifxc

    step = 2e-5
    finite_difference = (
        if_energy(dm + step * direction)
        - if_energy(dm - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic, finite_difference, rtol=2e-7, atol=2e-8, equal_nan=False
    )


@pytest.mark.parametrize("spin", [0, 1])
def test_ml26_reused_r35_density_and_eta_match_dense_reference(spin):
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        verbose=0,
    )
    if spin:
        mf = _small_scf(ifdft.UIF(mol, xc="ML26"))
        dm = np.asarray(dft.UKS(mol).get_init_guess())
        spin_dms = tuple(dm)
    else:
        mf = _small_scf(ifdft.RIF(mol, xc="ML26"))
        dm = np.asarray(dft.RKS(mol).get_init_guess())
        spin_dms = (0.5 * dm, 0.5 * dm)
    mf.initialize_grids()

    ao, mask, _, coords = next(
        mf._numint.block_loop(
            mol,
            mf.grids,
            mol.nao_nr(),
            1,
            max_memory=mf.max_memory,
        )
    )
    direct_rho = np.asarray(
        [
            mf._numint.eval_rho(
                mol,
                ao,
                spin_dm,
                non0tab=mask,
                xctype="MGGA",
                hermi=1,
                with_lapl=False,
            )
            for spin_dm in spin_dms
        ]
    )
    if spin:
        reused_rho = np.asarray(
            [
                mf._numint._gen_rho_evaluator(
                    mol, spin_dm, 1, False, mf.grids
                )[0](0, ao, mask, "MGGA")
                for spin_dm in spin_dms
            ]
        )
        ao_dms = [
            ml26_mod._r35_ao_dm(mol, ao[0], spin_dm, mask)
            for spin_dm in spin_dms
        ]
    else:
        total_rho = mf._numint._gen_rho_evaluator(
            mol, dm, 1, False, mf.grids
        )[0](0, ao, mask, "MGGA")
        reused_rho = np.asarray((0.5 * total_rho, 0.5 * total_rho))
        total_ao_dm = ml26_mod._r35_ao_dm(mol, ao[0], dm, mask)
        ao_dms = (0.5 * total_ao_dm, 0.5 * total_ao_dm)
    np.testing.assert_allclose(
        reused_rho, direct_rho, rtol=2e-14, atol=2e-14
    )

    stretched = mf._numint.ifxc._stretched_data(
        mol, mf._numint.cutoff
    )[0]
    for stretched_mol in stretched:
        stretched_ao = mf._numint.eval_ao(
            stretched_mol,
            coords,
            deriv=0,
            non0tab=mask,
            cutoff=mf.grids.cutoff,
        )
        reused_eta = np.asarray(
            [
                ml26_mod._eta35_from_ao_dm(stretched_ao, ao_dm)
                for ao_dm in ao_dms
            ]
        )
        direct_eta = np.asarray(
            [
                ml26_mod._eta35(
                    mol, ao, stretched_ao, spin_dm, mask
                )
                for spin_dm in spin_dms
            ]
        )
        np.testing.assert_allclose(
            reused_eta, direct_eta, rtol=2e-14, atol=2e-14
        )


@pytest.mark.parametrize("cache", ["off", "auto"])
def test_ml26_distinct_nlc_grids_match_energy_derivative(cache):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc="ML26", if_quadrature_cache=cache)
    mf.grids.atom_grid = (10, 14)
    mf.grids.prune = None
    mf.nlcgrids.atom_grid = (15, 14)
    mf.nlcgrids.prune = None
    mf.initialize_grids()
    dm = dft.RKS(mol).get_init_guess()
    potential = mf.get_veff(dm=dm)
    # The complete energy and potential must use the independently configured
    # nonlocal grid. Check the energy derivative without inspecting grid passes.
    direction = np.random.default_rng(73).normal(size=dm.shape)
    direction = (direction + direction.T) * .01
    step = 1e-4
    plus = mf.get_veff(dm=dm + step * direction)
    minus = mf.get_veff(dm=dm - step * direction)
    numerical = (plus.exc - minus.exc) / (2 * step)
    coulomb = mf.get_j(mol, dm)
    analytic = np.einsum("ij,ji", potential - coulomb, direction)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-4, atol=1e-6)


def test_ml26_max_cycle_zero_and_checkpoint_restart(tmp_path):
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        verbose=0,
    )
    dm0 = dft.RKS(mol).get_init_guess()
    zero_cycle = _small_scf(ifdft.RIF(mol, xc="ML26"))
    zero_cycle.max_cycle = 0
    zero_energy = zero_cycle.kernel(dm0=dm0)
    fixed = ifdft.IFPostRKS(
        zero_cycle,
        xc="ML26",
        dm=dm0,
        grids=zero_cycle.grids,
    ).kernel()
    np.testing.assert_allclose(zero_energy, fixed.e_tot, rtol=0, atol=2e-12, equal_nan=False)

    checkpoint = tmp_path / "ml26.chk"
    converged = _small_scf(ifdft.RIF(mol, xc="ML26"))
    converged.chkfile = str(checkpoint)
    reference = converged.kernel()
    restart = _small_scf(ifdft.RIF(mol, xc="ML26"))
    restart.chkfile = str(checkpoint)
    restart.init_guess = "chkfile"
    restart.max_cycle = 0
    np.testing.assert_allclose(restart.kernel(), reference, rtol=0, atol=2e-12, equal_nan=False)


def test_ml26_scanner_invalidates_stretched_geometry_cache():
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        verbose=0,
    )
    scanner = _small_scf(
        ifdft.RIF(mol, xc="ML26")
    ).as_scanner()
    first_energy = scanner(mol)
    first_stretched = scanner._numint.ifxc._stretched_molecules
    first_nlc_coords = scanner.nlcgrids.coords
    moved = mol.copy()
    moved.set_geom_("H 0 0 0; H 0 0 0.80")
    second_energy = scanner(moved)
    second_stretched = scanner._numint.ifxc._stretched_molecules
    second_nlc_coords = scanner.nlcgrids.coords

    assert np.isfinite(first_energy)
    assert np.isfinite(second_energy)
    assert scanner.converged
    assert second_stretched is not first_stretched
    assert second_nlc_coords is not first_nlc_coords


def test_ml26_x2c_and_density_fitting_follow_pyscf_wrappers():
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        verbose=0,
    )
    x2c_mf = _small_scf(ifdft.RIF(mol, xc="ML26").x2c())
    np.testing.assert_allclose(
        x2c_mf.kernel(), x2c_mf.e_tot, rtol=1e-6, atol=1e-12, equal_nan=False
    )
    assert x2c_mf.converged
    assert x2c_mf.with_x2c is not None

    df_mf = _small_scf(ifdft.RIF(mol, xc="ML26").density_fit())
    np.testing.assert_allclose(df_mf.kernel(), df_mf.e_tot, rtol=1e-6, atol=1e-12, equal_nan=False)
    assert df_mf.converged
    assert df_mf.with_df is not None


def test_ml26_composite_preserves_ml25_prefix_and_returns_energy():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    density_mf = dft.RKS(mol)
    dm = density_mf.get_init_guess()
    grids = _small_grids(mol)

    ml26_post = ifdft.IFPostRKS(
        density_mf, xc="ML26", dm=dm, grids=grids, nlcgrids=grids
    )
    ml26 = ml26_post.kernel()
    ml25 = ifdft.IFPostRKS(
        density_mf, xc="ML25", dm=dm, grids=grids
    ).kernel()

    np.testing.assert_allclose(ml26.features[:66], ml25.features, rtol=1e-12, atol=1e-12)
    assert ml26.features.shape == (79,)
    assert ml26.feature_labels[66:] == ML26_EXTRA_LABELS
    assert np.all(np.isfinite(ml26.features[74:77]))
    vk = density_mf.get_k(mol, dm, hermi=1)
    e_hf_exchange = -0.25 * np.einsum("ij,ji->", dm, vk)
    np.testing.assert_allclose(
        ml26.features[-1], e_hf_exchange, rtol=1e-6, atol=1e-12, equal_nan=False
    )
    assert np.isfinite(ml26.e_classical)
    np.testing.assert_allclose(ml26.e_hf_exchange, 0.0, rtol=0, atol=1e-12)
    assert np.isfinite(ml26.e_ifxc)
    np.testing.assert_allclose(
        ml26.e_tot, ml26.e_classical + ml26.e_ifxc, rtol=1e-6, atol=1e-12, equal_nan=False
    )


def test_ml26_rks_uses_equal_spins_and_uks_uses_separate_spins(monkeypatch):
    captured = []

    def capture_r35(self, rho, beta, *, deriv=True, prepared=None):
        assert not deriv
        captured.append(np.array(rho, copy=True))
        ngrid = rho.shape[-1]
        return np.zeros((2, ngrid)), np.zeros(ngrid)

    vv10_rhos = []

    def fake_vv10(self, rho, coords, weights, *, deriv, max_memory):
        assert not deriv
        vv10_rhos.append(np.array(rho, copy=True))
        return 2.5

    monkeypatch.setattr(ml26_mod.ML26FeatureEvaluator, "_evaluate_r35", capture_r35)
    monkeypatch.setattr(ml26_mod.ML26FeatureEvaluator, "_evaluate_vv10", fake_vv10)

    mol_r = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    dm_r = dft.RKS(mol_r).get_init_guess()
    grids_r = _small_grids(mol_r)
    result_r = ifdft.IFPostRKS(
        dft.RKS(mol_r),
        xc="ML26",
        dm=dm_r,
        grids=grids_r,
        nlcgrids=grids_r,
    ).kernel()
    rks_rho = captured[0]
    np.testing.assert_allclose(rks_rho[0], rks_rho[1])
    np.testing.assert_allclose(vv10_rhos[0], 2.0 * rks_rho[0, :4])
    np.testing.assert_allclose(result_r.features[-2], 2.5, rtol=0, atol=1e-12)

    captured.clear()
    mol_u = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    dm_alpha = dft.UKS(mol_u).get_init_guess()[0]
    dm_beta = np.zeros_like(dm_alpha)
    grids_u = _small_grids(mol_u)
    result_u = ifdft.IFPostUKS(
        dft.UKS(mol_u),
        xc="ML26",
        dm=np.asarray((dm_alpha, dm_beta)),
        grids=grids_u,
        nlcgrids=grids_u,
    ).kernel()
    uks_rho = captured[0]
    assert not np.allclose(uks_rho[0, 0], uks_rho[1, 0])
    np.testing.assert_allclose(
        vv10_rhos[1],
        uks_rho[0, :4] + uks_rho[1, :4],
        atol=2e-12,
    )
    np.testing.assert_allclose(result_u.features[-2], 2.5, rtol=0, atol=1e-12)
    method_u = dft.UKS(mol_u)
    spin_dm = np.asarray((dm_alpha, dm_beta))
    vk = method_u.get_k(mol_u, spin_dm, hermi=1)
    e_hf_exchange = -0.5 * sum(
        np.einsum("ij,ji->", spin_dm[s], vk[s]) for s in range(2)
    )
    np.testing.assert_allclose(
        result_u.features[-1], e_hf_exchange, rtol=1e-6, atol=1e-12, equal_nan=False
    )


def test_ml25_and_ml26_share_fresh_default_grid_and_custom_grids_override_it():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    source = dft.RKS(mol)
    source.grids.level = 1
    source_atom_grid = source.grids.atom_grid

    dm = source.get_init_guess()
    ml25_post = ifdft.IFPostRKS(source, xc="ML25", dm=dm)
    ml26_post = ifdft.IFPostRKS(source, xc="ML26", dm=dm)
    assert ml25_post.grids is not source.grids
    assert ml26_post.grids is not source.grids
    assert ml25_post.grids.atom_grid == (99, 590)
    assert ml26_post.grids.atom_grid == (99, 590)
    assert source.grids.atom_grid == source_atom_grid
    assert source.grids.level == 1
    ml25_result = ml25_post.kernel()
    ml26_result = ml26_post.kernel()
    assert ml26_result.feature_labels[:66] == ml25_result.feature_labels
    np.testing.assert_allclose(
        ml26_result.features[:66], ml25_result.features, rtol=2e-14, atol=2e-14
    )

    custom = _small_grids(mol)
    explicit_post = ifdft.IFPostRKS(
        source, xc="ML26", dm=source.get_init_guess(), grids=custom
    )
    assert explicit_post.grids is custom
    explicit_post.kernel()
    assert custom.coords is not None
    assert custom.built is True

    configured_post = ifdft.IFPostRKS(
        source, xc="ML26", dm=source.get_init_guess()
    )
    configured_post.grids.atom_grid = (10, 14)
    configured_post.kernel()
    assert configured_post.grids.atom_grid == (10, 14)


@pytest.mark.parametrize(
    "mf_cls,atom,spin",
    (
        (ifdft.RIF, "H 0 0 0; H 0 0 0.74", 0),
        (ifdft.UIF, "Li 0 0 0", 1),
    ),
)
@pytest.mark.parametrize("functional", ["ML26", "MLX26"])
def test_ml26_response_matches_complete_potential_difference(
    functional, mf_cls, atom, spin
):
    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    mf = _small_scf(mf_cls(mol, xc=functional))
    mf.kernel()
    assert mf.converged

    dm0 = np.asarray(mf.make_rdm1(), dtype=np.float64)
    dm1 = dm0 / np.linalg.norm(dm0)
    response = np.asarray(
        mf.gen_response(hermi=1)(dm1), dtype=np.float64
    )
    step = 1e-2 / np.max(np.abs(dm1))
    finite_difference = (
        np.asarray(mf.get_veff(dm=dm0 + step * dm1))
        - np.asarray(mf.get_veff(dm=dm0 - step * dm1))
    ) / (2.0 * step)
    np.testing.assert_allclose(
        response, finite_difference, rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("post_cls", [ifdft.IFPostRKS, ifdft.IFPostUKS])
@pytest.mark.parametrize("functional", ["ML26", "MLX26", "MoE26"])
def test_ml26_hdf5_feature_metadata_and_energy_replay(tmp_path, post_cls, functional):
    mol = gto.M(atom="F 0 0 0; F 0 0 1.4", basis="sto-3g", verbose=0)
    source = scf.RHF(mol).run()
    assert source.converged
    # On this coarse grid the integrated density rounds to the wrong electron count.
    grids = dft.Grids(mol)
    grids.atom_grid = (5, 14)
    feature_file = tmp_path / "features.h5"
    post = post_cls(
        source, xc=functional, grids=grids, nlcgrids=grids, feature_file=feature_file
    )
    result = post.kernel()
    ao = dft.numint.eval_ao(mol, grids.coords)
    rho = dft.numint.eval_rho(mol, ao, source.make_rdm1())
    np.testing.assert_allclose(result.nelec, rho @ grids.weights, rtol=0, atol=1e-12)
    assert round(result.nelec) != mol.nelectron

    with h5py.File(feature_file, "r") as fh5:
        features = fh5[f"{functional.lower()}_features"]
        assert result.feature_version == "ml26-r35"
        assert features.attrs["feature_version"] == result.feature_version
        np.testing.assert_allclose(features[()], result.features, rtol=0, atol=0)
        labels = ifdft.get_functional("ML25").feature_labels + ML26_EXTRA_LABELS
        if functional == "MLX26":
            labels = labels[:-1]
        assert features.shape == (len(labels),)
        np.testing.assert_array_equal(features.attrs["feature_labels"].astype(str), labels)
        context = IFContext(
            mol=mol, spin_polarized=bool(features.attrs["spin_polarized"]), nelec=fh5["nelec"][()]
        )
        assert context.nelec == mol.nelectron
        assert context.spin_polarized is post.spin_polarized
        energy = post.if_model.eval_energy(features[()], context=context)
        np.testing.assert_allclose(energy, result.e_ifxc, rtol=0, atol=1e-12)


def test_ml26_rejects_cartesian_and_multiply_contracted_bases():
    cart_mol = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, cart=True, verbose=0)
    cart_source = dft.UKS(cart_mol)
    with pytest.raises(ValueError, match="Cartesian"):
        ifdft.IFPostUKS(
            cart_source,
            xc="ML26",
            dm=cart_source.get_init_guess(),
            grids=_small_grids(cart_mol),
        ).kernel()

    basis = {"H": [[0, [1.0, 1.0, 0.2], [0.4, 0.3, 1.0]]]}
    contracted_mol = gto.M(
        atom="H 0 0 0", basis=basis, spin=1, verbose=0
    )
    assert contracted_mol.bas_nctr(0) == 2
    contracted_source = dft.UKS(contracted_mol)
    with pytest.raises(ValueError, match="one contraction"):
        ifdft.IFPostUKS(
            contracted_source,
            xc="ML26",
            dm=contracted_source.get_init_guess(),
            grids=_small_grids(contracted_mol),
        ).kernel()
