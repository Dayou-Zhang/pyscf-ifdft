"""Independent Rung-3.5 references; no upstream checkout is needed.

Pointwise goldens were evaluated with pyscf-r35dft d1d9f5d2c60789fd09a870d1bf07f55627d0b1bd,
using the full explicit M11po initializer, not its UKS fallback. Molecular
checks use the production primary grid and test only the eight Rung-3.5 terms.
These are numerical regressions, not timing benchmarks.
"""

import h5py
import numpy as np
import pytest
from pyscf import dft, gto, ifdft, scf
from pyscf.dft import numint

from pyscf.ifdft._native_ml26 import R35Block
from pyscf.ifdft._orbital_response import make_orbital_response
from pyscf.ifdft.functionals import ml26


# Shape (beta, spin, point); the final points expose the ELF floor and clipping.
LOCAL = np.array([
    [[.0024346620825733407, .007581126614278295, .0010729645459491889,
      -8.949073766242004e-6, 1.1686821150563343e-19],
     [.0031705838944948413, .0074135744863310865, .005163008214230275,
      -6.589357474615011e-6, 1.1686821150563343e-19]],
    [[.002896809864960076, .016863284885690295, .025703907270917484,
      -8.949075304323084e-6, 6.383309997747492e-20],
     [.004227881315947858, .0144647121406573, .022757847794964117,
      -6.589359859070184e-6, 6.383309997747492e-20]],
    [[.0022033886900328253, .03632994343299128, .12561102423995724,
      -8.94907654066943e-6, 1.1975992691475613e-20],
     [.003914128395592862, .025833728143443157, .06868502048851709,
      -6.589361777298013e-6, 1.1975992691475613e-20]],
    [[.0010962231273731837, .028553842372936695, .16580109128648127,
      -8.949076747234776e-6, 2.962618941418385e-21],
     [.002096379530167893, .01786107483262078, .06902155340935268,
      -6.589362097907873e-6, 2.962618941418385e-21]],
])
B05 = np.array([
    [-.001134482904501289, .003376410854120472, .0003429399418512588, 0, 0],
    [-.0011397107694631145, .004443859684770188, .008077570225578205, 0, 0],
    [-.0011398429747485597, .004485821764599107, .010699477657383223, 0, 0],
    [-.001139641733136483, .004485529747135773, .010700502166263151, 0, 0],
])


def _pointwise_rho():
    rho = np.zeros((2, 7, 5))
    rho[:, 0] = [[.08, .4, 1.2, 5e-7, 0], [.12, .3, .7, 7e-7, 0]]
    rho[:, 1:4, :3] = [
        [[.02, .1, -.2], [.04, -.03, .08], [-.01, .05, .12]],
        [[-.03, .04, .16], [.02, .07, -.02], [.05, -.06, .1]],
    ]
    rho[:, 5] = [[.04, .3, 1.4, 1.4e-10, 0], [.08, .15, .8, 2.1e-10, 0]]
    rho[:, 6] = [[.02, -.04, .08, 1, 0], [-.03, .06, -.05, -.8, 0]]
    return rho


@pytest.mark.parametrize("name", ["ML26", "MLX26", "MoE26"])
def test_functional_metadata(name):
    model = ifdft.get_functional(name)
    assert ifdft.get_functional(f"mgga_xc_{name.lower()}") is model
    assert model.feature_version == model.backend.feature_version == "ml26-r35"
    assert ifdft.get_functional("ML25").feature_version is None


@pytest.mark.parametrize("index,beta", tuple(enumerate((.1, .2, 1., 3.))))
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("deriv", [False, True])
def test_pointwise_reference(index, beta, native, deriv):
    rho = _pointwise_rho()
    if native:
        actual = R35Block(rho, deriv=deriv).evaluate(rho, beta)
    else:
        evaluate = ml26._r35_values_and_derivatives if deriv else ml26._r35_values
        actual = evaluate(rho, beta)
    for value, expected in zip(actual[:2], (LOCAL[index], B05[index])):
        # In particular, resolve the low-density ELF case without a loose
        # absolute tolerance swallowing its small energy density.
        np.testing.assert_allclose(value, expected, rtol=3e-13, atol=1e-30)


@pytest.mark.parametrize("beta", [.1, .2, 1., 3.])
def test_corrected_derivatives_and_hessian_at_reference_points(beta):
    rho = _pointwise_rho()
    direction = np.random.default_rng(35).normal(size=rho.shape) * np.maximum(abs(rho), 1e-11)
    compact = direction[:, [0, 1, 2, 3, 5, 6]]
    python = ml26._r35_values_and_derivatives(rho, beta)
    native = R35Block(rho, deriv=True)
    for actual, expected in zip(native.evaluate(rho, beta), python):
        np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-11)
    step = 5e-6
    plus = ml26._r35_values_and_derivatives(rho + step * direction, beta)
    minus = ml26._r35_values_and_derivatives(rho - step * direction, beta)
    for index, axes in ((0, 1), (1, (0, 1))):
        np.testing.assert_allclose(
            np.sum(python[index + 2] * compact, axis=axes),
            (plus[index] - minus[index]) / (2 * step), rtol=2e-7, atol=2e-12)
    hvps = native.hessian_direction(rho, direction[None], beta)
    complex_deriv = ml26._r35_values_and_derivatives(rho + 1e-20j * direction, beta)
    for index, hvp in enumerate(hvps, start=2):
        np.testing.assert_allclose(hvp[0], complex_deriv[index].imag / 1e-20,
                                   rtol=3e-11, atol=3e-11)
        # Compare in scaled coordinates so large derivatives at small densities
        # do not hide cancellation in the finite-difference check.
        np.testing.assert_allclose(hvp[0] * compact,
                                   (plus[index] - minus[index]) * compact / (2 * step),
                                   rtol=2e-7, atol=2e-12)


@pytest.mark.parametrize("beta", [.1, .2, 1., 3.])
def test_distinct_density_and_elf_floor_branches(beta):
    rho = np.zeros((2, 7, 7))
    rho[:, 0] = [5e-11, 1e-10, 2e-10, .9e-6, 1e-6, 1.1e-6, 2e-6]
    rho[:, 1:4] = np.array([2e-8, -1e-8, 3e-8])[None, :, None]
    rho[0, 5], rho[1, 5] = 4e-10, 5e-10
    rho[0, 6], rho[1, 6] = .02, -.03
    direction = np.random.default_rng(361).normal(size=rho.shape) * np.maximum(abs(rho), 1e-11)
    # Finite differences stay on the selected branch at either exact floor.
    direction[:, 0, [1, 4]] = 0
    compact = direction[:, [0, 1, 2, 3, 5, 6]]
    block = R35Block(rho, deriv=True)

    def reference(coords):
        return ml26._r35_values_and_derivatives(coords, beta)

    for actual, expected in zip(block.evaluate(rho, beta), reference(rho)):
        np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-11)
    analytic = block.hessian_direction(rho, direction[None], beta)
    oracle = reference(rho + 1e-20j * direction)[2:]
    step = 5e-6
    plus = reference(rho + step * direction)[2:]
    minus = reference(rho - step * direction)[2:]
    for hvp, expected, p, m in zip(analytic, oracle, plus, minus):
        np.testing.assert_allclose(hvp[0], expected.imag / 1e-20, rtol=3e-11, atol=3e-11)
        np.testing.assert_allclose(hvp[0] * compact, (p - m) * compact / (2 * step),
                                   rtol=2e-7, atol=2e-12)


def _integrate_r35(mol, dm, native):
    """Isolate all eight terms on a supplied fixed density, without SCF/JK/VV10."""
    grids = dft.Grids(mol)
    grids.atom_grid = (99, 590)
    grids.build(with_non0tab=True)
    ni = numint.NumInt()
    # Use the supplied matrix as the authority, including for tagged MINAO
    # guesses whose total-density orbital metadata is not spin-resolved.
    spins = numint._format_uks_dm(np.asarray(dm))
    makers = [ni._gen_rho_evaluator(mol, d, 1, False, grids)[0] for d in spins]
    stretched = [ml26._stretch_ao_molecule(mol, b) for b in (.1, .2, 1., 3.)]
    values = np.zeros(8)
    for ao, mask, weight, coords in ni.block_loop(mol, grids, mol.nao_nr(), 1, max_memory=1000):
        spin_rho = np.stack([make(0, ao, mask, "MGGA") for make in makers])
        ao_dm = [ml26._r35_ao_dm(mol, ao[0], d, mask) for d in spins]
        for index, (beta, smol) in enumerate(zip((.1, .2, 1., 3.), stretched)):
            mixed = ml26._mixed_ao_screen(smol, coords, mask, grids.cutoff)
            sao = ni.eval_ao(smol, coords, deriv=0, non0tab=mixed, cutoff=grids.cutoff)
            eta = np.stack([ml26._eta35_from_ao_dm(sao, aod) for aod in ao_dm])
            rho = ml26._r35_rho(spin_rho, eta)
            lh, b05 = (R35Block(rho, deriv=False).evaluate(rho, beta) if native
                       else ml26._r35_values(rho, beta))
            values[2 * index] += weight @ lh.sum(axis=0)
            values[2 * index + 1] += weight @ b05
    return values, len(grids.weights)


@pytest.mark.parametrize("native", [False, True])
def test_corrected_ethane_fixed_density_reference(native):
    mol = gto.M(
        atom="C -.77 0 0; C .77 0 0; "
             "H -1.14 1.02 0; H -1.14 -.51 .883; H -1.14 -.51 -.883; "
             "H 1.14 -1.02 0; H 1.14 .51 .883; H 1.14 .51 -.883",
        unit="Angstrom", basis="def2-tzvp", verbose=0,
    )
    # Generate a deterministic molecular density without a checkpoint or
    # dependence on SCF stopping tolerances. This spans 98 AOs and 18 electrons.
    dm = scf.RHF(mol).get_init_guess(key="minao")
    assert mol.nao_nr() == 98
    assert mol.nelectron == 18
    actual, points = _integrate_r35(mol, dm, native)
    assert points == 261984
    # Upstream d1d9f5d pointwise functions with the explicit M11po initializer,
    # integrated on the same AO inputs.
    expected = [-.03119616546638875, .00018036921406032144,
                -.02037736396816768, .00028803267226254833,
                .03069127231380784, .0032267711355374166,
                -.04951799468926597, .005460146269023723]
    # Separate components avoid cancellation. The old NGA coefficient, ELF
    # floor, and UKS fallback coefficients shift a component by 8.03e-8,
    # 1.86e-10, and 8.70e-8 respectively, all resolved by this tolerance.
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)


def test_corrected_h2_spin_and_native_consistency():
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="def2-tzvp", verbose=0)
    dm = scf.RHF(mol).get_init_guess()
    restricted, points = _integrate_r35(mol, dm, False)
    unrestricted, upoints = _integrate_r35(mol, np.array((dm / 2, dm / 2)), True)
    assert points == upoints
    np.testing.assert_allclose(restricted, unrestricted, atol=3e-12, rtol=0)


@pytest.mark.parametrize("name", ["ML26", "MLX26", "MoE26"])
@pytest.mark.parametrize("unrestricted", [False, True], ids=["RIF", "UIF"])
def test_scf_exports_and_projected_response(name, unrestricted, tmp_path):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g",
                charge=int(unrestricted), spin=int(unrestricted), verbose=0)
    method, post = ((ifdft.UIF, ifdft.IFPostUKS) if unrestricted
                    else (ifdft.RIF, ifdft.IFPostRKS))
    mf = method(mol, xc=name)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.conv_tol = 1e-11
    mf.max_cycle = 150
    energy = mf.kernel()
    assert mf.converged
    assert mf._numint.ifxc.feature_version == "ml26-r35"

    path = tmp_path / "features.h5"
    options = dict(dm=mf.make_rdm1(), grids=mf.grids, nlcgrids=mf.nlcgrids)
    result = post(mf, xc=name, feature_file=path, **options).kernel()
    repeated = post(mf, xc=name, **options).kernel()
    np.testing.assert_allclose(result.e_tot, energy, rtol=0, atol=1e-11, equal_nan=False)
    # Recomputing HF exchange can differ by roundoff across BLAS calls.
    np.testing.assert_allclose(repeated.features, result.features, atol=1e-13, rtol=0)
    assert sum(label.startswith("r35_") for label in result.feature_labels) == 8
    with h5py.File(path) as archive:
        dataset = archive[f"{name.lower()}_features"]
        assert dataset.attrs["feature_version"] == result.feature_version == "ml26-r35"
        np.testing.assert_allclose(dataset[:], result.features, rtol=0, atol=0)

    operator = make_orbital_response(mf)
    assert operator is not None
    occupied = operator.co if unrestricted else operator.co[:1]
    virtual = operator.cv if unrestricted else operator.cv[:1]
    rng = np.random.default_rng(35)
    trials = tuple(rng.normal(size=(2, v.shape[1], c.shape[1]))
                   for c, v in zip(occupied, virtual))
    transition = np.asarray([(v @ x) @ c.T for c, v, x in zip(occupied, virtual, trials)])
    response = mf.gen_response(hermi=0)(transition if unrestricted else transition[0])
    if not unrestricted:
        response = response[None]
    projected, _ = operator.apply(trials, hermi=0)
    for actual, ao, c, v in zip(projected, response, occupied, virtual):
        np.testing.assert_allclose(actual, v.T @ ao @ c, atol=1e-8, rtol=1e-8)
