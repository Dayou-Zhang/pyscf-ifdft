"""Validate converged SCF Fock matrices and the internal-stability Hessian."""

import numpy as np
import pytest
from scipy.linalg import expm

from pyscf import gto, ifdft
from pyscf.soscf import newton_ah


def _check_fock_from_total_energies(mf, post, spin_blocks, step, *, dm=None):
    if dm is None:
        dm = np.asarray(mf.make_rdm1())
    fock = mf.get_fock(dm=dm)
    for spin in spin_blocks:
        expected = fock if spin is None else fock[spin]
        numerical = np.empty_like(expected)
        for i, j in zip(*np.triu_indices(dm.shape[-1])):
            delta = np.zeros_like(dm)
            block = delta if spin is None else delta[spin]
            # Both off-diagonal entries contribute to Tr(F delta).
            block[i, j] = block[j, i] = step if i == j else step / 2
            plus = post.kernel(dm=dm + delta).e_tot
            minus = post.kernel(dm=dm - delta).e_tot
            numerical[i, j] = numerical[j, i] = (plus - minus) / (2 * step)
        channel = "restricted" if spin is None else ("alpha", "beta")[spin]
        np.testing.assert_allclose(
            numerical, expected, rtol=2e-7, atol=2e-8, equal_nan=False,
            err_msg=f"{mf.xc}, {channel} Fock matrix, AO density step={step:g}",
        )


def _rotate_orbitals(coefficients, occupations, displacement):
    """Apply real occupied--virtual rotations in PySCF's variable order."""
    unrestricted = np.ndim(occupations) == 2
    coeffs = coefficients if unrestricted else [coefficients]
    occs = occupations if unrestricted else [occupations]
    rotated = []
    offset = 0
    for coeff, occ in zip(coeffs, occs):
        occupied = np.flatnonzero(occ > 0)
        virtual = np.flatnonzero(occ == 0)
        size = len(virtual) * len(occupied)
        generator = np.zeros((len(occ), len(occ)))
        generator[np.ix_(virtual, occupied)] = displacement[
            offset:offset + size
        ].reshape(len(virtual), len(occupied))
        generator -= generator.T
        rotated.append(coeff @ expm(generator))
        offset += size
    assert offset == len(displacement)
    return np.asarray(rotated) if unrestricted else rotated[0]


def _orbital_gradient(mf, coefficients, occupations):
    dm = mf.make_rdm1(coefficients, occupations)
    # Rebuild the Fock matrix at this density without SCF relaxation or DIIS.
    fock = mf.get_hcore() + mf.get_veff(dm=dm)
    # PySCF get_grad gives half the derivative for a real orbital rotation.
    return 2 * mf.get_grad(coefficients, occupations, fock)


def _check_beta_rotation(mf, post, direction, angle, steps):
    def rotated(theta):
        return _rotate_orbitals(mf.mo_coeff, mf.mo_occ, theta * direction)

    analytic = _orbital_gradient(mf, rotated(angle), mf.mo_occ) @ direction
    if angle != 0:
        assert abs(analytic) > 1e-5, "The displaced reference must have a nonzero slope"
    for step in steps:
        plus = post.kernel(dm=mf.make_rdm1(rotated(angle + step), mf.mo_occ)).e_tot
        minus = post.kernel(dm=mf.make_rdm1(rotated(angle - step), mf.mo_occ)).e_tot
        np.testing.assert_allclose(
            (plus - minus) / (2 * step), analytic, rtol=2e-7, atol=2e-8, equal_nan=False,
            err_msg=f"{mf.xc}, orbital rotation {direction.argmax()}, angle={angle}, step={step:g}",
        )


@pytest.mark.parametrize("functional", ["ML25", "ML26", "MLX26", "MoE26"])
@pytest.mark.parametrize(
    "method,charge,spin,nrotations",
    [(ifdft.RIF, 0, 0, 8), (ifdft.UIF, 1, 1, 13)],
    ids=["LiH-RIF", "LiH-cation-UIF"],
)
def test_internal_stability_hessian_matches_orbital_gradient_difference(
    functional, method, charge, spin, nrotations, record_property
):
    mol = gto.M(
        atom="Li 0 0 0; H 0 0 1.6", unit="Angstrom", basis="sto-3g",
        charge=charge, spin=spin, verbose=0,
    )
    mf = method(mol, xc=functional)
    # Keep both primary and NLC grids at the method's defaults, including pruning.
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    for name in ("grids", "nlcgrids"):
        grid = getattr(mf, name)
        record_property(name, {
            "level": grid.level,
            "atom_grid": grid.atom_grid,
            "prune": getattr(grid.prune, "__name__", None),
            "points": None if grid.weights is None else len(grid.weights),
        })

    coefficients = mf.mo_coeff.copy()
    occupations = mf.mo_occ.copy()
    builder = newton_ah.gen_g_hop_uhf if spin else newton_ah.gen_g_hop_rhf
    gradient, hop, _ = builder(mf, coefficients, occupations)
    assert gradient.size == nrotations
    assert np.linalg.norm(gradient) < 1e-7

    # This is precisely the operator used by PySCF's internal stability solver:
    # hop gives the virtual--occupied block; stability includes its transpose.
    basis = np.eye(nrotations)
    hessian = np.column_stack([2 * hop(direction).real for direction in basis])
    np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=1e-8)

    def orbital_gradient(displacement):
        rotated = _rotate_orbitals(coefficients, occupations, displacement)
        return _orbital_gradient(mf, rotated, occupations)

    # Check every rotation, including independent alpha and beta perturbations
    # and their cross-spin responses. On the default grids, the LiH+ beta
    # channel has especially sharp curvature for MoE26.
    steps = (1e-7, 5e-8) if spin and functional == "MoE26" else (1e-6, 5e-7)
    for step in steps:
        finite_difference = np.column_stack([
            (orbital_gradient(step * direction)
             - orbital_gradient(-step * direction)) / (2 * step)
            for direction in basis
        ])
        record_property(
            f"hessian_max_abs_error_step_{step:g}",
            float(np.max(np.abs(hessian - finite_difference))),
        )
        np.testing.assert_allclose(
            hessian, finite_difference, rtol=2e-5, atol=2e-6,
            err_msg=f"{functional}, spin={spin}, orbital step={step}",
        )

    post_method = ifdft.IFPostUKS if spin else ifdft.IFPostRKS
    post = post_method(mol, xc=functional, grids=mf.grids, nlcgrids=mf.nlcgrids)
    if not spin:
        dm = None
        if functional == "MoE26":
            # AO-entry changes can make a rank-deficient density indefinite.
            # Use fractional occupations for this check only. The orbital
            # Hessian above uses the unmodified converged density.
            occ = .8 * occupations + .2 * occupations.mean()
            dm = np.asarray(mf.make_rdm1(coefficients, occ))
        _check_fock_from_total_energies(mf, post, (None,), step=1e-5, dm=dm)
        return

    _check_fock_from_total_energies(mf, post, (0,), step=2e-6)
    # LiH+ has one beta orbital. AO entry perturbations cross the LAK exchange
    # floor at the iso-orbital limit. Rotations preserve the single-orbital density.
    assert np.count_nonzero(occupations[1]) == 1
    n_beta_rotations = np.count_nonzero(occupations[1] == 0)
    beta_step = 2e-6 if functional == "MoE26" else 1e-5
    for direction in basis[-n_beta_rotations:]:
        _check_beta_rotation(mf, post, direction, angle=0.0, steps=(beta_step,))


@pytest.mark.parametrize("functional", ["ML25", "ML26", "MLX26", "MoE26"])
def test_open_shell_fock_matches_total_energy_differences(functional):
    # Four occupied beta orbitals give a reference suitable for independent
    # AO entry perturbations in both spin blocks.
    mol = gto.M(atom="O 0 0 0; H 0 0 .96; H .91 .12 -.23", basis="sto-3g",
                charge=1, spin=1, verbose=0)
    mf = ifdft.UIF(mol, xc=functional)
    mf.grids.level = mf.nlcgrids.level = 0
    mf.grids.prune = mf.nlcgrids.prune = None
    mf.conv_tol = 1e-11
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    post = ifdft.IFPostUKS(mol, xc=functional, grids=mf.grids, nlcgrids=mf.nlcgrids)
    _check_fock_from_total_energies(mf, post, (0, 1), step=1e-5)

    # The last UHF rotation mixes the highest occupied and highest virtual
    # beta orbitals. Check the nonstationary slope on this multi-orbital density.
    direction = np.zeros_like(mf.get_grad(mf.mo_coeff, mf.mo_occ))
    direction[-1] = 1.0
    _check_beta_rotation(mf, post, direction, angle=0.03, steps=(2e-5, 1e-5, 5e-6))
