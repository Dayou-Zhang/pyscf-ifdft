"""Check the complete SCF Fock matrix against fixed-density total energies."""

import numpy as np
import pytest
from scipy.linalg import eigh

from pyscf import gto, ifdft


@pytest.mark.parametrize("functional", ["ML25", "ML26", "MLX26", "MoE26"])
@pytest.mark.parametrize(
    "method,post_method,charge,spin",
    [
        (ifdft.RIF, ifdft.IFPostRKS, 0, 0),
        (ifdft.UIF, ifdft.IFPostUKS, 1, 1),
    ],
    ids=["RIF", "UIF"],
)
def test_total_energy_derivative_matches_complete_fock(
    functional, method, post_method, charge, spin
):
    mol = gto.M(
        atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g",
        charge=charge, spin=spin, verbose=0,
    )
    mf = method(mol, xc=functional)
    # These are numerical unit tests, not timing benchmarks. Keep the primary
    # and NLC quadratures fixed across the potential and energy evaluations.
    mf.grids.level = mf.nlcgrids.level = 0
    mf.grids.prune = mf.nlcgrids.prune = None
    mf.initialize_grids()
    overlap = mf.get_ovlp()
    hcore = mf.get_hcore()
    _, orbitals = eigh(hcore, overlap)
    nao = mol.nao_nr()

    # Use a nonstationary, positive-definite density with the correct electron
    # count. Fractional occupations keep both signs of each small, traceless
    # perturbation physical and avoid a trivially zero SCF orbital derivative.
    weights = np.linspace(1.0, 0.25, nao)
    if spin:
        occupations = np.asarray([
            mol.nelec[0] * weights / weights.sum(),
            mol.nelec[1] * weights**2 / np.sum(weights**2),
        ])
    else:
        occupations = mol.nelectron * weights / weights.sum()
    dm = (orbitals * occupations[..., None, :]) @ orbitals.T
    np.testing.assert_allclose(
        np.einsum("...ij,ji->...", dm, overlap),
        mol.nelec if spin else mol.nelectron, atol=1e-12, rtol=0,
    )

    rng = np.random.default_rng(25026)

    def direction():
        trial = rng.normal(size=(nao, nao))
        trial = 0.5 * (trial + trial.T)
        trial -= np.eye(nao) * np.trace(trial) / nao
        trial /= np.linalg.norm(trial)
        return orbitals @ trial @ orbitals.T

    first, second = direction(), direction()
    if spin:
        zero = np.zeros_like(first)
        directions = {
            "alpha": np.asarray([first, zero]),
            "beta": np.asarray([zero, second]),
            "mixed": np.asarray([first, second]) / np.sqrt(2.0),
        }
    else:
        directions = {"first": first, "second": second}

    # Include hcore, Coulomb, nonlinear IF, and HF exchange in one check.
    fock = hcore + np.asarray(mf.get_veff(dm=dm))
    # Construct from the molecule to avoid SCF energy caches. This independent
    # value-only path must not use energy_tot(), which also constructs veff.
    post = post_method(
        mol, xc=functional, grids=mf.grids, nlcgrids=mf.nlcgrids,
    )
    for channel, trial in directions.items():
        np.testing.assert_allclose(
            np.einsum("...ij,ji->...", trial, overlap), 0.0,
            atol=1e-12, rtol=0,
        )
        analytic = float(np.sum(fock * trial.swapaxes(-1, -2)))
        assert abs(analytic) > 1e-4, "The energy derivative must be nontrivial"
        for step in (2e-5, 1e-5):
            plus = post.kernel(dm=dm + step * trial).e_tot
            minus = post.kernel(dm=dm - step * trial).e_tot
            difference = (plus - minus) / (2.0 * step)
            np.testing.assert_allclose(
                analytic, difference, rtol=2e-7, atol=2e-8,
                err_msg=f"{functional}, {channel}, density step={step}",
            )
