"""IF stability with a low-gap starting subspace for expensive responses.

The orbital Hessian, Davidson solver and stability criterion follow PySCF's
stability implementation (Apache-2.0).
Low-gap rotations supplement the broad inverse-diagonal guess, including
independent spin rotations for UIF. Extra subspace capacity avoids premature
restarts after introducing these additional seeds.
"""

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import stability as pyscf_stability
from pyscf.soscf import newton_ah


def _initial_subspace(gradient, diagonal, nroots, symmetry):
    allowed = np.flatnonzero(diagonal != 0) if symmetry else np.arange(len(diagonal))
    indices = allowed[np.argsort(diagonal[allowed], kind='stable')[:2*nroots]]
    guesses = []
    rng = np.random.default_rng(731)
    for index in indices:
        trial = np.zeros_like(gradient)
        # Do not seed an exact invariant coordinate subspace: Davidson could
        # converge there before finding a lower mode outside it. Small,
        # independently mixed tails retain overlap with all allowed rotations;
        # diagonal scaling suppresses costly high-gap components.
        tail = rng.normal(size=allowed.size) / (1 + np.abs(diagonal[allowed]-diagonal[index]))
        trial[allowed] = .02 * tail / np.linalg.norm(tail)
        trial[index] = 1
        guesses.append(trial)
    # Retain the broad seed so the search is not restricted to low-gap
    # rotations or to any particular spin/symmetry sector.
    broad = np.zeros_like(gradient)
    active = (gradient != 0) & (diagonal != 0)
    broad[active] = 1 / diagonal[active]
    if np.linalg.norm(broad):
        guesses.append(broad / np.linalg.norm(broad))
    # At an exactly stationary reference the gradient seed can vanish, or
    # remain entirely in one spin sector. A deterministic, full-space seed
    # prevents immediate convergence in just the selected coordinate span.
    if allowed.size:
        broad = np.zeros_like(gradient)
        broad[allowed] = rng.normal(size=allowed.size)
        guesses.append(broad / np.linalg.norm(broad))
    return guesses


def stability(mf, internal=True, external=False, verbose=None, return_status=False,
              nroots=pyscf_stability.STAB_NROOTS, tol=pyscf_stability.STAB_TOL):
    unrestricted = np.ndim(mf.mo_occ) == 2
    original = pyscf_stability.uhf_stability if unrestricted else pyscf_stability.rhf_stability
    if not internal:
        return original(mf, internal=False, external=external, verbose=verbose,
                        return_status=return_status, nroots=nroots, tol=tol)
    log = logger.new_logger(mf, verbose)
    builder = newton_ah.gen_g_hop_uhf if unrestricted else newton_ah.gen_g_hop_rhf
    from ._orbital_response import gen_g_hop
    projected = gen_g_hop(mf)
    gradient, hop, diagonal = (builder(mf, mf.mo_coeff, mf.mo_occ)
                               if projected is None else projected)
    diagonal = 2 * diagonal
    guesses = _initial_subspace(gradient, diagonal, nroots, mf.mol.symmetry)
    if not guesses:
        # Preserve PySCF handling of empty orbital spaces.
        return original(mf, internal=internal, external=external, verbose=verbose,
                        return_status=return_status, nroots=nroots, tol=tol)

    def precondition(residual, energy, trial):
        denominator = diagonal - energy
        denominator[np.abs(denominator) < 1e-8] = 1e-8
        return residual / denominator

    def hessian_x(trial):
        return 2 * hop(trial).real

    # A block of seeds otherwise fills Davidson's default small subspace in
    # just a few iterations. Restarting discards useful directions and repeats
    # expensive Hessian applications. Keep room for several expansion blocks;
    # Davidson still applies its own memory policy to the orbital vectors.
    if projected is None:
        energies, vectors = lib.davidson(
            hessian_x, guesses, precondition, nroots=nroots, tol=tol, verbose=log,
            max_space=max(12, 4*len(guesses)))
    else:
        _, energies, vectors = lib.davidson1(
            lambda xs: list(2*hop.batch(xs).real), guesses, precondition,
            nroots=nroots, tol=tol, verbose=log, max_space=max(12, 4*len(guesses)))
        if nroots == 1:
            energies, vectors = energies[0], vectors[0]
    log.info('IF internal: lowest eigs of H = %s', energies)
    energy = np.asarray(energies).reshape(-1)[0]
    vector = vectors if nroots == 1 else vectors[0]
    stable_i = not (energy < -1e-5)
    pyscf_stability.dump_status(log, stable_i, f'{mf.__class__}', 'internal')
    if stable_i:
        mo_i = mf.mo_coeff
    elif unrestricted:
        nalpha = np.count_nonzero(mf.mo_occ[0] > 0) * np.count_nonzero(mf.mo_occ[0] == 0)
        mo_i = (pyscf_stability._rotate_mo(mf.mo_coeff[0], mf.mo_occ[0], vector[:nalpha]),
                pyscf_stability._rotate_mo(mf.mo_coeff[1], mf.mo_occ[1], vector[nalpha:]))
    else:
        mo_i = pyscf_stability._rotate_mo(mf.mo_coeff, mf.mo_occ, vector)
    mo_e = stable_e = None
    if external:
        _, mo_e, _, stable_e = original(
            mf, internal=False, external=True, verbose=verbose, return_status=True,
            nroots=nroots, tol=tol)
    return (mo_i, mo_e, stable_i, stable_e) if return_status else (mo_i, mo_e)
