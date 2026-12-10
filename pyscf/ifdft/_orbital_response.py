"""Private real orbital response primitives, independent of any functional.

Grid potentials are applied to occupied orbitals before projection.  No
grid-by-occupied-by-virtual tensor or square AO potential is constructed.
"""

import numpy as np
from pyscf import lib


def orbitals_on_grid(ao, coefficients):
    return np.asarray([a @ coefficients for a in ao])


def reference_density(occupied):
    rho = np.empty((5, occupied.shape[1]))
    rho[0] = np.einsum('gi,gi->g', occupied[0], occupied[0])
    rho[1:4] = 2 * np.einsum('kgi,gi->kg', occupied[1:4], occupied[0])
    rho[4] = .5 * np.einsum('kgi,kgi->g', occupied[1:4], occupied[1:4])
    return rho


def transition_density(occupied, variation):
    """Density of U C_o.T + C_o W.T, with variation = AO @ (U+W)."""
    rho = np.empty((len(variation), 5, occupied.shape[1]))
    rho[:, 0] = np.einsum('gi,tgi->tg', occupied[0], variation[:, 0])
    rho[:, 1:4] = (np.einsum('kgi,tgi->tkg', occupied[1:4], variation[:, 0])
                      + np.einsum('gi,tkgi->tkg', occupied[0], variation[:, 1:4]))
    rho[:, 4] = .5 * np.einsum('kgi,tkgi->tg', occupied[1:4], variation[:, 1:4])
    return rho


def rectangular_dot(bra, source):
    """bra[g,ao].T @ source[trial,g,occ], sharing bra across the batch."""
    nt, ng, no = source.shape
    return (bra.T @ source.transpose(1, 0, 2).reshape(ng, nt*no)).reshape(
        bra.shape[1], nt, no).transpose(1, 0, 2)


def potential_action(ao, occupied, weighted, extra=None):
    """Apply a symmetric MGGA potential to C_o (weights include quadrature).

    Density, gradient and tau coefficients are derivatives with respect to
    (rho, grad rho, tau), before any AO-assembly symmetry factors.
    """
    source = weighted[:, 0, :, None] * occupied[0]
    source += np.einsum('tkg,kgi->tgi', weighted[:, 1:4], occupied[1:4])
    if extra is not None:
        source += extra
    result = rectangular_dot(ao[0], source)
    for k in range(1, 4):
        source = weighted[:, k, :, None]*occupied[0]
        if weighted.shape[1] == 5:
            source += .5*weighted[:, 4, :, None]*occupied[k]
        result += rectangular_dot(ao[k], source)
    return result


def eta_action(ao, stretched, occupied, stretched_occ, weighted):
    """Symmetric stretched-density derivative and its antisymmetric input map.

    For a nonsymmetric trial D, eta = (AO @ D) : stretched_AO.  Its
    forward left/right maps differ; the returned potential is symmetric.
    Keeping the difference separately preserves the AO response convention.
    """
    left = rectangular_dot(ao, weighted[:, :, None]*stretched_occ)
    right = rectangular_dot(stretched, weighted[:, :, None]*occupied)
    return .5*(left+right), .5*(left-right)


def make_orbital_response(mf, occupied=None, virtual=None, *, singlet=None):
    """Return a private projected operator, or None for the AO fallback."""
    evaluator = getattr(getattr(mf, '_numint', None), 'ifxc', None)
    factory = getattr(evaluator, '_make_orbital_response', None)
    if factory is None or not getattr(evaluator, '_projected_response', True):
        return None
    unrestricted = np.ndim(mf.mo_occ) == 2
    coeffs = mf.mo_coeff if unrestricted else [mf.mo_coeff]
    occs = mf.mo_occ if unrestricted else [mf.mo_occ]
    full_occ = 1 if unrestricted else 2
    if any(np.iscomplexobj(c) or np.any((o != 0) & (o != full_occ))
           for c, o in zip(coeffs, occs)):
        return None
    if occupied is None:
        occupied = tuple(c[:, o > 0] for c, o in zip(coeffs, occs))
        virtual = tuple(c[:, o == 0] for c, o in zip(coeffs, occs))
    if any(c.shape[1] == 0 or v.shape[1] == 0 for c, v in zip(occupied, virtual)):
        return None
    # Match gen_response: checkpoint-loaded orbitals may have no prior IF
    # Fock evaluation to initialize the method identity. Capture it before
    # constructing fixed-reference caches so get_fock cannot invalidate them.
    mf._sync_if_method_identity()
    memory = max(1., mf.max_memory*.8 - lib.current_memory()[0])
    return factory(mf, occupied, virtual, singlet=singlet, max_memory=memory)


def gen_g_hop(mf):
    """Internal real orbital Hessian with PySCF's gradient/normalization.

    The Fock commutator, orbital ordering and symmetry follow newton_ah
    (Apache-2.0, PySCF developers). Return None for the ordinary AO route.
    """
    response = make_orbital_response(mf)
    if response is None:
        return None
    unrestricted = np.ndim(mf.mo_occ) == 2
    coeffs = mf.mo_coeff if unrestricted else [mf.mo_coeff]
    occs = mf.mo_occ if unrestricted else [mf.mo_occ]
    fock = mf.get_fock(dm=mf.make_rdm1())
    focks = fock if unrestricted else [fock]
    foo, fvv, gradients, diagonals, masks, sizes = [], [], [], [], [], []
    factor = 1 if unrestricted else 2
    if mf.mol.symmetry:
        from pyscf.scf import hf_symm, uhf_symm
        symmetries = (uhf_symm.get_orbsym(mf.mol, mf.mo_coeff) if unrestricted else
                      [hf_symm.get_orbsym(mf.mol, mf.mo_coeff)])
    for s, (c, o, f) in enumerate(zip(coeffs, occs, focks)):
        co, cv = c[:, o > 0], c[:, o == 0]
        oo, vv = co.T @ f @ co, cv.T @ f @ cv
        foo.append(oo)
        fvv.append(vv)
        gradients.append(factor*(cv.T @ f @ co).ravel())
        diagonals.append(factor*(np.diag(vv)[:, None]-np.diag(oo)).ravel())
        mask = np.zeros((cv.shape[1], co.shape[1]), dtype=bool)
        if mf.mol.symmetry:
            sym = np.asarray(symmetries[s])
            mask = sym[o == 0, None] != sym[o > 0]
        masks.append(mask)
        sizes.append(mask.size)
    forbidden = np.concatenate([m.ravel() for m in masks])
    gradient, diagonal = np.concatenate(gradients), np.concatenate(diagonals)
    gradient[forbidden] = diagonal[forbidden] = 0
    splits = np.cumsum(sizes)[:-1]

    def batch(trials):
        trials = np.asarray(trials).reshape(-1, len(diagonal)).copy()
        trials[:, forbidden] = 0
        xs = tuple(a.reshape((len(trials),)+m.shape) for a, m in zip(
            np.split(trials, splits, axis=1), masks))
        density_x = tuple(factor*x for x in xs)
        response_x = response.apply(density_x, density_x, hermi=1)[0]
        result = [factor*(vv @ x-x @ oo+r) for vv, oo, x, r in zip(fvv, foo, xs, response_x)]
        result = np.concatenate([a.reshape(len(trials), -1) for a in result], axis=1)
        result[:, forbidden] = 0
        return result

    def h_op(trial):
        return batch(np.asarray(trial)[None])[0]

    h_op.batch = batch
    h_op.response = response
    return gradient, h_op, diagonal
