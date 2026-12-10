"""Projected IF operators agree with independent full-AO response callers."""

import numpy as np
import pytest
from pyscf import gto, ifdft
from pyscf.ifdft._orbital_response import make_orbital_response


@pytest.fixture(params=['restricted', 'unrestricted'])
def reference(request):
    unrestricted = request.param == 'unrestricted'
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g',
                charge=int(unrestricted), spin=int(unrestricted), verbose=0)
    mf = (ifdft.UIF if unrestricted else ifdft.RIF)(mol, xc='ML26')
    # Numerical unit tests only; production timings use the mandated full grid.
    mf.grids.level = mf.nlcgrids.level = 0
    mf.conv_tol = 1e-11
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('hermi', [0, 1])
def test_projected_operator_matches_ao_response(reference, hermi):
    mf = reference
    op = make_orbital_response(mf)
    assert op is not None
    co = op.co if op.unrestricted else op.co[:1]
    cv = op.cv if op.unrestricted else op.cv[:1]
    rng = np.random.default_rng(811)
    xs = tuple(rng.normal(size=(2, v.shape[1], c.shape[1]))*.01 for c, v in zip(co, cv))
    ys = xs if hermi else tuple(rng.normal(size=x.shape)*.01 for x in xs)
    dm = np.asarray([(v @ x) @ c.T+c @ (v @ y).transpose(0, 2, 1)
                     for c, v, x, y in zip(co, cv, xs, ys)])
    ao = mf.gen_response(hermi=hermi)(dm if op.unrestricted else dm[0])
    if not op.unrestricted:
        ao = ao[None]
    top, bottom = op.apply(xs, ys, hermi=hermi)
    for s, (c, v) in enumerate(zip(co, cv)):
        np.testing.assert_allclose(top[s], v.T @ ao[s] @ c, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(bottom[s], v.T @ ao[s].transpose(0, 2, 1) @ c,
                                   atol=1e-8, rtol=1e-8)
    repeated = op.apply(xs, ys, hermi=hermi)[0]
    for a, b in zip(top, repeated):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('reference', ['restricted'], indirect=True)
def test_restricted_triplet_matches_ao_response(reference):
    mf = reference
    op = make_orbital_response(mf, singlet=False)
    c, v = op.co[0], op.cv[0]
    x = np.random.default_rng(81).normal(size=(1, v.shape[1], c.shape[1]))*.01
    dm = (v @ x) @ c.T
    ao = mf.gen_response(singlet=False, hermi=0)(dm)
    top, _ = op.apply((x,))
    np.testing.assert_allclose(top[0], v.T @ ao @ c, atol=1e-8, rtol=1e-8)


def test_orbital_hessian_matches_ao_and_batches(reference):
    from pyscf.soscf import newton_ah
    from pyscf.ifdft._orbital_response import gen_g_hop
    mf = reference
    builder = newton_ah.gen_g_hop_uhf if np.ndim(mf.mo_occ) == 2 else newton_ah.gen_g_hop_rhf
    g, hop, diag = builder(mf, mf.mo_coeff, mf.mo_occ)
    gp, projected, dp = gen_g_hop(mf)
    np.testing.assert_allclose(gp, g, atol=1e-12)
    np.testing.assert_allclose(dp, diag, atol=1e-12)
    trials = np.random.default_rng(25).normal(size=(3, len(g)))
    np.testing.assert_allclose(projected.batch(trials), [hop(x) for x in trials], atol=1e-8, rtol=1e-8)


def test_orbital_hessian_from_loaded_orbitals(reference):
    from pyscf.soscf import newton_ah
    from pyscf.ifdft._orbital_response import gen_g_hop

    # A checkpoint-style restart has orbitals but has never evaluated an IF
    # Fock matrix. Construct the projected operator before any AO reference.
    unrestricted = np.ndim(reference.mo_occ) == 2
    mf = (ifdft.UIF if unrestricted else ifdft.RIF)(reference.mol, xc='ML26')
    mf.grids.level = mf.nlcgrids.level = 0
    mf.mo_coeff = np.array(reference.mo_coeff, copy=True)
    mf.mo_occ = np.array(reference.mo_occ, copy=True)
    mf.build()
    gp, projected, dp = gen_g_hop(mf)
    trials = np.random.default_rng(27).normal(size=(2, len(gp)))
    actual = projected.batch(trials)

    builder = newton_ah.gen_g_hop_uhf if unrestricted else newton_ah.gen_g_hop_rhf
    g, hop, diagonal = builder(mf, mf.mo_coeff, mf.mo_occ)
    np.testing.assert_allclose(gp, g, atol=1e-12)
    np.testing.assert_allclose(dp, diagonal, atol=1e-12)
    np.testing.assert_allclose(actual, [hop(x) for x in trials], atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize('cache,fuse', [(False, True), (True, False)])
def test_projected_ablation_and_small_memory(reference, cache, fuse):
    mf = reference
    mf._numint.ifxc._projected_feature_cache = cache
    mf._numint.ifxc._projected_fuse = fuse
    co = tuple(c[:, o > 0] for c, o in zip(
        mf.mo_coeff if np.ndim(mf.mo_occ) == 2 else [mf.mo_coeff],
        mf.mo_occ if np.ndim(mf.mo_occ) == 2 else [mf.mo_occ]))
    cv = tuple(c[:, o == 0] for c, o in zip(
        mf.mo_coeff if np.ndim(mf.mo_occ) == 2 else [mf.mo_coeff],
        mf.mo_occ if np.ndim(mf.mo_occ) == 2 else [mf.mo_occ]))
    op = mf._numint.ifxc._make_orbital_response(mf, co, cv, singlet=None, max_memory=4)
    op.batch_size = 1
    x = tuple(np.random.default_rng(s).normal(size=(3, v.shape[1], c.shape[1]))*.01
              for s, (c, v) in enumerate(zip(co, cv)))
    dm = np.asarray([(v @ a) @ c.T for c, v, a in zip(co, cv, x)])
    ao = mf.gen_response(hermi=0)(dm if op.unrestricted else dm[0])
    if not op.unrestricted:
        ao = ao[None]
    top = op.apply(x)[0]
    for s, (c, v) in enumerate(zip(co, cv)):
        np.testing.assert_allclose(top[s], v.T @ ao[s] @ c, atol=1e-8, rtol=1e-8)
    assert op.retained_bytes <= op.budget


@pytest.mark.parametrize('feature_cache', [False, True])
def test_projection_budget_is_checked_before_constructor_grid_work(
    reference, feature_cache, monkeypatch
):
    from pyscf.ifdft.functionals._ml26_orbital import ML26OrbitalResponse

    mf = reference
    evaluator = mf._numint.ifxc
    evaluator._projected_feature_cache = feature_cache
    nspin = 2 if np.ndim(mf.mo_occ) == 2 else 1
    # Allocation-only dimensions; no large-system integral calculation.
    occupied = tuple(np.zeros((mf.mol.nao, 200)) for _ in range(nspin))
    virtual = tuple(np.zeros((mf.mol.nao, 200)) for _ in range(nspin))

    def fail_grid_work(*args, **kwargs):
        raise AssertionError('oversized projections must be rejected before grid work')

    monkeypatch.setattr(mf, '_grid_manager', fail_grid_work)
    with pytest.raises(MemoryError, match='projection.*budget'):
        ML26OrbitalResponse(evaluator, mf, occupied, virtual, singlet=None, max_memory=1)
    assert evaluator._make_orbital_response(
        mf, occupied, virtual, singlet=None, max_memory=1) is None


def test_projection_allocation_failure_selects_ao_fallback(reference, monkeypatch):
    from pyscf.ifdft.functionals import _ml26_orbital

    def fail_allocation(*args, **kwargs):
        raise MemoryError('simulated projection allocation failure')

    monkeypatch.setattr(_ml26_orbital, 'ML26OrbitalResponse', fail_allocation)
    assert make_orbital_response(reference) is None


@pytest.mark.parametrize('change', ['orbitals', 'grid_object', 'grid_weights', 'molecule'])
def test_reference_change_invalidates_projected_closure(reference, change):
    op = make_orbital_response(reference)
    if change == 'orbitals':
        reference.mo_coeff.flat[0] += 1e-8
    elif change == 'grid_object':
        reference.grids = reference.grids.copy()
    elif change == 'grid_weights':
        reference.grids.weights[0] += 1e-6
    else:
        reference.mol = reference.mol.copy()
    with pytest.raises(RuntimeError, match='reference changed'):
        op.apply((np.zeros((1, op.cv[0].shape[1], op.co[0].shape[1])),))


def test_projected_screening_and_partial_blocks(reference, monkeypatch):
    from pyscf.dft import numint
    mf = reference
    blocks = mf._numint.block_loop
    def screened(mol, grids, *args, **kwargs):
        kwargs['blksize'] = 224
        for ao, _, weights, coords in blocks(mol, grids, *args, **kwargs):
            yield ao, numint.make_mask(mol, coords, cutoff=grids.cutoff), weights, coords
    monkeypatch.setattr(mf._numint, 'block_loop', screened)
    op = make_orbital_response(mf)
    co = op.co if op.unrestricted else op.co[:1]
    cv = op.cv if op.unrestricted else op.cv[:1]
    xs = tuple(np.random.default_rng(s).normal(size=(1, v.shape[1], c.shape[1]))*.01
               for s, (c, v) in enumerate(zip(co, cv)))
    dm = np.asarray([(v @ x) @ c.T for c, v, x in zip(co, cv, xs)])
    ao = mf.gen_response(hermi=0)(dm if op.unrestricted else dm[0])
    if not op.unrestricted:
        ao = ao[None]
    top = op.apply(xs)[0]
    for s, (c, v) in enumerate(zip(co, cv)):
        np.testing.assert_allclose(top[s], v.T @ ao[s] @ c, atol=1e-8, rtol=1e-8)
