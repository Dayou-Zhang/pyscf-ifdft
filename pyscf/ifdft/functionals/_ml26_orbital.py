"""ML26's private projected response and fixed-reference feature Jacobian."""

import time
import numpy as np
from pyscf import lib

from .._native_ml26 import R35Block
from .._orbital_response import (orbitals_on_grid, reference_density,
    transition_density, rectangular_dot, potential_action, eta_action)
from .ml26 import (_BETAS, _mixed_ao_screen, _r35_rho, _MODEL_INFO,
                   _R35_SLOTS, _VV10_SLOT, _HF_SLOT)


_SEMI = _MODEL_INFO["local_to_model"]
_NONLOCAL = np.array([_VV10_SLOT, _HF_SLOT])


class ML26OrbitalResponse:
    """Apply to real left/right OV amplitudes; return VO and transposed OV.

    Physical alpha/beta channels are used internally, also for a restricted
    reference. Inputs are tuples of (trial, virtual, occupied) arrays. They
    describe D = Cv X Co.T + Co Y.T Cv.T, including caller occupancy factors.
    """

    def __init__(self, evaluator, mf, occupied, virtual, *, singlet, max_memory):
        self.evaluator, self.mf, self.ni = evaluator, mf, mf._numint
        self.mol = mf.mol
        self.unrestricted = np.ndim(mf.mo_occ) == 2
        self.triplet = not self.unrestricted and singlet is False
        self.max_memory = max(0., max_memory)
        self.budget = self.max_memory*1e6*.5
        self.feature_cache = getattr(evaluator, '_projected_feature_cache', True)
        spin_copies = 1 if self.unrestricted else 2
        projection_bytes = (87 if self.feature_cache else 2)*8*spin_copies*sum(
            c.shape[1]*v.shape[1] for c, v in zip(occupied, virtual))
        # Reserve at most half the cache budget for fixed feature projections.
        # Check before any grid/reference work, including direct construction.
        if projection_bytes > self.budget*.5:
            raise MemoryError('ML26 feature projections exceed the response memory budget')
        co = tuple(np.array(c, copy=True) for c in occupied)
        cv = tuple(np.array(c, copy=True) for c in virtual)
        self.co = co if self.unrestricted else co*2
        self.cv = cv if self.unrestricted else cv*2
        nprojected = 79 if self.feature_cache else 2
        self.p = [np.zeros((nprojected, v.shape[1], c.shape[1]))
                  for c, v in zip(self.co, self.cv)]
        # Streaming needs only the VV10 and HF projections. The eight
        # asymmetric stretched-feature maps belong to the full feature cache.
        self.asym = ([np.zeros((8, v.shape[1], c.shape[1]))
                      for c, v in zip(self.co, self.cv)] if self.feature_cache else [])
        self.retained_bytes = sum(a.nbytes for a in self.p+self.asym)
        cs = mf.mo_coeff if self.unrestricted else [mf.mo_coeff]*2
        os = mf.mo_occ if self.unrestricted else [mf.mo_occ]*2
        self.full_co = tuple(np.array(c[:, o > 0], copy=True) for c, o in zip(cs, os))
        self.mo_coeff = np.array(mf.mo_coeff, copy=True)
        self.mo_occ = np.array(mf.mo_occ, copy=True)
        self.grids = mf._grid_manager(self.mol).ensure_built(with_non0tab=True)
        self.nlcgrids = mf._nlc_grid_manager(self.mol).ensure_built(with_non0tab=True)
        self.cache = evaluator.build_response_cache(mf, mf.make_rdm1(),
            grids=self.grids, nlcgrids=self.nlcgrids, spin=int(self.unrestricted),
            mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, max_memory=self.max_memory)
        if self.cache['vv10_response'] is None:
            from .._vv10_response import VV10Response
            self.cache['vv10_response'] = VV10Response(self.ni, self.mol, self.nlcgrids,
                self.cache['dm0'], self.max_memory, native=evaluator._native_vv10)
        self.key = self._key()
        self.gradient = self.cache['gradient']
        self.semi_coeff = evaluator._semilocal_coefficients(self.gradient)
        self.stretched = evaluator._stretched_data(self.mol, self.ni.cutoff)[0]
        # The weighted-AO intermediates of channel fusion did not repay their
        # memory traffic in the production benzene control. Keep it opt-in.
        self.fuse = getattr(evaluator, '_projected_fuse', False)
        self.blocks = {}
        # Bound AO, feature-batch and trial scratch, independently of cache size.
        per_point = 8*(16*self.mol.nao + 160*max(c.shape[1] for c in self.co) + 1400)
        self.blksize = max(56, min(11200, int(self.max_memory*1e6*.25/per_point)//56*56))
        self.batch_size = max(1, min(4, int(self.max_memory*1e6*.2 /
            (8*self.blksize*(4*self.mol.nao+32*sum(c.shape[1] for c in self.co))))))
        self.prepared = False
        self.stats = dict(preparations=0, preparation_seconds=0., applications=0,
            primary_seconds=0., mixer_seconds=0., vv10_seconds=0., jk_seconds=0.,
            retained_bytes=self.retained_bytes, max_trial_batch=0,
            feature_projection_bytes=self.retained_bytes,
            feature_cache=self.feature_cache, fused_stretched_channels=self.fuse)

    def _key(self):
        ni = self.ni
        return (ni._mol_identity(self.mol), ni._grid_identity(self.grids),
                ni._grid_identity(self.nlcgrids), ni._evaluator_identity())

    def _check(self):
        if (self.mf.mol is not self.mol or self.mf.grids is not self.grids
                or self.mf.nlcgrids is not self.nlcgrids or self.mf._numint is not self.ni
                or self.key != self._key() or not np.array_equal(self.mf.mo_coeff, self.mo_coeff)
                or not np.array_equal(self.mf.mo_occ, self.mo_occ)):
            raise RuntimeError('ML26 orbital response reference changed; generate a new operator')

    def _retain(self, block, name, value):
        if self.retained_bytes + value.nbytes <= self.budget:
            value.flags.writeable = False
            block[name] = value
            self.retained_bytes += value.nbytes

    def _grid_blocks(self):
        offset = 0
        for ao, mask, weight, coords in self.ni.block_loop(self.mol, self.grids,
                self.mol.nao, 1, max_memory=self.max_memory*.25, blksize=self.blksize):
            # Independent union masks protect diffuse stretched functions.
            screens = [_mixed_ao_screen(sm, coords, mask, self.grids.cutoff) for sm in self.stretched]
            sao = [self.ni.eval_ao(sm, coords, deriv=0, non0tab=screen,
                       cutoff=self.grids.cutoff) for sm, screen in zip(self.stretched, screens)]
            block = self.blocks.setdefault(offset, {})
            block['can_fuse'] = mask is None or all(np.array_equal(screens[0], s) for s in screens[1:])
            occupied = block.get('occupied')
            if occupied is None:
                occupied = np.asarray([orbitals_on_grid(ao, c) for c in self.co]) if (
                    self.co[0].shape == self.co[1].shape) else tuple(
                    orbitals_on_grid(ao, c) for c in self.co)
            socc = block.get('stretched_occ')
            if socc is None:
                socc = tuple(np.asarray([a @ c for a in sao]) for c in self.co)
            rho = block.get('rho')
            if rho is None:
                rho = np.asarray([reference_density(orbitals_on_grid(ao, c))
                                  for c in self.full_co])
            eta = block.get('eta')
            if eta is None:
                eta = np.asarray([[np.einsum('gi,gi->g', a @ c, ao[0] @ c)
                                   for c in self.full_co] for a in sao])
            yield offset, ao, sao, weight, occupied, socc, rho, eta, block
            offset += len(weight)

    def _kernel(self, rho, weight, *, first=None):
        n = len(weight)
        kernel = np.empty((10, 10, n))
        chunk = max(2048, 256*lib.num_threads())
        for i in range(0, n, chunk):
            j = min(n, i+chunk)
            kernel[:, :, i:j] = self.evaluator._semilocal.prepare_response(
                rho[..., i:j], weight[i:j], self.semi_coeff, spin=1,
                first=None if first is None else first[:, i:j])
        return kernel

    @staticmethod
    def _semilocal_first(first, rho):
        d = first.transpose(2, 0, 1)
        w = np.empty((len(d), 2, 5, rho.shape[-1]))
        w[:, :, 0] = d[:, :2]
        w[:, 0, 1:4] = 2*d[:, 2, None]*rho[0, 1:4] + d[:, 3, None]*rho[1, 1:4]
        w[:, 1, 1:4] = d[:, 3, None]*rho[0, 1:4] + 2*d[:, 4, None]*rho[1, 1:4]
        w[:, :, 4] = d[:, 5:7]
        return w

    def prepare(self):
        if self.prepared:
            return
        start = time.perf_counter()
        for _, ao, sao, weight, occ, socc, rho, eta, block in self._grid_blocks():
            first = np.empty((7, len(weight), 69)) if self.feature_cache else None
            kernel = self._kernel(rho, weight, first=first)
            self._retain(block, 'kernel', kernel)
            self._retain(block, 'rho', rho)
            self._retain(block, 'eta', eta)
            for begin in range(0, 69 if self.feature_cache else 0, 8):
                end = min(69, begin+8)
                w = self._semilocal_first(first[:, :, begin:end], rho)
                for s in range(2):
                    self.p[s][_SEMI[begin:end]] += self.cv[s].T @ potential_action(ao, occ[s], w[:, s])
            del first
            rr = _r35_rho(rho, eta[0])
            prepared = self.evaluator._prepare_r35(rr, deriv=True)
            for b, beta in enumerate(_BETAS):
                if not self.feature_cache:
                    break
                rr[:, 6] = eta[b]
                _, _, dl, db = self.evaluator._evaluate_r35(rr, beta, prepared=prepared)
                d = np.asarray((dl, db))*weight
                for s in range(2):
                    action, asym = eta_action(ao[0], sao[b], occ[s][0], socc[s][b], d[:, s, 5])
                    action += potential_action(ao, occ[s], d[:, s, :5])
                    self.p[s][_R35_SLOTS[b]] += self.cv[s].T @ action
                    self.asym[s][2*b:2*b+2] += self.cv[s].T @ asym
            # These are optional. Kernel/reference caches have priority; reserve
            # space for all remaining kernel blocks before caching orbitals.
            remaining = len(self.grids.weights)*100*8
            if self.retained_bytes + remaining < self.budget:
                for name, arrays in (('occupied', occ), ('stretched_occ', socc)):
                    # Spin spaces may have different occupied dimensions.
                    size = sum(a.nbytes for a in arrays)
                    if self.retained_bytes + size + remaining <= self.budget:
                        for a in arrays:
                            a.flags.writeable = False
                        block[name] = arrays
                        self.retained_bytes += size
        for s in range(2):
            self.p[s][_VV10_SLOT if self.feature_cache else 0] = self.cv[s].T @ self.cache['vv10_vmat'] @ self.co[s]
            raw_k = self.cache['raw_k'][s] if self.unrestricted else .5*self.cache['raw_k']
            self.p[s][_HF_SLOT if self.feature_cache else 1] = -self.cv[s].T @ raw_k @ self.co[s]
            self.p[s].flags.writeable = False
            if self.feature_cache:
                self.asym[s].flags.writeable = False
        self.prepared = True
        self.stats['preparations'] += 1
        self.stats['preparation_seconds'] += time.perf_counter()-start
        self.stats['retained_bytes'] = self.retained_bytes
        self.cache['vv10_response'].max_memory = max(1., self.max_memory-self.retained_bytes/1e6)

    def _primary(self, xs, ys):
        nt = len(xs[0])
        directions = np.zeros((nt, 79))
        actions = [np.zeros((nt, self.mol.nao, c.shape[1])) for c in self.co]
        ux = [v @ x for v, x in zip(self.cv, xs)]
        uy = [u if np.array_equal(y, x) else v @ y for v, u, x, y in zip(self.cv, ux, xs, ys)]
        for _, ao, sao, weight, occ, socc, rho, eta, block in self._grid_blocks():
            gx = [np.stack([a @ u for a in ao], axis=1) for u in ux]
            gy = [x if u is v else np.stack([a @ v for a in ao], axis=1)
                  for x, u, v in zip(gx, ux, uy)]
            trials = np.stack([transition_density(o, x+y) for o, x, y in zip(occ, gx, gy)], axis=1)
            kernel = block.get('kernel')
            if kernel is None:
                kernel = self._kernel(rho, weight)
            w = np.einsum('abg,tbg->tag', kernel, trials.reshape(nt, 10, -1)).reshape(nt, 2, 5, -1)
            if not self.feature_cache:
                for t in range(nt):
                    directions[t, _SEMI] += self.evaluator._semilocal.eval_feature_directional_derivative(
                        rho, trials[t], weight, spin=1)
            rr = _r35_rho(rho, eta[0])
            prepared = R35Block(rr, deriv=True)
            extra = [np.zeros((nt, len(weight), c.shape[1])) for c in self.co]
            fused = ([np.zeros((nt, len(weight), self.mol.nao)) for _ in range(2)]
                     if self.fuse and block['can_fuse'] else None)
            direction = np.zeros((nt, 2, 7, len(weight)))
            direction[:, :, :4] = trials[:, :, :4]
            direction[:, :, 5] = trials[:, :, 4]
            for b, beta in enumerate(_BETAS):
                rr[:, 6] = eta[b]
                for s in range(2):
                    sy = sao[b] @ uy[s]
                    direction[:, s, 6] = (np.einsum('gi,tgi->tg', socc[s][b], gx[s][:, 0])
                                         + np.einsum('gi,tgi->tg', occ[s][0], sy))
                dl, db = prepared.hessian_direction(rr, direction, beta)
                d = self.gradient[_R35_SLOTS[b, 0]]*dl + self.gradient[_R35_SLOTS[b, 1]]*db
                if not self.feature_cache:
                    _, _, first_l, first_b = self.evaluator._evaluate_r35(rr, beta)
                    compact = direction[:, :, (0, 1, 2, 3, 5, 6)]
                    for j, derivative in enumerate((first_l, first_b)):
                        directions[:, _R35_SLOTS[b, j]] += np.einsum('sxg,tsxg,g->t', derivative, compact, weight)
                w += weight*d[:, :, :5]
                for s in range(2):
                    ew = .5*weight*d[:, s, 5]
                    extra[s] += ew[:, :, None]*socc[s][b]
                    if fused is not None:
                        fused[s] += ew[:, :, None]*sao[b]
                    else:
                        actions[s] += rectangular_dot(sao[b], ew[:, :, None]*occ[s][0])
            for s in range(2):
                actions[s] += potential_action(ao, occ[s], w[:, s], extra[s])
                if fused is not None:
                    actions[s] += np.einsum('tga,gi->tai', fused[s], occ[s][0], optimize=True)
        return [v.T @ a for v, a in zip(self.cv, actions)], directions

    def _weighted_primary(self, coefficients):
        nt = len(coefficients)
        actions = [np.zeros((nt, self.mol.nao, c.shape[1])) for c in self.co]
        for _, ao, sao, weight, occ, socc, rho, eta, block in self._grid_blocks():
            w = self.evaluator._semilocal.eval_weighted_first_derivatives_batch(
                rho, weight, coefficients[:, _SEMI], spin=1)
            rr = _r35_rho(rho, eta[0])
            prepared = self.evaluator._prepare_r35(rr, deriv=True)
            extra = [np.zeros((nt, len(weight), c.shape[1])) for c in self.co]
            fused = ([np.zeros((nt, len(weight), self.mol.nao)) for _ in range(2)]
                     if self.fuse and block['can_fuse'] else None)
            for b, beta in enumerate(_BETAS):
                rr[:, 6] = eta[b]
                _, _, dl, db = self.evaluator._evaluate_r35(rr, beta, prepared=prepared)
                d = (coefficients[:, _R35_SLOTS[b, 0], None, None, None]*dl
                     + coefficients[:, _R35_SLOTS[b, 1], None, None, None]*db)*weight
                w += d[:, :, :5]
                for s in range(2):
                    ew = .5*d[:, s, 5]
                    extra[s] += ew[:, :, None]*socc[s][b]
                    if fused is None:
                        actions[s] += rectangular_dot(sao[b], ew[:, :, None]*occ[s][0])
                    else:
                        fused[s] += ew[:, :, None]*sao[b]
            for s in range(2):
                actions[s] += potential_action(ao, occ[s], w[:, s], extra[s])
                if fused is not None:
                    actions[s] += np.einsum('tga,gi->tai', fused[s], occ[s][0], optimize=True)
        return [v.T @ a for v, a in zip(self.cv, actions)]

    def _outer(self, xs, ys, directions):
        for s, (x, y, p) in enumerate(zip(xs, ys, self.p)):
            if self.feature_cache:
                directions += (x+y).reshape(len(x), -1) @ p.reshape(79, -1).T
                a = self.asym[s]
                directions[:, _R35_SLOTS.ravel()] += (x-y).reshape(len(x), -1) @ a.reshape(8, -1).T
            else:
                directions[:, _NONLOCAL] += (x+y).reshape(len(x), -1) @ p.reshape(2, -1).T
        coefficients = directions @ self.cache['hessian'].T
        projected = coefficients if self.feature_cache else coefficients[:, _NONLOCAL]
        result = [(projected @ p.reshape(len(p), -1)).reshape((len(xs[0]),)+p.shape[1:])
                  for p in self.p]
        if not self.feature_cache:
            primary = self._weighted_primary(coefficients)
            result = [a+b for a, b in zip(result, primary)]
        self.ni.last_response_dfeatures = self.mf.if_model.select_features(directions)
        return result

    def apply(self, xs, ys=None, *, hermi=0):
        self._check()
        self.prepare()
        xs = tuple(np.asarray(x, dtype=float) for x in xs)
        ys = tuple(np.zeros_like(x) for x in xs) if ys is None else tuple(np.asarray(y, dtype=float) for y in ys)
        if not self.unrestricted:
            x, y = .5*xs[0], .5*ys[0]
            xs = (x, -x if self.triplet else x)
            ys = (y, -y if self.triplet else y)
        # VV10 shares pair coefficients across the entire solver batch. Its
        # memory policy is independent of primary-grid feature intermediates.
        start = time.perf_counter()
        vv = None
        if not self.triplet:
            vv = self.cache['vv10_response'].apply_orbitals(self.co, self.cv, xs, ys)
            self.evaluator._last_vv10_response_stats = dict(self.cache['vv10_response'].stats)
        self.stats['vv10_seconds'] += time.perf_counter()-start
        top, bottom, directions = [], [], []
        for first in range(0, len(xs[0]), self.batch_size):
            last = min(len(xs[0]), first+self.batch_size)
            x, y = tuple(a[first:last] for a in xs), tuple(a[first:last] for a in ys)
            self.stats['max_trial_batch'] = max(self.stats['max_trial_batch'], last-first)
            start = time.perf_counter()
            value, feature_directions = self._primary(x, y)
            self.stats['primary_seconds'] += time.perf_counter()-start
            start = time.perf_counter()
            outer = self._outer(x, y, feature_directions)
            directions.append(self.ni.last_response_dfeatures)
            for s in range(2):
                value[s] += outer[s]
            self.stats['mixer_seconds'] += time.perf_counter()-start
            if vv is not None:
                for s in range(2):
                    value[s] += self.gradient[_VV10_SLOT]*vv[s][first:last]
            start = time.perf_counter()
            dms = np.asarray([(v @ a) @ c.T + c @ (v @ b).transpose(0, 2, 1)
                              for c, v, a, b in zip(self.co, self.cv, x, y)])
            vt = [a.copy() for a in value]
            vb = [a.copy() for a in value]
            for t in range(last-first):
                k = self.mf.get_k(self.mol, dms[:, t], hermi=hermi)
                j = 0 if self.triplet else self.mf.get_j(self.mol, dms[:, t].sum(axis=0), hermi=hermi)
                for s in range(2):
                    v = j-self.gradient[_HF_SLOT]*k[s]
                    vt[s][t] += self.cv[s].T @ v @ self.co[s]
                    vb[s][t] += self.cv[s].T @ v.T @ self.co[s]
            self.stats['jk_seconds'] += time.perf_counter()-start
            top.append(vt)
            bottom.append(vb)
        self.stats['applications'] += len(xs[0])
        self.ni.last_response_dfeatures = np.concatenate(directions)
        self.evaluator._last_orbital_response_stats = dict(self.stats)
        def collect(parts):
            result = tuple(np.concatenate([a[s] for a in parts]) for s in range(2))
            if self.unrestricted:
                return result
            return (result[0] if self.triplet else .5*(result[0]+result[1]),)
        return collect(top), collect(bottom)
