"""Private prepare/apply split of PySCF's VV10 orbital response.

Formulas follow pyscf.hessian.rks.get_vnlc_resp (Apache-2.0, PySCF developers).
The native backend caches local curvature and shares exact pair blocks across
directions. No PySCF module or mean-field object is patched.
"""

import ctypes
import time
import numpy as np
from pyscf import lib
from pyscf.dft import numint

# PySCF's loader caches CDLL objects. Own our Python function wrappers so
# assigning ctypes signatures cannot modify numint.libdft's bindings. The
# runtime-resolved library name remains portable; the native handle is shared.
_libdft = ctypes.CDLL(numint.libdft._name)


def _call(name, arrays, *scalars):
    fn = getattr(_libdft, name)
    fn.restype = None
    fn(*[a.ctypes.data_as(ctypes.c_void_p) for a in arrays], *scalars)


class VV10Response:
    """One immutable total-density reference owned by a response closure."""

    def __init__(self, ni, mol, grids, dm0, max_memory, *, native=True, algorithm=None):
        self.ni, self.mol, self.grids = ni, mol, grids
        self._native = native
        self.algorithm = (getattr(ni.ifxc, '_vv10_response_algorithm', 'batched')
                          if algorithm is None else algorithm)
        if self.algorithm not in ('legacy', 'local', 'batched', 'pyscf'):
            raise ValueError('Unknown private VV10 response algorithm')
        if self.algorithm == 'pyscf':
            self._native = False
        self.dm0 = np.array(dm0 if np.ndim(dm0) == 2 else np.sum(dm0, axis=0), copy=True)
        self.dm0.flags.writeable = False
        self.key = self._key()
        self.max_memory = max(0., max_memory)
        self.stats = dict(preparations=0, applications=0, preparation_seconds=0.,
                          application_seconds=0., retained_bytes=0, max_trial_batch=0,
                          symmetric_pairs=False, algorithm=self.algorithm if self._native else 'pyscf')
        # Upper bound on all retained active-grid fields, before density work.
        estimate = len(grids.weights) * (25 * 8 + 1) + self.dm0.nbytes
        self._retain = estimate <= self.max_memory * 1e6 * .25
        # Triplet channels never apply the total-density VV10 kernel. Do not
        # perform quadratic preparation merely because a closure is created.
        self.reference = None

    def _key(self):
        return (self.ni._mol_identity(self.mol), self.ni._grid_identity(self.grids),
                self.ni._evaluator_identity())

    def _prepare(self):
        start = time.perf_counter()
        ni, mol, grids = numint.NumInt(), self.mol, self.grids
        rho = np.empty((4, len(grids.weights)))
        end = 0
        for ao, mask, weights, _ in ni.block_loop(mol, grids, mol.nao, 1, max(1., self.max_memory)):
            begin, end = end, end + len(weights)
            rho[:, begin:end] = numint.eval_rho(mol, ao, self.dm0, xctype='NLC', hermi=1)
        keep = rho[0] >= 1e-8
        r = np.ascontiguousarray(rho[0, keep])
        grad = np.ascontiguousarray(rho[1:4, keep])
        xyz = np.ascontiguousarray(grids.coords[keep])
        weights = np.ascontiguousarray(grids.weights[keep])
        n = len(r)
        gamma = np.sum(grad**2, axis=0)
        ((b, c), factor), = ni.nlc_coeff('VV10')
        kfac = b*1.5*np.pi*(9*np.pi)**(-1./6.)
        omega = np.sqrt(c*gamma**2/r**4 + 4*np.pi/3*r)
        kappa = kfac*r**(1./6.)
        optimized = self._native and self.algorithm != 'legacy'
        uwabce = None if optimized else np.zeros((6, n))
        omega_deriv = np.zeros((5, n))
        if n:
            if not optimized:
                _call('VXC_vv10nlc_hessian_eval_UWABCE',
                      [*uwabce, xyz, weights, r, omega, kappa], ctypes.c_int(n))
            _call('VXC_vv10nlc_hessian_eval_omega_derivative',
                  [*omega_deriv, r, gamma], ctypes.c_double(c), ctypes.c_int(n))
        dk = kfac/6*r**(-5./6.)
        d2k = -5*kfac/36*r**(-11./6.)
        result = dict(keep=keep, r=r, grad=grad, xyz=xyz, weights=weights,
                      omega=omega, kappa=kappa,
                      omega_deriv=omega_deriv, dk=dk, d2k=d2k,
                      factor=factor)
        if optimized:
            from ._native_ml26 import vv10_prepare
            result.update(vv10_prepare(result, max_memory=self.max_memory, stats=self.stats))
            del result['xyz']
        else:
            result.update(uwabc=uwabce[:5].copy(), f_gamma=r*omega_deriv[1]*uwabce[1])
        for value in result.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        self.stats['preparations'] += 1
        self.stats['preparation_seconds'] += time.perf_counter()-start
        return result

    def _direction_fields(self, ref, rho1, max_memory):
        """Common exact pair kernel and grid chain rule for both consumers."""
        count, n, nfull = len(rho1), len(ref['r']), len(ref['keep'])
        rho1 = rho1[:, :, ref['keep']]
        rt = np.ascontiguousarray(rho1[:, 0])
        gt = np.ascontiguousarray(2*np.einsum('dg,tdg->tg', ref['grad'], rho1[:, 1:4]))
        # Measurements favor the old exact directional contraction for one
        # vector, and shared pair blocks for multiple vectors. Both reuse the
        # faster symmetric reference preparation.
        scalar = self.algorithm == 'batched' and count == 1
        if self._native and self.algorithm != 'legacy' and not scalar:
            from ._native_ml26 import vv10_hessian
            fr, fg = vv10_hessian(ref, rt, gt, max_memory=max_memory,
                                  stats=self.stats, batch=self.algorithm == 'batched')
        elif self._native:
            from ._native_ml26 import vv10_direction
            fr, fg = vv10_direction(ref, rt, gt, max_memory=max_memory, stats=self.stats)
        else:
            fr, fg = np.empty((count, n)), np.empty((count, n))
            dwdr, dwdg, d2wdr2, d2wdg2, d2wdrdg = ref['omega_deriv']
            _call('VXC_vv10nlc_hessian_eval_f_t',
                  [fr, fg, ref['xyz'], ref['weights'], ref['r'], ref['omega'], ref['kappa'],
                   *ref['uwabc'], dwdr, dwdg, ref['dk'], d2wdr2, d2wdg2, d2wdrdg, ref['d2k'], rt, gt],
                  ctypes.c_int(n), ctypes.c_int(count))
        full = np.zeros((count, 4, nfull))
        full[:, 0, ref['keep']] = fr*ref['weights']
        full[:, 1:4, ref['keep']] = 2*ref['weights']*(
            ref['grad'][None]*fg[:, None]+rho1[:, 1:4]*ref['f_gamma'])
        return full

    def apply(self, dms):
        if self.key != self._key():
            raise RuntimeError('VV10 response reference changed; generate a new response closure')
        start = time.perf_counter()
        ref = self.reference if self.reference is not None else self._prepare()
        retained = sum(a.nbytes for a in ref.values() if isinstance(a, np.ndarray))+self.dm0.nbytes
        if self.reference is None and self._retain and retained <= self.max_memory*1e6*.25:
            self.reference = ref
            self.stats['retained_bytes'] = retained
        dms = np.asarray(dms, dtype=np.float64)
        single = dms.ndim == 2
        if single:
            dms = dms[None]
        nao = self.mol.nao
        if dms.ndim != 3 or dms.shape[1:] != (nao, nao):
            raise ValueError('VV10 response requires total-density trial matrices')
        result = np.zeros_like(dms)
        n, nfull = len(ref['r']), len(ref['keep'])
        live = sum(a.nbytes for a in ref.values() if isinstance(a, np.ndarray)) + self.dm0.nbytes
        remaining = max(0., self.max_memory*1e6-live)
        per_trial = (8*nfull + 12*n + 3*nao*nao)*8
        batch = max(1, min(len(dms), int(remaining*.5/max(1, per_trial))))
        ni = numint.NumInt()
        for first in range(0, len(dms), batch):
            count = min(batch, len(dms)-first)
            self.stats['max_trial_batch'] = max(self.stats['max_trial_batch'], count)
            if not n:
                continue
            block_memory = max(1., (remaining-per_trial*count)/1e6)
            rho1 = np.empty((count, 4, nfull))
            end = 0
            for ao, mask, weights, _ in ni.block_loop(self.mol, self.grids, nao, 1, block_memory):
                begin, end = end, end+len(weights)
                for t in range(count):
                    rho1[t, :, begin:end] = numint.eval_rho(
                        self.mol, ao, dms[first+t], xctype='NLC', hermi=0)
            full = self._direction_fields(ref, rho1, max(0., (remaining-per_trial*count)/1e6))
            del rho1
            end = 0
            for ao, mask, weights, _ in ni.block_loop(self.mol, self.grids, nao, 1, block_memory):
                begin, end = end, end+len(weights)
                for t in range(count):
                    weighted = np.einsum('xg,xgi->gi', full[t, 1:4, begin:end], ao[1:4])
                    v = lib.dot(ao[0].T, weighted)
                    result[first+t] += v+v.T
                    result[first+t] += lib.dot(ao[0].T, ao[0]*full[t, 0, begin:end, None])
            del full
        result *= ref['factor']
        self.stats['applications'] += 1
        self.stats['application_seconds'] += time.perf_counter()-start
        return result[0] if single else result

    def apply_orbitals(self, occupied, virtual, xs, ys):
        """Projected response using low-rank trial densities on the NLC grid.

        Pair arithmetic and its active-point threshold are identical to apply.
        Only the grid forward/adjoint contractions use occupied-space actions.
        """
        from ._orbital_response import (orbitals_on_grid, transition_density,
                                        potential_action)
        if self.key != self._key():
            raise RuntimeError('VV10 response reference changed; generate a new response closure')
        start = time.perf_counter()
        ref = self.reference if self.reference is not None else self._prepare()
        retained = sum(a.nbytes for a in ref.values() if isinstance(a, np.ndarray))+self.dm0.nbytes
        if self.reference is None and self._retain and retained <= self.max_memory*1e6*.25:
            self.reference = ref
            self.stats['retained_bytes'] = retained
        n, nfull, nt = len(ref['r']), len(ref['keep']), len(xs[0])
        result = [np.zeros((nt, v.shape[1], c.shape[1])) for c, v in zip(occupied, virtual)]
        if not n:
            self.stats['applications'] += 1
            self.stats['application_seconds'] += time.perf_counter()-start
            return result
        live = sum(a.nbytes for a in ref.values() if isinstance(a, np.ndarray)) + self.dm0.nbytes
        remaining = max(0., self.max_memory*1e6-live)
        per_trial = (8*nfull+12*n+3*self.mol.nao*sum(c.shape[1] for c in occupied))*8
        batch = max(1, min(nt, int(remaining*.5/max(1, per_trial))))
        ni = numint.NumInt()
        for first in range(0, nt, batch):
            last = min(nt, first+batch)
            count = last-first
            self.stats['max_trial_batch'] = max(self.stats['max_trial_batch'], count)
            memory = max(1., (remaining-per_trial*count)/1e6)
            # block_loop's standard AO estimate does not include batched
            # occupied/trial orbitals. Bound these separately, in bytes.
            per_point = 8*(4*self.mol.nao+(8*count+8)*max(c.shape[1] for c in occupied))
            blksize = max(56, min(11200, int(memory*1e6*.25/per_point)//56*56))
            rho1 = np.zeros((count, 4, nfull))
            u = [v @ (x[first:last]+y[first:last]) for v, x, y in zip(virtual, xs, ys)]
            end = 0
            for ao, _, weight, _ in ni.block_loop(self.mol, self.grids, self.mol.nao, 1, memory,
                                                 blksize=blksize):
                begin, end = end, end+len(weight)
                for c, variation in zip(occupied, u):
                    occ = orbitals_on_grid(ao, c)
                    trial = np.stack([a @ variation for a in ao], axis=1)
                    rho1[:, :, begin:end] += transition_density(occ, trial)[:, :4]
            full = self._direction_fields(ref, rho1, max(0., (remaining-per_trial*count)/1e6))
            del rho1
            actions = [np.zeros((count, self.mol.nao, c.shape[1])) for c in occupied]
            end = 0
            for ao, _, weight, _ in ni.block_loop(self.mol, self.grids, self.mol.nao, 1, memory,
                                                 blksize=blksize):
                begin, end = end, end+len(weight)
                for s, c in enumerate(occupied):
                    actions[s] += potential_action(ao, orbitals_on_grid(ao, c), full[:, :, begin:end])
            for s, v in enumerate(virtual):
                result[s][first:last] = ref['factor']*(v.T @ actions[s])
        self.stats['applications'] += 1
        self.stats['application_seconds'] += time.perf_counter()-start
        return result
