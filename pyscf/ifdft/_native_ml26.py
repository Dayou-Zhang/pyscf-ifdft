"""Private native ML26 kernels; functional normalization stays in the mixer."""

import ctypes
import time

import numpy as np
from pyscf import lib
from pyscf.dft import numint, xc_deriv

from ._libifxc import _lib

_ptr = ctypes.c_void_p
_lib.IFDFT_r35_prepare.argtypes = [ctypes.c_size_t, _ptr, ctypes.c_double,
                                  ctypes.c_int, ctypes.c_int, _ptr]
_lib.IFDFT_r35_eval.argtypes = [ctypes.c_size_t, _ptr, _ptr, ctypes.c_double,
                               ctypes.c_double,
                               ctypes.c_int, ctypes.c_int, _ptr, _ptr, _ptr, _ptr]
_lib.IFDFT_r35_direction.argtypes = [ctypes.c_size_t, ctypes.c_size_t,
                                    _ptr, _ptr, _ptr, _ptr, ctypes.c_double, ctypes.c_double,
                                    ctypes.c_int, _ptr, _ptr]
_lib.IFDFT_r35_prepare_curvature.argtypes = [ctypes.c_size_t, _ptr, _ptr,
                                          ctypes.c_double, ctypes.c_int, _ptr]
_lib.IFDFT_vv10_pairs.argtypes = [ctypes.c_size_t, _ptr, _ptr, _ptr, _ptr,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_size_t, _ptr,
                                 ctypes.POINTER(ctypes.c_int)]
_lib.IFDFT_vv10_direction.argtypes = ([ctypes.c_size_t] + [_ptr]*8
    + [ctypes.c_int, ctypes.c_size_t, _ptr, ctypes.POINTER(ctypes.c_int)])
_lib.IFDFT_vv10_reference.argtypes = ([ctypes.c_size_t] + [_ptr]*4
    + [ctypes.c_int, ctypes.c_size_t, _ptr, ctypes.POINTER(ctypes.c_int)])
_lib.IFDFT_vv10_hessian.argtypes = ([ctypes.c_size_t]*2 + [_ptr]*9
    + [ctypes.c_int, ctypes.c_size_t, _ptr, ctypes.POINTER(ctypes.c_int)])
for _name in ('IFDFT_r35_prepare', 'IFDFT_r35_eval', 'IFDFT_r35_direction',
              'IFDFT_r35_prepare_curvature',
              'IFDFT_vv10_pairs', 'IFDFT_vv10_direction',
              'IFDFT_vv10_reference', 'IFDFT_vv10_hessian'):
    getattr(_lib, _name).restype = ctypes.c_int


def _address(array):
    return None if array is None else array.ctypes.data_as(_ptr)


def vv10_prepare(ref, *, max_memory=2000, stats=None):
    """Cache local curvature and U/W; discard the three higher pair moments."""
    start = time.perf_counter()
    r = ref['r']
    xyz = np.ascontiguousarray(ref['xyz'].T)
    rw = np.ascontiguousarray(r*ref['weights'])
    moments = np.empty((5, len(r)))
    budget = int(max(0., max_memory)*1e6*.25)
    symmetric = ctypes.c_int()
    status = _lib.IFDFT_vv10_reference(len(r), *map(_address,
        (xyz, ref['omega'], ref['kappa'], rw)), lib.num_threads(), budget,
        _address(moments), ctypes.byref(symmetric))
    if status:
        raise RuntimeError('Native VV10 reference evaluation failed')
    u, w, a, b, c = moments
    wr, wg, wrr, wgg, wrg = ref['omega_deriv']
    dk = ref['dk']
    local = np.array([
        2*(u*dk+w*wr)+r*(u*ref['d2k']+w*wrr+a*dk**2+2*b*dk*wr+c*wr**2),
        w*wg+r*(w*wrg+b*dk*wg+c*wr*wg),
        r*(w*wgg+c*wg**2)])
    if stats is not None:
        stats['reference_symmetric_pairs'] = bool(symmetric.value)
        threads = min(lib.num_threads(), (len(r)+255)//256)
        stats['reference_scratch_bytes'] = 5*len(r)*8*threads if symmetric.value else 0
        stats['reference_pair_seconds'] = time.perf_counter()-start
    # The previous directional kernel is cheaper for a single vector. Retain
    # U/W for that exact scalar path, while discarding the three higher moments.
    return dict(local=local, f_gamma=r*wg*w, xyz_soa=xyz, uwabc=moments[:2].copy())


def vv10_hessian(ref, rt, gt, *, max_memory=2000, stats=None, batch=True):
    """Apply local curvature plus exact pair blocks shared across directions."""
    rt, gt = np.asarray(rt), np.asarray(gt)
    n = len(ref['r'])
    if (np.iscomplexobj(rt) or np.iscomplexobj(gt) or rt.ndim != 2
            or rt.shape != gt.shape or rt.shape[1] != n):
        raise ValueError('VV10 directions must have real shape (trial, grid)')
    rt, gt = np.asarray(rt, dtype=float), np.asarray(gt, dtype=float)
    if 'local' not in ref:
        ref = dict(ref, **vv10_prepare(ref, max_memory=max_memory))
    result = np.empty((2, len(rt), n))
    threads = min(lib.num_threads(), max(1, (n+255)//256))
    # Reserve the rest of this budget for input/output fields and AO blocks.
    budget = int(max(0., max_memory)*1e6*.25)
    per_trial = 2*n*8*threads
    chunk = max(1, min(len(rt), budget//max(1, per_trial))) if batch else 1
    symmetric = ctypes.c_int()
    start = time.perf_counter()
    for first in range(0, len(rt), chunk):
        last = min(len(rt), first+chunk)
        qr = np.ascontiguousarray(rt[first:last]*ref['weights'])
        qg = np.ascontiguousarray(gt[first:last]*ref['weights'])
        values = np.empty((2, last-first, n))
        arrays = (ref['xyz_soa'], ref['omega'], ref['kappa'], ref['r'],
                  *ref['omega_deriv'][:2], ref['dk'], qr, qg)
        status = _lib.IFDFT_vv10_hessian(n, last-first, *map(_address, arrays),
            lib.num_threads(), budget, _address(values), ctypes.byref(symmetric))
        if status:
            raise RuntimeError('Native VV10 batched Hessian evaluation failed')
        lrr, lrg, lgg = ref['local']
        values[0] += lrr*rt[first:last]+lrg*gt[first:last]
        values[1] += lrg*rt[first:last]+lgg*gt[first:last]
        result[:, first:last] = values
        if stats is not None:
            stats['symmetric_pairs'] = bool(symmetric.value)
            stats['pair_traversals'] = stats.get('pair_traversals', 0)+int(n > 0)
            stats['pair_directions'] = stats.get('pair_directions', 0)+last-first
            stats['pair_max_batch'] = max(stats.get('pair_max_batch', 0), last-first)
            stats['pair_scratch_bytes'] = max(stats.get('pair_scratch_bytes', 0),
                per_trial*(last-first) if symmetric.value else 0)
    if stats is not None:
        stats['pair_seconds'] = stats.get('pair_seconds', 0.)+time.perf_counter()-start
    return result


def vv10_direction(ref, rt, gt, *, max_memory=2000, stats=None):
    """Exact directional density/gamma derivatives of the VV10 potential."""
    start = time.perf_counter()
    r, weights = ref['r'], ref['weights']
    dwdr, dwdg, d2wdr2, d2wdg2, d2wdrdg = ref['omega_deriv']
    u, w = ref['uwabc'][:2]
    xyz = ref.get('xyz_soa')
    if xyz is None:
        xyz = np.ascontiguousarray(ref['xyz'].T)
    rw = np.ascontiguousarray(r * weights)
    fr, fg = np.empty_like(rt), np.empty_like(gt)
    budget = int(max(0., max_memory) * 1e6 * .25)
    symmetric = ctypes.c_int()
    for t in range(len(rt)):
        omega_t = np.ascontiguousarray(dwdr*rt[t] + dwdg*gt[t])
        kappa_t = np.ascontiguousarray(ref['dk']*rt[t])
        direction = np.empty((3, len(r)))
        arrays = (xyz, ref['omega'], ref['kappa'], rw, weights, rt[t], omega_t, kappa_t)
        status = _lib.IFDFT_vv10_direction(
            len(r), *map(_address, arrays), lib.num_threads(), budget,
            _address(direction), ctypes.byref(symmetric))
        if status:
            raise RuntimeError('Native VV10 directional evaluation failed')
        df, du, dw = direction
        fr[t] = (df + rt[t]*(u*ref['dk'] + w*dwdr)
                 + r*(du*ref['dk'] + u*ref['d2k']*rt[t]
                      + dw*dwdr + w*(d2wdr2*rt[t] + d2wdrdg*gt[t])))
        fg[t] = rt[t]*w*dwdg + r*(dw*dwdg + w*(d2wdrdg*rt[t] + d2wdg2*gt[t]))
    if stats is not None:
        stats['symmetric_pairs'] = bool(symmetric.value)
        stats['pair_traversals'] = stats.get('pair_traversals', 0)+len(rt)*int(len(r) > 0)
        stats['pair_directions'] = stats.get('pair_directions', 0)+len(rt)
        stats['pair_max_batch'] = max(stats.get('pair_max_batch', 0), int(len(rt) > 0))
        threads = min(lib.num_threads(), (len(r)+255)//256)
        stats['pair_scratch_bytes'] = max(stats.get('pair_scratch_bytes', 0),
            3*len(r)*8*threads if symmetric.value else 0)
        stats['pair_seconds'] = stats.get('pair_seconds', 0.)+time.perf_counter()-start
    return fr, fg


_NGA_B10 = 0.893686
_ELF_DENSITY_FLOOR = 1e-6


class R35Block:
    """Shared density/ELF polynomials and lazy curvature for all four betas.

    Keeping beta-specific eta streaming avoids retaining four stretched AO
    blocks. Curvature belongs to this block and is never built for energies
    or first derivatives alone.
    """

    def __init__(self, rho, *, deriv):
        rho = np.asarray(rho)
        if np.iscomplexobj(rho) or rho.ndim != 3 or rho.shape[:2] != (2, 7):
            raise ValueError('Native Rung3.5 requires real (2, 7, ngrid) density')
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        self.n = rho.shape[-1]
        self.deriv = bool(deriv)
        self.prepared = np.empty((2, self.n, 25 if deriv else 8))
        self._curvature = None
        status = _lib.IFDFT_r35_prepare(self.n, _address(rho), _ELF_DENSITY_FLOOR,
                                        self.deriv, lib.num_threads(), _address(self.prepared))
        if status:
            raise RuntimeError('Native Rung3.5 preparation failed')

    def evaluate(self, rho, beta):
        eta = np.ascontiguousarray(np.asarray(rho)[:, 6], dtype=np.float64)
        if eta.shape != (2, self.n) or not np.isfinite(beta) or beta <= 0:
            raise ValueError('Invalid Rung3.5 eta shape or beta')
        local, b05 = np.empty((2, self.n)), np.empty(self.n)
        dlocal = np.empty((2, 6, self.n)) if self.deriv else None
        db05 = np.empty_like(dlocal) if self.deriv else None
        status = _lib.IFDFT_r35_eval(self.n, _address(self.prepared), _address(eta),
                                    beta, _NGA_B10,
                                    self.deriv, lib.num_threads(), _address(local), _address(b05),
                                    _address(dlocal), _address(db05))
        if status:
            raise RuntimeError('Native Rung3.5 evaluation failed')
        return (local, b05, dlocal, db05) if self.deriv else (local, b05)

    def hessian_direction(self, rho, directions, beta):
        """Analytic HVPs for a batch of real density-coordinate directions.

        As in ``evaluate``, only eta may differ from the prepared reference.
        Results have shape (ntrial, 2, 6, ngrid); slot 4 of the seven-slot
        input is unused. Preparation and all outputs belong to one AO block.
        """
        rho, directions = np.asarray(rho), np.asarray(directions)
        if (not self.deriv or np.iscomplexobj(rho)
                or rho.shape != (2, 7, self.n)
                or np.iscomplexobj(directions) or directions.ndim != 4
                or directions.shape[1:] != rho.shape
                or not np.isfinite(beta) or beta <= 0):
            raise ValueError('Invalid Rung3.5 HVP reference, directions or beta')
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        directions = np.ascontiguousarray(directions, dtype=np.float64)
        ntrial = directions.shape[0]
        local = np.empty((ntrial, 2, 6, self.n))
        b05 = np.empty_like(local)
        if ntrial and self.n:
            if self._curvature is None:
                curvature = np.empty((2, self.n, 30))
                status = _lib.IFDFT_r35_prepare_curvature(
                    self.n, _address(rho), _address(self.prepared),
                    _ELF_DENSITY_FLOOR, lib.num_threads(), _address(curvature))
                if status:
                    raise RuntimeError('Native Rung3.5 curvature preparation failed')
                self._curvature = curvature
            status = _lib.IFDFT_r35_direction(
                self.n, ntrial, _address(self.prepared), _address(self._curvature), _address(rho),
                _address(directions), beta, _NGA_B10, lib.num_threads(),
                _address(local), _address(b05))
            if status:
                raise RuntimeError('Native Rung3.5 directional evaluation failed')
        return local, b05


def vv10(rho, coords, weights, *, deriv, max_memory):
    """Exact PySCF VV10 self-grid energy, optionally with GGA derivatives.

    The established 1e-8 density threshold is unchanged. A zero memory budget
    selects the native row-owned traversal rather than an extra allocation.
    """
    rho = np.asarray(rho, dtype=np.float64)
    coords, weights = np.asarray(coords), np.asarray(weights)
    if rho.ndim != 2 or rho.shape[0] != 4 or coords.shape != (rho.shape[1], 3) or weights.shape != (rho.shape[1],):
        raise ValueError('Invalid VV10 density or grid shape')
    keep = rho[0] >= 1e-8
    r = rho[:, keep]
    n = r.shape[1]
    potential = np.zeros_like(rho) if deriv else None
    if n == 0:
        return 0., potential, dict(vv10_active_points=0, vv10_symmetric=False)
    density = r[0]
    gamma = np.sum(r[1:4]**2, axis=0)
    xyz = np.ascontiguousarray(coords[keep].T)
    rw = np.ascontiguousarray(density * weights[keep])
    energy = 0.
    raw = np.zeros((2, n)) if deriv else None
    symmetric = ctypes.c_int()
    budget = int(max(0., max_memory) * 1e6 * .25)
    for (b, c), factor in numint.NumInt().nlc_coeff('VV10'):
        kfac = b * 1.5 * np.pi * (9*np.pi)**(-1./6.)
        omega_term = c * (gamma / density**2)**2
        omega = np.sqrt(omega_term + 4*np.pi/3*density)
        kappa = kfac * density**(1./6.)
        fuw = np.empty((3 if deriv else 1, n))
        status = _lib.IFDFT_vv10_pairs(n, _address(xyz), _address(omega), _address(kappa),
                                       _address(rw), bool(deriv), lib.num_threads(), budget, _address(fuw),
                                       ctypes.byref(symmetric))
        if status:
            raise RuntimeError('Native VV10 pair evaluation failed')
        f = fuw[0]
        offset = (3 / b**2)**.75 / 32
        energy += factor * np.dot(rw, offset + .5*f)
        if deriv:
            u, w = fuw[1:]
            dwdr = (.5*(4*np.pi/3)*density-2*omega_term)/omega
            # Algebraically the same expression, with its finite gamma=0 limit.
            dwdg = c * gamma / (density**3 * omega)
            raw[0] += factor*(offset+f+1.5*(u*kappa/6+w*dwdr))
            raw[1] += factor*1.5*w*dwdg
    if deriv:
        potential[:, keep] = xc_deriv.transform_vxc(r, raw, 'GGA', spin=0)
    return float(energy), potential, dict(vv10_active_points=n, vv10_symmetric=bool(symmetric.value))
