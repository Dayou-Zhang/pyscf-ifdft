from __future__ import annotations

import numpy as np
from pyscf import lib
from pyscf.dft import xc_deriv
from ._libifxc import MGGAResult, _as_output

from .backends.libifxc import IFXCFeatureSet


class IFXCEvaluator:
    def __init__(self, feature_set: str = "ml25"):
        self.feature_set = feature_set
        self._backend = IFXCFeatureSet(self.feature_set)
        self._cache_semilocal_response = True
        self._sigma_workspace = None

    def close(self):
        self._backend.close()
        self._sigma_workspace = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def new_evaluator(self):
        return type(self)(self.feature_set)

    @property
    def nfeatures(self) -> int:
        return self._backend.nfeatures

    def feature_labels(self) -> tuple[str, ...]:
        return self._backend.feature_labels()

    @staticmethod
    def _normalize_mgga_rho(rho) -> np.ndarray:
        arr = np.asarray(rho, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected a single MGGA rho array, got shape {arr.shape}")
        if arr.shape[0] == 6:
            arr = np.asarray(arr[[0, 1, 2, 3, 5], :], dtype=np.float64, order="C")
        if arr.shape[0] != 5:
            raise ValueError(f"Expected 5 or 6 MGGA rho components, got shape {arr.shape}")
        return arr

    @staticmethod
    def _split_uks_rho(rho):
        if isinstance(rho, tuple) and len(rho) == 2:
            return rho
        arr = np.asarray(rho, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[0] != 2:
            raise ValueError(f"Expected UKS rho pair, got shape {arr.shape}")
        return arr[0], arr[1]

    @classmethod
    def _semilocal_input(cls, rho, *, spin: int, sigma_out=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if spin == 0:
            rho_arr = cls._normalize_mgga_rho(rho)
            grad = rho_arr[1:4]
            sigma = np.empty((1, grad.shape[-1])) if sigma_out is None else sigma_out
            np.einsum('xg,xg->g', grad, grad, out=sigma[0])
            return (
                np.asarray(rho_arr[0:1], dtype=np.float64, order="C"),
                np.asarray(sigma, dtype=np.float64, order="C"),
                np.asarray(rho_arr[4:5], dtype=np.float64, order="C"),
            )
        if spin == 1:
            rho_a, rho_b = cls._split_uks_rho(rho)
            rho_a = cls._normalize_mgga_rho(rho_a)
            rho_b = cls._normalize_mgga_rho(rho_b)
            if rho_a.shape[1] != rho_b.shape[1]:
                raise ValueError("Alpha and beta rho arrays must have the same grid size")
            grad_a = rho_a[1:4]
            grad_b = rho_b[1:4]
            sigma = np.empty((3, rho_a.shape[1])) if sigma_out is None else sigma_out
            np.einsum('xg,xg->g', grad_a, grad_a, out=sigma[0])
            np.einsum('xg,xg->g', grad_a, grad_b, out=sigma[1])
            np.einsum('xg,xg->g', grad_b, grad_b, out=sigma[2])
            if isinstance(rho, np.ndarray) and rho.ndim == 3 and rho.dtype == np.float64:
                # The native leading dimensions accept the spin stride directly.
                return rho[:, 0, :], sigma, rho[:, -1, :]
            return (
                np.asarray([rho_a[0], rho_b[0]], dtype=np.float64, order="C"),
                sigma,
                np.asarray([rho_a[4], rho_b[4]], dtype=np.float64, order="C"),
            )
        raise ValueError(f"Unsupported spin {spin}")

    def _inputs(self, rho, spin):
        # Inspect a spin channel without stacking a tuple of density arrays.
        n = np.shape(rho[0] if spin else rho)[-1]
        components = 3 if spin else 1
        work = self._sigma_workspace
        if work is None or work.shape[0] != components or work.shape[1] < n:
            work = self._sigma_workspace = np.empty((components, n))
        return self._semilocal_input(rho, spin=spin, sigma_out=work[:, :n])

    @classmethod
    def _density(cls, rho, spin):
        if spin == 0:
            return cls._normalize_mgga_rho(rho)
        if spin != 1:
            raise ValueError(f"Unsupported spin {spin}")
        a, b = cls._split_uks_rho(rho)
        a, b = cls._normalize_mgga_rho(a), cls._normalize_mgga_rho(b)
        if a.shape != b.shape:
            raise ValueError("Alpha and beta rho arrays must have the same shape")
        arr = np.asarray(rho)
        if arr.ndim == 3 and arr.shape[1] == 5 and arr.dtype == np.float64:
            return arr
        return np.asarray((a, b))

    @classmethod
    def _trials(cls, rho, spin, npoints):
        array = np.asarray(rho, dtype=np.float64)
        if spin:
            if array.ndim != 4 or array.shape[0] != 2:
                raise ValueError("Expected trial shape (2, ntrial, 5 or 6, npoints)")
            array = np.moveaxis(array, 0, 1)
        elif array.ndim != 3:
            raise ValueError("Expected trial shape (ntrial, 5 or 6, npoints)")
        if array.shape[-1] != npoints or array.shape[-2] not in (5, 6) or not len(array):
            raise ValueError("Reference and trial densities must have matching grid sizes and 5 or 6 components")
        if array.shape[-2] == 6:
            array = array[..., [0, 1, 2, 3, 5], :]
        return array

    @staticmethod
    def _directions(rho, trials, spin):
        if spin:
            ga, gb = rho[:, 1:4]
            da, db = trials[:, 0], trials[:, 1]
            return np.asarray((
                da[:, 0], db[:, 0],
                2*np.einsum('xg,txg->tg', ga, da[:, 1:4]),
                np.einsum('xg,txg->tg', ga, db[:, 1:4]) +
                np.einsum('xg,txg->tg', gb, da[:, 1:4]),
                2*np.einsum('xg,txg->tg', gb, db[:, 1:4]),
                da[:, 4], db[:, 4])).transpose(1, 0, 2)
        return np.asarray((trials[:, 0],
            2*np.einsum('xg,txg->tg', rho[1:4], trials[:, 1:4]),
            trials[:, 4])).transpose(1, 0, 2)

    @staticmethod
    def _first_output(first, spin):
        return (MGGAResult(vrho=first[:2], vsigma=first[2:5], vtau=first[5:7])
                if spin else MGGAResult(vrho=first[:1], vsigma=first[1:2], vtau=first[2:3]))

    @staticmethod
    def _weights(weights, n):
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"weights must have shape ({n},)")
        return w

    def eval_integral_features(self, rho, weight, *, spin: int, out=None) -> np.ndarray:
        return self._backend.integrate(*self._inputs(rho, spin),
                                       weight, spin=spin, out=out)

    def eval_local_values(self, rho, *, spin: int) -> np.ndarray:
        return self._backend.exc(*self._inputs(rho, spin), spin=spin).zk

    def _validated_feature_coefficients(self, coefficients) -> np.ndarray:
        coeff = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        if coeff.size != self.nfeatures:
            raise ValueError(f"Expected {self.nfeatures} feature coefficients, got {coeff.size}")
        return coeff

    def eval_weighted_first_derivatives(self, rho, weight, coefficients, *, spin: int, out=None):
        coeff = self._validated_feature_coefficients(coefficients)
        r = self._density(rho, spin)
        target = _as_output(out, r.shape, "out")
        self.eval_weighted_first_derivatives_batch(r, weight, coeff[None], spin=spin, out=target[None])
        return target

    def eval_weighted_first_derivatives_batch(self, rho, weight, coefficients, *, spin: int, out=None):
        r = self._density(rho, spin)
        coeffs = np.asarray(coefficients, dtype=np.float64)
        if coeffs.ndim == 1:
            coeffs = coeffs.reshape(1, -1)
        if coeffs.ndim != 2 or coeffs.shape[1] != self.nfeatures:
            raise ValueError(f"Expected feature coefficient batch with trailing size {self.nfeatures}")
        w = self._weights(weight, r.shape[-1])
        result = _as_output(out, (len(coeffs),)+r.shape, "out")
        d = self._backend.vxc_contracted(*self._inputs(r, spin), coeffs, spin=spin)
        if spin:
            result[:, 0, 0], result[:, 1, 0] = d.vrho[:, 0], d.vrho[:, 1]
            result[:, 0, 1:4] = 2*d.vsigma[:, 0, None]*r[0, 1:4]+d.vsigma[:, 1, None]*r[1, 1:4]
            result[:, 1, 1:4] = d.vsigma[:, 1, None]*r[0, 1:4]+2*d.vsigma[:, 2, None]*r[1, 1:4]
            result[:, :, 4] = d.vtau
        else:
            result[:, 0] = d.vrho[:, 0]
            result[:, 1:4] = 2*d.vsigma[:, 0, None]*r[1:4]
            result[:, 4] = d.vtau[:, 0]
        result *= w
        return result

    def prepare_response(self, rho, weight, coefficients, *, spin, first=None):
        """Evaluate the contracted Hessian and optional full Jacobian in one call."""
        r = self._density(rho, spin)
        coeff = self._validated_feature_coefficients(coefficients)
        w = self._weights(weight, r.shape[-1])
        jacobian = self._first_output(first, spin) if first is not None else None
        d = self._backend.vxc_fxc_contracted(
            *self._inputs(r, spin), coeff, spin=spin, jacobian=jacobian)
        def unpack(a):
            return a[0].T if spin else a[0, 0]
        vxc = (None, unpack(d.vsigma), None, None)
        fxc = (unpack(d.v2rho2), unpack(d.v2rhosigma), unpack(d.v2sigma2),
               None, unpack(d.v2tau2), None, unpack(d.v2rhotau), None, None,
               unpack(d.v2sigmatau))
        nv = 5*(spin+1)
        kernel = xc_deriv.transform_fxc(r, vxc, fxc, 'MGGA', spin=spin).reshape(nv, nv, -1)
        kernel *= w
        if first is not None:
            first *= w[None, :, None]
        return kernel

    def eval_feature_directional_derivative(self, rho0, rho1, weight, *, spin: int, out=None):
        r = self._density(rho0, spin)
        trial = self._density(rho1, spin)
        if trial.shape != r.shape:
            raise ValueError("Reference and trial densities must have matching shapes")
        w = self._weights(weight, r.shape[-1])
        result = _as_output(out, (self.nfeatures,), "out")
        result.fill(0)
        block = max(2048, 256 * lib.num_threads())
        for begin in range(0, r.shape[-1], block):
            end = min(r.shape[-1], begin + block)
            rb, tb = r[..., begin:end], trial[..., begin:end]
            first = np.empty((7 if spin else 3, end-begin, self.nfeatures))
            self._backend.vxc(*self._inputs(rb, spin), spin=spin,
                              out=self._first_output(first, spin))
            result += np.einsum('kgf,kg,g->f', first,
                self._directions(rb, tb[None], spin)[0], w[begin:end])
        return result

    def eval_weighted_second_derivative_response(self, rho0, rho1, weight, coefficients, *, spin: int, out=None):
        trial = self._density(rho1, spin)
        target = _as_output(out, trial.shape, "out")
        batch = trial[:, None] if spin else trial[None]
        self.eval_response_batch(rho0, batch, weight, coefficients, spin=spin, out_kernel=target[None])
        return target

    def eval_response_batch(self, rho0, rho1_batch, weight, coefficients, *, spin: int,
                            out_kernel=None, out_dfeatures=None):
        r = self._density(rho0, spin)
        n = r.shape[-1]
        trials = self._trials(rho1_batch, spin, n)
        w = self._weights(weight, n)
        coeff = self._validated_feature_coefficients(coefficients)
        output = _as_output(out_kernel, trials.shape, "out_kernel")
        dfeatures = _as_output(out_dfeatures, (len(trials), self.nfeatures), "out_dfeatures")
        dfeatures.fill(0)
        # Stream bounded scratch even when called independently of a cache.
        block = max(2048, 256 * lib.num_threads())
        for begin in range(0, n, block):
            end = min(n, begin+block)
            rb, tb = r[..., begin:end], trials[..., begin:end]
            first = np.empty((7 if spin else 3, end-begin, self.nfeatures))
            kernel = self.prepare_response(rb, w[begin:end], coeff, spin=spin, first=first)
            direction = self._directions(rb, tb, spin)
            dfeatures += np.einsum('kgf,tkg->tf', first, direction, optimize=False)
            output[..., begin:end] = np.einsum('xyg,tyg->txg', kernel,
                tb.reshape(len(trials), 5*(spin+1), -1)).reshape(tb.shape)
        return output, dfeatures
