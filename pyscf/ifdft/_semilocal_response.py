"""Closure-owned, bounded cache of a weighted semilocal feature kernel."""

import numpy as np
from pyscf import lib


class SemilocalResponse:
    """Retain only the contracted kernel, never all feature Hessians.

    First feature derivatives are retained when the budget permits, for the
    mixer-Hessian chain rule. Native coefficient-contracted derivatives are
    evaluated in small chunks, independently of PySCF's AO-sized blocks;
    full feature Hessians are never materialized, even temporarily.
    """

    def __init__(self, evaluator, coefficients, spin, ngrid, max_memory):
        self.evaluator = evaluator
        self.coefficients = np.array(coefficients, copy=True)
        self.spin = spin
        self.nvar = 5 * (spin + 1)
        self.budget = max(0., max_memory) * 1e6 * .25
        self.blocks = {}
        self.retained_bytes = 0
        self.enabled = ngrid * self.nvar**2 * 8 <= self.budget
        self.reserved_bytes = ngrid * self.nvar**2 * 8 if self.enabled else 0
        self.ninvariant = 7 if spin else 3
        first_bytes = ngrid * evaluator.nfeatures * self.ninvariant * 8
        self.retain_first = self.enabled and self.reserved_bytes + first_bytes <= self.budget
        if self.retain_first:
            self.reserved_bytes += first_bytes
        derivative_slots = self.ninvariant * (self.ninvariant + 3) // 2
        temporary_per_point = (evaluator.nfeatures * self.ninvariant +
                               3 * (self.nvar**2 + derivative_slots)) * 8
        # The native bridge needs at least 256 points per worker. A fixed
        # 1120-point chunk silently limits preparation to four workers.
        parallel_chunk = max(1120, 256 * lib.num_threads())
        self.chunk_size = max(1, min(parallel_chunk, int(
            max(1., max_memory) * 1e6 * .1 / temporary_per_point)))

    def _uncached(self, rho, trials, weights):
        """Bound Jacobian and contracted-kernel scratch even when no cache fits."""
        rho, trials = np.asarray(rho), np.asarray(trials)
        ntrial = trials.shape[1 if self.spin else 0]
        shape = (ntrial, 2, 5, len(weights)) if self.spin else (ntrial, 5, len(weights))
        response = np.empty(shape)
        dfeatures = np.zeros((ntrial, self.evaluator.nfeatures))
        for start in range(0, len(weights), self.chunk_size):
            stop = min(len(weights), start + self.chunk_size)
            response[..., start:stop], direction = self.evaluator.eval_response_batch(
                rho[..., start:stop], trials[..., start:stop], weights[start:stop],
                self.coefficients, spin=self.spin)
            dfeatures += direction
        return response, dfeatures

    def _prepare(self, rho, weights):
        n = len(weights)
        kernel = np.empty((self.nvar, self.nvar, n))
        first = (np.empty((self.ninvariant, n, self.evaluator.nfeatures))
                 if self.retain_first else None)
        for start in range(0, n, self.chunk_size):
            stop = min(n, start + self.chunk_size)
            kernel[:, :, start:stop] = self.evaluator.prepare_response(
                np.asarray(rho)[..., start:stop], weights[start:stop],
                self.coefficients, spin=self.spin,
                first=None if first is None else first[:, start:stop, :])
        kernel.flags.writeable = False
        if first is not None:
            first.flags.writeable = False
        return kernel, first

    def first_derivatives(self, offset, rho, coefficients):
        """Contract retained first derivatives for the mixer-Hessian term.

        The outer potential pass may use different AO blocks from the kernel
        pass. Slice by grid position, and fall back if any requested interval
        is missing. Returned arrays are owned and may be scaled in place.
        """
        if not self.retain_first:
            return None
        rho = np.asarray(rho)
        n = rho.shape[-1]
        end = offset + n
        cursor = offset
        pieces = []
        for (begin, size), (_, first) in sorted(self.blocks.items()):
            if begin + size <= cursor:
                continue
            if begin > cursor or first is None:
                return None
            stop = min(end, begin + size)
            pieces.append((slice(cursor-offset, stop-offset),
                           first[:, cursor-begin:stop-begin, :]))
            cursor = stop
            if cursor == end:
                break
        if cursor != end:
            return None
        coeff = np.asarray(coefficients, dtype=np.float64).reshape(-1, self.evaluator.nfeatures)
        if len(pieces) == 1 and pieces[0][1].flags.c_contiguous:
            first = pieces[0][1]
            invariant = (coeff @ first.reshape(-1, self.evaluator.nfeatures).T).reshape(
                len(coeff), self.ninvariant, n)
        else:
            invariant = np.empty((len(coeff), self.ninvariant, n))
            for target, first in pieces:
                # Each invariant's grid/feature plane is a contiguous view,
                # even when the requested interval crosses cache blocks.
                for k in range(self.ninvariant):
                    np.matmul(coeff, first[k].T, out=invariant[:, k, target])
        if self.spin:
            result = np.empty((len(coeff), 2, 5, n))
            result[:, :, 0] = invariant[:, :2]
            result[:, 0, 1:4] = (2*invariant[:, 2, None]*rho[0, 1:4]
                                     + invariant[:, 3, None]*rho[1, 1:4])
            result[:, 1, 1:4] = (invariant[:, 3, None]*rho[0, 1:4]
                                     + 2*invariant[:, 4, None]*rho[1, 1:4])
            result[:, :, 4] = invariant[:, 5:7]
        else:
            result = np.empty((len(coeff), 5, n))
            result[:, 0] = invariant[:, 0]
            result[:, 1:4] = 2*invariant[:, 1, None]*rho[1:4]
            result[:, 4] = invariant[:, 2]
        return result

    def apply(self, offset, rho, trials, weights):
        evaluator, spin = self.evaluator, self.spin
        key = (offset, len(weights))
        prepared = self.blocks.get(key)
        if prepared is None:
            if not self.enabled:
                return self._uncached(rho, trials, weights)
            try:
                prepared = self._prepare(rho, weights)
            except MemoryError:
                self.blocks.clear()
                self.retained_bytes = 0
                self.enabled = False
            # Leave the exception handler before allocating fallback buffers,
            # so the failed preparation's traceback releases its arrays.
            if prepared is None:
                return self._uncached(rho, trials, weights)
            size = sum(a.nbytes for a in prepared if a is not None)
            if self.retained_bytes + size <= self.budget:
                self.blocks[key] = prepared
                self.retained_bytes += size
        kernel, first = prepared
        trials = np.asarray(trials)
        if spin:
            trials = np.moveaxis(trials, 0, 1)
        shape = trials.shape
        response = np.einsum('xyg,tyg->txg', kernel,
                             trials.reshape(len(trials), self.nvar, -1))
        if first is None:
            dfeatures = np.asarray([
                evaluator.eval_feature_directional_derivative(rho, trial, weights, spin=spin)
                for trial in trials
            ])
        else:
            rho = np.asarray(rho)
            if spin:
                ga, gb = rho[:, 1:4]
                da, db = trials[:, 0], trials[:, 1]
                direction = np.stack((
                    da[:, 0], db[:, 0],
                    2*np.einsum('xg,txg->tg', ga, da[:, 1:4]),
                    np.einsum('xg,txg->tg', ga, db[:, 1:4])
                    + np.einsum('xg,txg->tg', gb, da[:, 1:4]),
                    2*np.einsum('xg,txg->tg', gb, db[:, 1:4]),
                    da[:, 4], db[:, 4]), axis=1)
            else:
                direction = np.stack((trials[:, 0],
                    2*np.einsum('xg,txg->tg', rho[1:4], trials[:, 1:4]),
                    trials[:, 4]), axis=1)
            # Stack directly in trial/invariant/grid order. Both reshapes
            # below are views; neither operand needs full-Jacobian packing.
            dfeatures = (direction.reshape(len(trials), -1)
                         @ first.reshape(-1, self.evaluator.nfeatures))
        return response.reshape(shape), dfeatures
