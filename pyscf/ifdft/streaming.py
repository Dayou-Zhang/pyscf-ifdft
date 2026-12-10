from __future__ import annotations

from time import perf_counter
import numpy as np

from pyscf import lib
from pyscf.dft import numint

from ._ao_contraction import _dot_ao_ao_sparse, _tau_dot_sparse


def _as_rks_trial_batch(dms):
    arr = np.asarray(dms)
    if arr.ndim == 2:
        return arr[np.newaxis, ...], True, arr
    if arr.ndim == 3:
        return arr, False, dms
    raise ValueError(f"Expected an RKS density matrix or batch, got shape {arr.shape}")


def _as_uks_trial_batch(dms):
    if isinstance(dms, np.ndarray):
        if dms.ndim == 2:
            dm = 0.5 * dms
            return dm[np.newaxis, ...], dm[np.newaxis, ...], True, dms
        if dms.ndim == 3 and dms.shape[0] == 2:
            return dms[0][np.newaxis, ...], dms[1][np.newaxis, ...], True, dms
        if dms.ndim == 4 and dms.shape[0] == 2:
            return dms[0], dms[1], False, (dms[0], dms[1])
        if dms.ndim == 4 and dms.shape[1] == 2:
            dms = np.moveaxis(dms, 1, 0)
            return dms[0], dms[1], False, (dms[0], dms[1])
    if isinstance(dms, (tuple, list)) and len(dms) == 2:
        dma = np.asarray(dms[0])
        dmb = np.asarray(dms[1])
        if dma.ndim == 2 and dmb.ndim == 2:
            return dma[np.newaxis, ...], dmb[np.newaxis, ...], True, dms
        if dma.ndim == 3 and dmb.ndim == 3:
            return dma, dmb, False, dms
    dma, dmb = numint._format_uks_dm(dms)
    dma = np.asarray(dma)
    dmb = np.asarray(dmb)
    if dma.ndim == 2:
        return dma[np.newaxis, ...], dmb[np.newaxis, ...], True, dms
    return dma, dmb, False, (dma, dmb)


class IFStreamingNumInt:
    def __init__(self, ni, mol, grids, spin: int, *, max_memory=2000, workspace=None,
                 response_cache=None):
        if spin not in (0, 1):
            raise ValueError(f"Unsupported spin {spin}")
        self.ni = ni
        self.mol = mol
        self.grids = grids
        self.spin = int(spin)
        self.max_memory = max_memory
        self.response_cache = response_cache
        if response_cache is not None:
            self.max_memory = max(1., max_memory - response_cache.reserved_bytes / 1e6)
        self.nao = mol.nao_nr()
        self.ao_loc = mol.ao_loc_nr()
        self.workspace = workspace

    def _first_derivatives_batch(self, offset, rho, weights, coefficients, out=None):
        if self.response_cache is not None:
            cached = self.response_cache.first_derivatives(offset, rho, coefficients)
            if cached is not None:
                return cached
        if len(coefficients) == 1:
            return self.ni.ifxc.eval_weighted_first_derivatives(
                rho, weights, coefficients[0], spin=self.spin,
                out=None if out is None else out[0])[None]
        return self.ni.ifxc.eval_weighted_first_derivatives_batch(
            rho, weights, coefficients, spin=self.spin, out=out)

    def _response_batch(self, offset, rho, trials, weights, coefficients,
                        out_kernel=None, out_dfeatures=None):
        if self.response_cache is not None:
            return self.response_cache.apply(offset, rho, trials, weights)
        return self.ni.ifxc.eval_response_batch(
            rho, trials, weights, coefficients, spin=self.spin,
            out_kernel=out_kernel, out_dfeatures=out_dfeatures)

    def _blocks(self):
        if self.workspace is not None:
            return self.workspace.blocks()
        return self.ni.block_loop(self.mol, self.grids, self.nao, 1,
                                  max_memory=self.max_memory)

    def _makers(self, dms, hermi=1):
        if self.workspace is not None:
            return self.workspace.makers
        return [self.ni._gen_rho_evaluator(self.mol, dm, hermi, False, self.grids)[0]
                for dm in dms]

    def _rho(self, makers, ao, mask, xctype="MGGA"):
        if self.workspace is not None:
            return self.workspace.rho(ao, mask)
        return [make(0, ao, mask, xctype) for make in makers]

    def _call(self, name, function, *args, points=0, **kwargs):
        if self.workspace is None:
            return function(*args, **kwargs)
        return self.workspace.call(name, function, *args, points=points, **kwargs)

    def _contraction_time(self, start):
        if self.workspace is not None:
            self.workspace.add("ao_contraction_seconds", perf_counter() - start)

    def _sparse_contract_setup(self):
        cutoff = self.grids.cutoff * 1e2
        nbins = numint.NBINS * 2 - int(numint.NBINS * np.log(cutoff) / np.log(self.grids.cutoff))
        pair_mask = self.mol.get_overlap_cond() < -np.log(self.ni.cutoff)
        return nbins, pair_mask

    def integrate_features(self, dm, *, xctype: str = "MGGA"):
        if self.spin == 0:
            return self._integrate_rks_features(dm, xctype=xctype)
        return self._integrate_uks_features(dm, xctype=xctype)

    def contract_vmat(self, dm, full_coefficients, *, hermi=1):
        if self.spin == 0:
            return self._contract_rks_vmat(dm, full_coefficients, hermi=hermi)
        return self._contract_uks_vmat(dm, full_coefficients, hermi=hermi)

    def contract_vmat_batch(self, dm, full_coefficients, *, hermi=1):
        if self.spin == 0:
            return self._contract_rks_vmat_batch(dm, full_coefficients, hermi=hermi)
        return self._contract_uks_vmat_batch(dm, full_coefficients, hermi=hermi)

    def contract_semilocal_response(self, dm0, dms, full_coefficients, *, hermi=1):
        vmat, _ = self.contract_semilocal_response_and_dfeatures(dm0, dms, full_coefficients, hermi=hermi)
        return vmat

    def contract_semilocal_response_and_dfeatures(self, dm0, dms, full_coefficients, *, hermi=1):
        if self.spin == 0:
            return self._contract_rks_semilocal_response_and_dfeatures(
                dm0, dms, full_coefficients, hermi=hermi
            )
        return self._contract_uks_semilocal_response_and_dfeatures(dm0, dms, full_coefficients, hermi=hermi)

    def _trial_chunk_size(self, npoints: int, components_per_trial: int, ntrial: int) -> int:
        try:
            max_memory = float(self.max_memory)
        except (TypeError, ValueError):
            max_memory = 2000.0
        budget = max(max_memory, 1.0) * 1e6 * 0.25
        bytes_per_trial = max(1, int(components_per_trial) * int(npoints) * 8)
        return max(1, min(int(ntrial), int(budget // bytes_per_trial)))

    def _integrate_rks_features(self, dm, *, xctype: str):
        makers = self._makers((dm,))
        feat_e = np.zeros(self.ni.ifxc.nfeatures, dtype=np.float64)
        feature_tmp = np.empty(self.ni.ifxc.nfeatures, dtype=np.float64)
        nelec = 0.0
        for ao, mask, weight, _ in self._blocks():
            rho = self._rho(makers, ao, mask, xctype)[0]
            nelec += np.dot(weight, rho[0])
            feat_e += self._call("feature_values", self.ni.ifxc.eval_integral_features,
                                rho, weight, spin=0, out=feature_tmp, points=len(weight))
        return float(nelec), feat_e

    def _integrate_uks_features(self, dms, *, xctype: str):
        dma, dmb = numint._format_uks_dm(dms)
        makers = self._makers((dma, dmb))
        feat_e = np.zeros(self.ni.ifxc.nfeatures, dtype=np.float64)
        feature_tmp = np.empty(self.ni.ifxc.nfeatures, dtype=np.float64)
        nelec = np.zeros(2, dtype=np.float64)
        for ao, mask, weight, _ in self._blocks():
            rho_a, rho_b = self._rho(makers, ao, mask, xctype)
            nelec[0] += np.dot(weight, rho_a[0])
            nelec[1] += np.dot(weight, rho_b[0])
            feat_e += self._call("feature_values", self.ni.ifxc.eval_integral_features,
                                (rho_a, rho_b), weight, spin=1, out=feature_tmp, points=len(weight))
        return nelec, feat_e

    def _contract_rks_vmat(self, dm, full_coefficients, *, hermi=1):
        nbins, pair_mask = self._sparse_contract_setup()
        makers = self._makers((dm,), hermi)
        vmat = np.zeros((self.nao, self.nao))
        v1 = np.zeros_like(vmat)
        aow = None
        wv = None
        for ao, mask, weight, _ in self._blocks():
            rho = self._rho(makers, ao, mask)[0]
            out = wv if wv is not None and wv.shape == (5, rho.shape[1]) else None
            wv = self._call("feature_derivatives", self.ni.ifxc.eval_weighted_first_derivatives,
                rho, weight, full_coefficients, spin=0, out=out, points=len(weight)
            )
            start = perf_counter()
            wv[0] *= 0.5
            wv[4] *= 0.5
            aow = numint._scale_ao_sparse(ao[:4], wv[:4], mask, self.ao_loc, out=aow)
            _dot_ao_ao_sparse(ao[0], aow, None, nbins, mask, pair_mask, self.ao_loc, hermi=0, out=vmat)
            _tau_dot_sparse(ao, ao, wv[4], nbins, mask, pair_mask, self.ao_loc, out=v1)
            self._contraction_time(start)
        return lib.hermi_sum(vmat) + v1

    def _contract_uks_vmat(self, dms, full_coefficients, *, hermi=1):
        dma, dmb = numint._format_uks_dm(dms)
        nbins, pair_mask = self._sparse_contract_setup()
        makers = self._makers((dma, dmb), hermi)
        vmat = np.zeros((2, self.nao, self.nao))
        v1 = np.zeros_like(vmat)
        aow = None
        wv = None
        for ao, mask, weight, _ in self._blocks():
            rho_a, rho_b = self._rho(makers, ao, mask)
            out = wv if wv is not None and wv.shape == (2, 5, rho_a.shape[1]) else None
            wv = self._call("feature_derivatives", self.ni.ifxc.eval_weighted_first_derivatives,
                (rho_a, rho_b), weight, full_coefficients, spin=1, out=out, points=len(weight)
            )
            start = perf_counter()
            wv[:, 0] *= 0.5
            wv[:, 4] *= 0.5
            wva, wvb = wv
            aow = numint._scale_ao_sparse(ao[:4], wva[:4], mask, self.ao_loc, out=aow)
            _dot_ao_ao_sparse(ao[0], aow, None, nbins, mask, pair_mask, self.ao_loc, hermi=0, out=vmat[0])
            _tau_dot_sparse(ao, ao, wva[4], nbins, mask, pair_mask, self.ao_loc, out=v1[0])
            aow = numint._scale_ao_sparse(ao[:4], wvb[:4], mask, self.ao_loc, out=aow)
            _dot_ao_ao_sparse(ao[0], aow, None, nbins, mask, pair_mask, self.ao_loc, hermi=0, out=vmat[1])
            _tau_dot_sparse(ao, ao, wvb[4], nbins, mask, pair_mask, self.ao_loc, out=v1[1])
            self._contraction_time(start)
        vmat = lib.hermi_sum(vmat.reshape(-1, self.nao, self.nao), axes=(0, 2, 1)).reshape(2, self.nao, self.nao)
        vmat += v1
        return vmat

    def _contract_rks_vmat_batch(self, dm, full_coefficients, *, hermi=1):
        coeffs = np.asarray(full_coefficients, dtype=np.float64)
        single = coeffs.ndim == 1
        if single:
            coeffs = coeffs.reshape(1, -1)
        if coeffs.ndim != 2 or coeffs.shape[1] != self.ni.ifxc.nfeatures:
            raise ValueError(
                f"Expected coefficient batch with trailing size {self.ni.ifxc.nfeatures}, got {coeffs.shape}"
            )
        ncoeff = coeffs.shape[0]
        nbins, pair_mask = self._sparse_contract_setup()
        make_rho, _, _ = self.ni._gen_rho_evaluator(self.mol, dm, hermi, False, self.grids)
        vmat = np.zeros((ncoeff, self.nao, self.nao))
        v1 = np.zeros_like(vmat)
        aow = None
        wv_batch = None
        offset = 0
        for ao, mask, weight, _ in self._blocks():
            rho = make_rho(0, ao, mask, "MGGA")
            npoints = rho.shape[1]
            chunk_size = self._trial_chunk_size(npoints, 5, ncoeff)
            for start in range(0, ncoeff, chunk_size):
                stop = min(start + chunk_size, ncoeff)
                chunk = coeffs[start:stop]
                out_shape = (stop - start, 5, npoints)
                out = wv_batch if wv_batch is not None and wv_batch.shape == out_shape else None
                wv_batch = self._first_derivatives_batch(offset, rho, weight, chunk, out)
                for local_idx, idx in enumerate(range(start, stop)):
                    wv = wv_batch[local_idx]
                    wv[0] *= 0.5
                    wv[4] *= 0.5
                    aow = numint._scale_ao_sparse(ao[:4], wv[:4], mask, self.ao_loc, out=aow)
                    _dot_ao_ao_sparse(
                        ao[0], aow, None, nbins, mask, pair_mask, self.ao_loc, hermi=0, out=vmat[idx]
                    )
                    _tau_dot_sparse(ao, ao, wv[4], nbins, mask, pair_mask, self.ao_loc, out=v1[idx])
            offset += len(weight)
        vmat = lib.hermi_sum(vmat, axes=(0, 2, 1)) + v1
        return vmat[0] if single else vmat

    def _contract_uks_vmat_batch(self, dms, full_coefficients, *, hermi=1):
        coeffs = np.asarray(full_coefficients, dtype=np.float64)
        single = coeffs.ndim == 1
        if single:
            coeffs = coeffs.reshape(1, -1)
        if coeffs.ndim != 2 or coeffs.shape[1] != self.ni.ifxc.nfeatures:
            raise ValueError(
                f"Expected coefficient batch with trailing size {self.ni.ifxc.nfeatures}, got {coeffs.shape}"
            )
        ncoeff = coeffs.shape[0]
        dma, dmb = numint._format_uks_dm(dms)
        nbins, pair_mask = self._sparse_contract_setup()
        make_rhoa = self.ni._gen_rho_evaluator(self.mol, dma, hermi, False, self.grids)[0]
        make_rhob = self.ni._gen_rho_evaluator(self.mol, dmb, hermi, False, self.grids)[0]
        vmat = np.zeros((2, ncoeff, self.nao, self.nao))
        v1 = np.zeros_like(vmat)
        aow = None
        wv_batch = None
        offset = 0
        for ao, mask, weight, _ in self._blocks():
            rho_a = make_rhoa(0, ao, mask, "MGGA")
            rho_b = make_rhob(0, ao, mask, "MGGA")
            npoints = rho_a.shape[1]
            chunk_size = self._trial_chunk_size(npoints, 10, ncoeff)
            for start in range(0, ncoeff, chunk_size):
                stop = min(start + chunk_size, ncoeff)
                chunk = coeffs[start:stop]
                out_shape = (stop - start, 2, 5, npoints)
                out = wv_batch if wv_batch is not None and wv_batch.shape == out_shape else None
                wv_batch = self._first_derivatives_batch(offset, (rho_a, rho_b), weight, chunk, out)
                for local_idx, idx in enumerate(range(start, stop)):
                    wv = wv_batch[local_idx]
                    wv[:, 0] *= 0.5
                    wv[:, 4] *= 0.5
                    for spin_idx, weighted in enumerate(wv):
                        aow = numint._scale_ao_sparse(ao[:4], weighted[:4], mask, self.ao_loc, out=aow)
                        _dot_ao_ao_sparse(
                            ao[0],
                            aow,
                            None,
                            nbins,
                            mask,
                            pair_mask,
                            self.ao_loc,
                            hermi=0,
                            out=vmat[spin_idx, idx],
                        )
                        _tau_dot_sparse(
                            ao, ao, weighted[4], nbins, mask, pair_mask, self.ao_loc, out=v1[spin_idx, idx]
                        )
            offset += len(weight)
        vmat = lib.hermi_sum(vmat.reshape(-1, self.nao, self.nao), axes=(0, 2, 1)).reshape(
            2, ncoeff, self.nao, self.nao
        )
        vmat += v1
        return vmat[:, 0] if single else vmat

    def _contract_rks_semilocal_response_and_dfeatures(self, dm0, dms, full_coefficients, *, hermi=1):
        trial_dms, single, _ = _as_rks_trial_batch(dms)
        nbins, pair_mask = self._sparse_contract_setup()
        make_rho0 = self.ni._gen_rho_evaluator(self.mol, dm0, hermi, False, self.grids)[0]
        make_rho1, nset, _ = self.ni._gen_rho_evaluator(self.mol, trial_dms, hermi, False, self.grids)
        vmat = np.zeros((nset, self.nao, self.nao))
        v1 = np.zeros_like(vmat)
        dfeatures = np.zeros((nset, self.ni.ifxc.nfeatures), dtype=np.float64)
        aow = None
        wv_batch = None
        dfeature_batch = None
        rho1_batch = None
        offset = 0
        for ao, mask, weight, _ in self._blocks():
            rho0 = make_rho0(0, ao, mask, "MGGA")
            npoints = rho0.shape[1]
            ncomp = rho0.shape[0]
            chunk_size = self._trial_chunk_size(npoints, ncomp + 5, nset)
            for start in range(0, nset, chunk_size):
                stop = min(start + chunk_size, nset)
                batch_shape = (stop - start, ncomp, npoints)
                if rho1_batch is None or rho1_batch.shape != batch_shape:
                    rho1_batch = np.empty(batch_shape, dtype=np.float64)
                for local_idx, idx in enumerate(range(start, stop)):
                    rho1_batch[local_idx] = make_rho1(idx, ao, mask, "MGGA")
                kernel_shape = (stop - start, 5, npoints)
                dfeature_shape = (stop - start, self.ni.ifxc.nfeatures)
                out_kernel = wv_batch if wv_batch is not None and wv_batch.shape == kernel_shape else None
                out_dfeatures = (
                    dfeature_batch
                    if dfeature_batch is not None and dfeature_batch.shape == dfeature_shape
                    else None
                )
                wv_batch, dfeature_batch = self._response_batch(
                    offset,
                    rho0,
                    rho1_batch,
                    weight,
                    full_coefficients,
                    out_kernel=out_kernel,
                    out_dfeatures=out_dfeatures,
                )
                dfeatures[start:stop] += dfeature_batch
                for local_idx, idx in enumerate(range(start, stop)):
                    wv = wv_batch[local_idx]
                    wv[0] *= 0.5
                    wv[4] *= 0.5
                    aow = numint._scale_ao_sparse(ao[:4], wv[:4], mask, self.ao_loc, out=aow)
                    _dot_ao_ao_sparse(
                        ao[0], aow, None, nbins, mask, pair_mask, self.ao_loc, hermi=0, out=vmat[idx]
                    )
                    _tau_dot_sparse(ao, ao, wv[4], nbins, mask, pair_mask, self.ao_loc, out=v1[idx])
            offset += len(weight)
        vmat = lib.hermi_sum(vmat, axes=(0, 2, 1)) + v1
        if single:
            return vmat[0], dfeatures[0]
        return vmat, dfeatures

    def _contract_uks_semilocal_response_and_dfeatures(self, dm0, dms, full_coefficients, *, hermi=1):
        dma0, dmb0 = numint._format_uks_dm(dm0)
        dma, dmb, single, _ = _as_uks_trial_batch(dms)
        nbins, pair_mask = self._sparse_contract_setup()
        make_rhoa0 = self.ni._gen_rho_evaluator(self.mol, dma0, hermi, False, self.grids)[0]
        make_rhob0 = self.ni._gen_rho_evaluator(self.mol, dmb0, hermi, False, self.grids)[0]
        make_rhoa1, nset = self.ni._gen_rho_evaluator(self.mol, dma, hermi, False, self.grids)[:2]
        make_rhob1 = self.ni._gen_rho_evaluator(self.mol, dmb, hermi, False, self.grids)[0]
        vmat = np.zeros((2, nset, self.nao, self.nao))
        v1 = np.zeros_like(vmat)
        dfeatures = np.zeros((nset, self.ni.ifxc.nfeatures), dtype=np.float64)
        aow = None
        wv_batch = None
        dfeature_batch = None
        rho_a1_batch = None
        rho_b1_batch = None
        offset = 0
        for ao, mask, weight, _ in self._blocks():
            rho_a0 = make_rhoa0(0, ao, mask, "MGGA")
            rho_b0 = make_rhob0(0, ao, mask, "MGGA")
            npoints = rho_a0.shape[1]
            ncomp = rho_a0.shape[0]
            chunk_size = self._trial_chunk_size(npoints, 2 * ncomp + 10, nset)
            for start in range(0, nset, chunk_size):
                stop = min(start + chunk_size, nset)
                batch_shape = (stop - start, ncomp, npoints)
                if rho_a1_batch is None or rho_a1_batch.shape != batch_shape:
                    rho_a1_batch = np.empty(batch_shape, dtype=np.float64)
                    rho_b1_batch = np.empty(batch_shape, dtype=np.float64)
                for local_idx, idx in enumerate(range(start, stop)):
                    rho_a1_batch[local_idx] = make_rhoa1(idx, ao, mask, "MGGA")
                    rho_b1_batch[local_idx] = make_rhob1(idx, ao, mask, "MGGA")
                kernel_shape = (stop - start, 2, 5, npoints)
                dfeature_shape = (stop - start, self.ni.ifxc.nfeatures)
                out_kernel = wv_batch if wv_batch is not None and wv_batch.shape == kernel_shape else None
                out_dfeatures = (
                    dfeature_batch
                    if dfeature_batch is not None and dfeature_batch.shape == dfeature_shape
                    else None
                )
                wv_batch, dfeature_batch = self._response_batch(
                    offset,
                    (rho_a0, rho_b0),
                    (rho_a1_batch, rho_b1_batch),
                    weight,
                    full_coefficients,
                    out_kernel=out_kernel,
                    out_dfeatures=out_dfeatures,
                )
                dfeatures[start:stop] += dfeature_batch
                for local_idx, idx in enumerate(range(start, stop)):
                    wv = wv_batch[local_idx]
                    wv[:, 0] *= 0.5
                    wv[:, 4] *= 0.5
                    for spin_idx, weighted in enumerate(wv):
                        aow = numint._scale_ao_sparse(ao[:4], weighted[:4], mask, self.ao_loc, out=aow)
                        _dot_ao_ao_sparse(
                            ao[0],
                            aow,
                            None,
                            nbins,
                            mask,
                            pair_mask,
                            self.ao_loc,
                            hermi=0,
                            out=vmat[spin_idx, idx],
                        )
                        _tau_dot_sparse(
                            ao, ao, weighted[4], nbins, mask, pair_mask, self.ao_loc, out=v1[spin_idx, idx]
                        )
            offset += len(weight)
        vmat = lib.hermi_sum(vmat.reshape(-1, self.nao, self.nao), axes=(0, 2, 1)).reshape(2, nset, self.nao, self.nao)
        vmat += v1
        if single:
            return vmat[:, 0], dfeatures[0]
        return vmat, dfeatures
