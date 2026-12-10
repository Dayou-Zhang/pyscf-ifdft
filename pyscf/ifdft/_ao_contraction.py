"""Private AO contractions using the extension's selected BLAS provider.

Keep PySCF's screening and use its parallel ddot for large dense
contractions when the extension links sequential OpenBLAS.
"""
import ctypes

import numpy as np
from pyscf import lib
from pyscf.dft import numint

from ._libifxc import _lib


_AO_BLOCK_SIZE = 32
_contract = getattr(_lib, 'IFDFT_try_ao_contract', None)
if _contract is not None:
    _lib.IFDFT_has_blas.restype = ctypes.c_int
    if _lib.IFDFT_has_blas():
        _contract.argtypes = [ctypes.c_int, ctypes.c_int,
                             *([ctypes.c_void_p] * 3), ctypes.c_int]
        _contract.restype = ctypes.c_int
    else:
        _contract = None


def _dot_ao_ao_sparse(ao1, ao2, wv, nbins, screen_index, pair_mask, ao_loc,
                      hermi=0, out=None):
    points, nao = ao1.shape
    dense = (screen_index is None or pair_mask is None
             or points % numint.ALIGNMENT_UNIT != 0)
    if (not dense or _contract is None
            or ao1.dtype != np.float64 or ao2.dtype != np.float64
            or not ao1.flags.f_contiguous or not ao2.flags.f_contiguous
            or ao2.shape != ao1.shape or max(points, nao) > np.iinfo(np.int32).max):
        return numint._dot_ao_ao_sparse(
            ao1, ao2, wv, nbins, screen_index, pair_mask, ao_loc, hermi, out)
    if out is None:
        out = np.zeros((nao, nao))
    if (out.shape != (nao, nao) or out.dtype != np.float64
            or not out.flags.c_contiguous or not out.flags.writeable
            or np.may_share_memory(out, ao1) or np.may_share_memory(out, ao2)):
        raise ValueError('AO contraction output must be a separate writable C-order float64 matrix')
    symmetric = hermi == 1 and ao1.ctypes.data == ao2.ctypes.data
    if wv is not None:
        ao1 = numint._scale_ao(ao1, wv.ravel())
    if _contract(nao, points, ao1.ctypes.data, ao2.ctypes.data,
                 out.ctypes.data, lib.num_threads()):
        return out
    if symmetric and nao > _AO_BLOCK_SIZE:
        # A.T @ diag(w) @ A is symmetric even for signed weights. Form
        # one block triangle and add both halves to the existing output.
        for start, stop in lib.prange(0, nao, _AO_BLOCK_SIZE):
            block = lib.ddot(ao1[:, start:stop].T, ao2[:, :stop])
            out[start:stop, :stop] += block
            out[:start, start:stop] += block[:, :start].T
    else:
        lib.ddot(ao1.T, ao2, c=out, beta=1)
    return out


def _tau_dot_sparse(bra, ket, wv, nbins, screen_index, pair_mask, ao_loc, out=None):
    if out is None:
        out = np.zeros((bra.shape[-1], bra.shape[-1]), dtype=bra.dtype)
    for component in (1, 2, 3):
        _dot_ao_ao_sparse(bra[component], ket[component], wv, nbins,
                          screen_index, pair_mask, ao_loc, hermi=1, out=out)
    return out
