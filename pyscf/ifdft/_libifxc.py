"""ctypes binding to libifxc 3.x and the host-owned OpenMP scheduler.

Values use (point, feature) order; full derivatives use
(component, point, feature) order. Density inputs and contracted derivatives
are contiguous along the grid axis. Contracted derivatives use
(coefficient_batch, component, point) order.
"""
from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path
import sys
from dataclasses import dataclass, fields as dataclass_fields
from functools import lru_cache
import numpy as np
from pyscf import lib
from .exceptions import IFDFTError


class IFDFTBackendError(IFDFTError):
    pass


D = ct.POINTER(ct.c_double)
_FIELDS = (
    ("zk", 0, 1, 1),
    ("vrho", 1, 1, 2),
    ("vsigma", 1, 1, 3),
    ("vtau", 1, 1, 2),
    ("v2rho2", 2, 1, 3),
    ("v2rhosigma", 2, 1, 6),
    ("v2rhotau", 2, 1, 4),
    ("v2sigma2", 2, 1, 6),
    ("v2sigmatau", 2, 1, 6),
    ("v2tau2", 2, 1, 3),
    ("v3rho3", 3, 1, 4),
    ("v3rho2sigma", 3, 1, 9),
    ("v3rho2tau", 3, 1, 6),
    ("v3rhosigma2", 3, 1, 12),
    ("v3rhosigmatau", 3, 1, 12),
    ("v3rhotau2", 3, 1, 6),
    ("v3sigma3", 3, 1, 10),
    ("v3sigma2tau", 3, 1, 12),
    ("v3sigmatau2", 3, 1, 9),
    ("v3tau3", 3, 1, 4),
)
_OPERATIONS = ("exc", "vxc", "fxc", "kxc", "exc_vxc", "vxc_fxc",
               "exc_vxc_fxc", "vxc_fxc_kxc", "exc_vxc_fxc_kxc",
               "integrate", "vxc_contracted", "vxc_fxc_contracted")


class _Input(ct.Structure):
    _fields_ = [("npoints", ct.c_size_t), ("rho", D), ("sigma", D), ("tau", D),
                ("rho_ld", ct.c_size_t), ("sigma_ld", ct.c_size_t), ("tau_ld", ct.c_size_t)]


_OUTPUTS = tuple(type("_" + name.title(), (ct.Structure,), {
    "_fields_": [("ld", ct.c_size_t)] + [(f, D) for f, level, _, _ in _FIELDS if level == order]
}) for order, name in enumerate(("exc", "vxc", "fxc", "kxc")))


class _SetInfo(ct.Structure):
    _fields_ = [("feature_set", ct.c_int), ("key", ct.c_char_p), ("name", ct.c_char_p),
                ("nfeatures", ct.c_size_t), ("max_deriv_order", ct.c_uint)]


class _FeatureInfo(ct.Structure):
    _fields_ = [("index", ct.c_int), ("paper_id", ct.c_int), ("key", ct.c_char_p),
                ("group", ct.c_char_p), ("kind", ct.c_int)]


@dataclass
class MGGAResult:
    """Feature values and density derivatives returned by libifxc.

    Arrays are owned by the caller. Fields that were not requested are ``None``.
    Values use ``(point, feature)`` order; full derivatives use
    ``(component, point, feature)`` order. Contracted derivatives use
    ``(coefficient_batch, component, point)`` order.
    """
    zk: np.ndarray | None = None
    vrho: np.ndarray | None = None
    vsigma: np.ndarray | None = None
    vtau: np.ndarray | None = None
    v2rho2: np.ndarray | None = None
    v2rhosigma: np.ndarray | None = None
    v2rhotau: np.ndarray | None = None
    v2sigma2: np.ndarray | None = None
    v2sigmatau: np.ndarray | None = None
    v2tau2: np.ndarray | None = None
    v3rho3: np.ndarray | None = None
    v3rho2sigma: np.ndarray | None = None
    v3rho2tau: np.ndarray | None = None
    v3rhosigma2: np.ndarray | None = None
    v3rhosigmatau: np.ndarray | None = None
    v3rhotau2: np.ndarray | None = None
    v3sigma3: np.ndarray | None = None
    v3sigma2tau: np.ndarray | None = None
    v3sigmatau2: np.ndarray | None = None
    v3tau3: np.ndarray | None = None

    def arrays(self):
        return {f.name: getattr(self, f.name) for f in dataclass_fields(self)
                if getattr(self, f.name) is not None}


_lib = lib.load_library("libifdft_ifxc")


def _version():
    return tuple(int(getattr(_lib, "ifxc_version_" + part)()) for part in ("major", "minor", "patch"))


try:
    _lib.IFDFT_ifxc_api_version.restype = ct.c_int
    if _lib.IFDFT_ifxc_api_version() != 7:
        raise ImportError("pyscf.ifdft requires libifxc 3.x, API version 7; rebuild the extension")
    if not (3, 0, 0) <= _version() < (4, 0, 0):
        raise ImportError(
            "pyscf.ifdft requires libifxc >=3.0.0, <4.0 with API version 7; "
            "update libifxc and rebuild the extension"
        )
except AttributeError as error:
    raise ImportError("The installed bridge predates libifxc 3.x; rebuild pyscf.ifdft") from error

if sys.platform.startswith("linux"):
    build_info = Path(_lib._name).with_name("ifdft-build.json")
    if build_info.is_file() and json.loads(build_info.read_text())["model_blas"] == "MKL":
        # MKL loads its CPU-specific kernels on first use. They resolve symbols
        # from the already linked sequential runtime in the global namespace.
        _mkl_global_handle = ct.CDLL(_lib._name, mode=ct.RTLD_GLOBAL)


_lib.ifxc_strerror.argtypes = [ct.c_int]
_lib.ifxc_strerror.restype = ct.c_char_p
_lib.ifxc_feature_set_info.argtypes = [ct.c_int, ct.POINTER(ct.POINTER(_SetInfo))]
_lib.ifxc_feature_info.argtypes = [ct.c_int, ct.c_size_t, ct.POINTER(ct.POINTER(_FeatureInfo))]
_lib.IFDFT_ifxc_evaluator_create.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
_lib.IFDFT_ifxc_evaluator_destroy.argtypes = [ct.c_void_p]
_lib.IFDFT_ifxc_evaluator_destroy.restype = None
_lib.IFDFT_ifxc_evaluator_set_num_threads.argtypes = [ct.c_void_p, ct.c_int]
_lib.IFDFT_ifxc_mgga.argtypes = [
    ct.c_void_p, ct.c_int, ct.c_int, ct.POINTER(_Input),
    *(ct.POINTER(t) for t in _OUTPUTS), D, D, ct.c_size_t, D, ct.POINTER(_OUTPUTS[1])]
_lib.IFDFT_ifxc_mgga.restype = ct.c_int


def _raise_on_status(status):
    if status == 2:
        raise MemoryError("libifxc allocation failure")
    if status:
        raise IFDFTBackendError(_lib.ifxc_strerror(status).decode())


def _feature_set_keys():
    return ("ml25", "ml26")


def _set_id(key):
    try:
        return {"ml25": 1, "ml26": 2}[key]
    except KeyError:
        raise IFDFTBackendError(f"unknown feature set: {key}") from None


def _set_info(key):
    p = ct.POINTER(_SetInfo)()
    _raise_on_status(_lib.ifxc_feature_set_info(_set_id(key), ct.byref(p)))
    return p.contents


def _feature_count(key):
    return int(_set_info(key).nfeatures)


def _feature_set_max_deriv_order(key):
    return int(_set_info(key).max_deriv_order)


def _feature_set_xctype(key):
    _set_id(key)
    return "MGGA"


def _feature_keys(key):
    result = []
    for i in range(_feature_count(key)):
        p = ct.POINTER(_FeatureInfo)()
        _raise_on_status(_lib.ifxc_feature_info(_set_id(key), i, ct.byref(p)))
        result.append(p.contents.key.decode())
    return tuple(result)


def _create_evaluator(key):
    p = ct.c_void_p()
    _raise_on_status(_lib.IFDFT_ifxc_evaluator_create(_set_id(key), ct.byref(p)))
    return p


def _destroy_evaluator(handle):
    if handle:
        _lib.IFDFT_ifxc_evaluator_destroy(handle)


def _ptr(array):
    return None if array is None else array.ctypes.data_as(D)


def _as_output(out, shape, name):
    if out is None:
        return np.empty(shape, dtype=np.float64)
    if not isinstance(out, np.ndarray) or out.dtype != np.float64 or out.shape != shape:
        raise ValueError(f"{name} must be a float64 ndarray of shape {shape}")
    if not out.flags.writeable or not out.flags.c_contiguous:
        raise ValueError(f"{name} must be writable and C-contiguous")
    return out


def _grid_array(values, shape, name, *, output=False):
    array = values if output else np.asarray(values, dtype=np.float64)
    if not isinstance(array, np.ndarray) or array.dtype != np.float64 or array.shape != shape:
        raise ValueError(f"{name} must be a float64 array of shape {shape}")
    if output and not array.flags.writeable:
        raise ValueError(f"{name} must be writable")
    n = shape[-1]
    if not n:
        return array, 0
    # Permit grid subintervals, but never silently copy an output.
    ld = array.strides[-2] // 8
    valid = array.strides[-1] == 8 and ld >= n and array.strides[-2] % 8 == 0
    expected = ld * 8
    for axis in range(array.ndim - 2, -1, -1):
        if array.strides[axis] != expected and shape[axis] != 1:
            valid = False
        expected *= shape[axis]
    if not valid:
        if output:
            raise ValueError(f"{name} must have contiguous grid rows and regular positive row strides")
        array = np.ascontiguousarray(array)
        ld = n
    return array, ld


def _feature_array(array, shape, name, *, output=True):
    if not isinstance(array, np.ndarray) or array.dtype != np.float64 or array.shape != shape:
        raise ValueError(f"{name} must be a float64 array of shape {shape}")
    if not array.flags.writeable:
        raise ValueError(f"{name} must be writable")
    if not array.flags.aligned:
        raise ValueError(f"{name} must be aligned for float64")
    n, nf = shape[-2:]
    if not n:
        return array, 0
    if array.strides[-1] != 8 or array.strides[-2] != nf*8:
        raise ValueError(f"{name} must have contiguous feature rows")
    ld = n if array.ndim == 2 else array.strides[-3]//(nf*8)
    if ld < n or (array.ndim == 3 and array.strides[0] != ld*nf*8):
        raise ValueError(f"{name} must have regular positive component strides")
    return array, ld


def _evaluate(handle, nfeatures, operation, rho, sigma, tau, *, spin,
              weights=None, coefficients=None, out=None, jacobian=None):
    if spin not in (0, 1):
        raise ValueError(f"Unsupported spin {spin}")
    rho = np.asarray(rho, dtype=np.float64)
    if rho.ndim != 2 or rho.shape[0] != spin + 1:
        raise ValueError(f"rho must have shape ({spin+1}, npoints)")
    n = rho.shape[-1]
    inputs = [_grid_array(a, (d, n), name) for a, d, name in
              ((rho, spin+1, "rho"), (sigma, 3 if spin else 1, "sigma"), (tau, spin+1, "tau"))]
    native_input = _Input(n, *(_ptr(a) for a, _ in inputs), *(ld for _, ld in inputs))
    coeff = None
    nc = 0
    contracted = operation.endswith("contracted")
    if contracted:
        coeff = np.asarray(coefficients, dtype=np.float64, order="C")
        if coeff.ndim == 1:
            coeff = coeff.reshape(1, -1)
        if coeff.ndim != 2 or coeff.shape[1] != nfeatures or not len(coeff):
            raise ValueError(f"coefficients must have shape (ncoeff, {nfeatures})")
        nc = len(coeff)
    weight = None
    features = None
    result = MGGAResult() if out is None or operation == "integrate" else out
    if operation == "integrate":
        weight = np.asarray(weights, dtype=np.float64, order="C")
        if weight.shape != (n,):
            raise ValueError(f"weights must have shape ({n},)")
        features = _as_output(out, (nfeatures,), "out")
    elif not isinstance(result, MGGAResult):
        raise TypeError("out must be an MGGAResult containing named output arrays")

    def bind(result, orders, is_contracted=False):
        native = [None] * 4
        for order in orders:
            pointers, leading = [], None
            for name, level, u, p in _FIELDS:
                if level != order:
                    continue
                components = p if spin else u
                shape = ((nc, components, n) if is_contracted else
                         ((n, nfeatures) if order == 0 else (components, n, nfeatures)))
                array = getattr(result, name)
                if array is None:
                    array = np.empty(shape)
                array, ld = (_grid_array if is_contracted else _feature_array)(array, shape, name, output=True)
                if leading is not None and ld != leading:
                    raise ValueError("Output fields of the same order must share their leading dimension")
                leading = ld
                setattr(result, name, array)
                pointers.append(_ptr(array))
            native[order] = _OUTPUTS[order](leading or 0, *pointers)
        return native

    orders = [i for i, word in enumerate(("exc", "vxc", "fxc", "kxc")) if word in operation.split("_")]
    native = bind(result, orders, contracted)
    native_jac = None
    if jacobian is not None:
        if operation != "vxc_fxc_contracted" or not isinstance(jacobian, MGGAResult):
            raise ValueError("jacobian is only supported by vxc_fxc_contracted")
        native_jac = bind(jacobian, [1])[1]
    arrays = [a for a, _ in inputs] + [a for a in (weight, coeff) if a is not None]
    outputs = ([features] if features is not None else
               [getattr(result, name) for name, level, _, _ in _FIELDS if level in orders])
    if jacobian is not None:
        outputs += [jacobian.vrho, jacobian.vsigma, jacobian.vtau]
    for i, array in enumerate(outputs):
        if any(np.shares_memory(array, other) for other in arrays + outputs[:i]):
            raise ValueError("Input and output buffers must not overlap")
    _raise_on_status(_lib.IFDFT_ifxc_evaluator_set_num_threads(handle, lib.num_threads()))
    _raise_on_status(_lib.IFDFT_ifxc_mgga(
        handle, spin, _OPERATIONS.index(operation), ct.byref(native_input),
        *(ct.byref(x) if x is not None else None for x in native),
        _ptr(weight), _ptr(features), nc, _ptr(coeff),
        ct.byref(native_jac) if native_jac is not None else None))
    return features if operation == "integrate" else result


class _ModelInfo(ct.Structure):
    _fields_ = [("number", ct.c_int), ("name", ct.c_char_p),
                ("nfeatures", ct.c_size_t), ("feature_names", ct.POINTER(ct.c_char_p)),
                ("feature_version", ct.c_char_p), ("max_deriv_order", ct.c_uint),
                ("ncontext", ct.c_size_t), ("context_names", ct.POINTER(ct.c_char_p)),
                ("feature_set", ct.POINTER(_SetInfo)),
                ("local_to_model", ct.POINTER(ct.c_size_t)),
                ("init", ct.c_void_p), ("evaluate", ct.c_void_p), ("end", ct.c_void_p)]


class _ModelOut(ct.Structure):
    _fields_ = [("energy", D), ("gradient", D), ("hessian", D)]


_lib.ifxc_model_info.argtypes = [ct.c_int, ct.POINTER(ct.POINTER(_ModelInfo))]
_lib.IFDFT_ifxc_model_init.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_char_p]
_lib.IFDFT_ifxc_model_evaluate.argtypes = [ct.c_void_p, ct.c_int, D, D, ct.POINTER(_ModelOut)]
_lib.IFDFT_ifxc_model_hf_coeff.argtypes = [ct.c_void_p, ct.c_int, D]


@lru_cache(maxsize=8)
def _model_info(number):
    # Native model descriptors are static; decoding their labels for every
    # mean-field instance adds avoidable constructor work.
    pointer = ct.POINTER(_ModelInfo)()
    _raise_on_status(_lib.ifxc_model_info(number, ct.byref(pointer)))
    info = pointer.contents
    feature_version = info.feature_version.decode() if info.feature_version else None
    if feature_version == "ml26-r35-v2":
        feature_version = "ml26-r35"
    local_to_model = np.array([info.local_to_model[i]
        for i in range(info.feature_set.contents.nfeatures)], dtype=np.intp)
    local_to_model.flags.writeable = False
    return dict(number=info.number, name=info.name.decode(), nfeatures=info.nfeatures,
                feature_names=tuple(info.feature_names[i].decode() for i in range(info.nfeatures)),
                feature_version=feature_version,
                max_deriv_order=info.max_deriv_order,
                context_names=tuple(info.context_names[i].decode() for i in range(info.ncontext)),
                feature_set=info.feature_set.contents.key.decode(),
                local_to_model=local_to_model)
