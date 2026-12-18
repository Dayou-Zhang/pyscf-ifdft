"""Generic adapter for models owned by a native feature evaluator."""
from __future__ import annotations

import ctypes as ct
import os
import threading

import numpy as np

from .. import _libifxc as native
from ..backends.libifxc import IFXCFeatureSet
from .base import IFMixerBase, MixerResult


class NativeModel(IFMixerBase):
    def __init__(self, model_id: int, parameter_file=None, *, backend=None):
        self.model_id = int(model_id)
        self.parameter_file = parameter_file
        self.info = native._model_info(self.model_id)
        self._backend = backend if backend is not None else IFXCFeatureSet(self.info['feature_set'])
        self._lock = threading.Lock()
        path = None if parameter_file is None else os.fsencode(parameter_file)
        for spin in (0, 1):
            native._raise_on_status(native._lib.IFDFT_ifxc_model_init(
                self._backend._handle, spin, self.model_id, path))
        coefficient = ct.c_double()
        native._raise_on_status(native._lib.IFDFT_ifxc_model_hf_coeff(
            self._backend._handle, 0, ct.byref(coefficient)))
        self.hf_coeff = coefficient.value

    def _for_evaluator(self, evaluator):
        semilocal = getattr(evaluator, '_semilocal', evaluator)
        return type(self)(self.model_id, self.parameter_file, backend=semilocal._backend)

    @property
    def feature_keys(self):
        return self.info['feature_names']

    @property
    def nfeatures(self):
        return self.info['nfeatures']

    def evaluate(self, features, *, order, need_energy, out=None, context=None):
        if order not in (0, 1, 2) or order > self.info['max_deriv_order']:
            raise ValueError(f'Unsupported derivative order {order}')
        if self._backend._closed:
            raise RuntimeError('Native model evaluator is closed')
        values = np.asarray(features, dtype=np.float64, order='C')
        if values.shape not in ((self.nfeatures,), (1, self.nfeatures)):
            raise ValueError(f'{self.info["name"]} expects one {self.nfeatures}-feature vector, got {values.shape}')
        # Context describes physical inputs only; normalization belongs to libifxc.
        names = self.info['context_names']
        if isinstance(context, (list, tuple, np.ndarray)):
            inputs = np.asarray(context, dtype=np.float64, order='C')
            if inputs.shape != (len(names),):
                raise ValueError(f'Model context must have shape {(len(names),)}')
        else:
            inputs = []
            for name in names:
                if context is None and name == 'nelec':
                    value = 1.0
                else:
                    value = getattr(context, name)
                inputs.append(float(value if np.isscalar(value) else sum(value)))
            inputs = np.asarray(inputs, dtype=np.float64)
        energy = np.empty(1) if need_energy else None
        gradient = np.empty(self.nfeatures) if order >= 1 else None
        hessian = np.empty((self.nfeatures, self.nfeatures)) if order >= 2 else None
        outputs = native._ModelOut(*(native._ptr(a) for a in (energy, gradient, hessian)))
        spin = int(bool(getattr(context, 'spin_polarized', False)))
        with self._lock:
            native._raise_on_status(native._lib.IFDFT_ifxc_model_evaluate(
                self._backend._handle, spin, native._ptr(values), native._ptr(inputs), ct.byref(outputs)))
        result = MixerResult() if out is None else out
        result.energy = float(energy[0]) if need_energy else None
        result.gradient = gradient
        result.hessian = hessian
        return result
