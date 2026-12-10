from dataclasses import dataclass
from hashlib import blake2b

import numpy as np

from pyscf.dft import numint
from pyscf.gto.mole import PTR_ENV_START

from .features import build_context
from ._quadrature import QuadratureWorkspace
from .grids import IFGridManager
from .response import IFResponseCache, apply_if_response, build_if_response_cache
from .streaming import IFStreamingNumInt


class _IFLibXCShim:
    def __init__(self, if_model, fallback):
        self.if_model = if_model
        self._fallback = getattr(fallback, "_fallback", fallback)
        self.__name__ = getattr(self._fallback, "__name__", "libxc")
        self.__version__ = getattr(self._fallback, "__version__", "unknown")
        self.__reference__ = getattr(self._fallback, "__reference__", "")

    def _is_if_xc(self, xc_code) -> bool:
        return (
            self.if_model is not None
            and str(xc_code).strip().upper() == str(getattr(self.if_model, "name", "")).upper()
        )

    def is_hybrid_xc(self, xc_code):
        if self._is_if_xc(xc_code):
            omega, alpha, beta = _if_rsh_coeff(self.if_model)
            return bool(abs(_if_hf_coeff(self.if_model)) > 0.0 or omega != 0.0 or alpha != 0.0 or beta != 0.0)
        return self._fallback.is_hybrid_xc(xc_code)

    def is_nlc(self, xc_code):
        if self._is_if_xc(xc_code):
            return False
        return self._fallback.is_nlc(xc_code)

    def xc_type(self, xc_code):
        if self._is_if_xc(xc_code):
            return _if_xctype(self.if_model)
        return self._fallback.xc_type(xc_code)

    def hybrid_coeff(self, xc_code, spin=0):
        if self._is_if_xc(xc_code):
            return _if_hf_coeff(self.if_model)
        return self._fallback.hybrid_coeff(xc_code, spin)

    def rsh_coeff(self, xc_code):
        if self._is_if_xc(xc_code):
            return _if_rsh_coeff(self.if_model)
        return self._fallback.rsh_coeff(xc_code)

    def nlc_coeff(self, xc_code):
        if self._is_if_xc(xc_code):
            return ()
        return self._fallback.nlc_coeff(xc_code)

    def test_deriv_order(self, xc_code, deriv, raise_error=False):
        if self._is_if_xc(xc_code):
            return True
        return self._fallback.test_deriv_order(xc_code, deriv, raise_error=raise_error)

    def xc_reference(self, xc_code):
        if self._is_if_xc(xc_code):
            return ()
        return self._fallback.xc_reference(xc_code)

    def __getattr__(self, name):
        return getattr(self._fallback, name)


def _if_hf_coeff(if_model) -> float:
    return float(getattr(if_model, "hf_coeff", 0.0))


def _if_rsh_coeff(if_model) -> tuple[float, float, float]:
    coeff = getattr(if_model, "rsh_coeff", (0.0, 0.0, 0.0))
    if callable(coeff):
        coeff = coeff()
    omega, alpha, beta = coeff
    return float(omega), float(alpha), float(beta)


def _if_xctype(if_model) -> str:
    return str(getattr(if_model, "xctype", "MGGA")).upper()


@dataclass(frozen=True)
class _IFReferenceState:
    dm: np.ndarray
    mol_identity: tuple
    grid_identity: tuple
    model: object
    spin: int
    features: np.ndarray
    mixer_gradient: np.ndarray
    mixer_hessian: np.ndarray | None
    full_mixer_gradient: np.ndarray
    full_mixer_hessian: np.ndarray | None
    nelec: object = None
    evaluator_identity: tuple = ()
    nlc_grid_identity: tuple | None = None


class IntegralFeatureNumInt(numint.NumInt):
    def __init__(self, if_model=None, base_ni=None):
        super().__init__()
        if base_ni is not None:
            self.__dict__.update(base_ni.__dict__)
        self.if_model = if_model
        fallback_libxc = getattr(self, "libxc", numint.libxc)
        self.libxc = _IFLibXCShim(if_model, fallback_libxc) if if_model is not None else fallback_libxc
        self.feature_labels = tuple(getattr(if_model, "feature_labels", ()))
        self.ifxc = self._make_ifxc_evaluator(if_model)
        self.last_feat_e = None
        self.last_feature_derivative = None
        self.last_feature_hessian = None
        self.last_response_features = None
        self.last_response_dfeatures = None
        self.last_feature_labels = None
        self.last_timing = None
        self._if_reference_state = None

    def set_functional(self, if_model):
        self._if_reference_state = None
        self.if_model = if_model
        fallback_libxc = getattr(self.libxc, "_fallback", getattr(self, "libxc", numint.libxc))
        self.libxc = _IFLibXCShim(if_model, fallback_libxc) if if_model is not None else fallback_libxc
        self.feature_labels = tuple(getattr(if_model, "feature_labels", ()))
        self.ifxc = self._make_ifxc_evaluator(if_model)
        return self

    @staticmethod
    def _array_identity(array):
        if array is None:
            return None
        array = np.ascontiguousarray(array)
        return (array.shape, array.dtype.str, blake2b(array.view(np.uint8), digest_size=16).digest())

    @staticmethod
    def _mol_identity(mol):
        return (
            id(mol),
            int(getattr(mol, "charge", 0)),
            int(getattr(mol, "spin", 0)),
            tuple(np.asarray(mol.atom_coords(), dtype=np.float64).reshape(-1)),
            bool(mol.cart),
            IntegralFeatureNumInt._array_identity(mol._atm),
            IntegralFeatureNumInt._array_identity(mol._bas),
            # The prefix is libcint's mutable integral context (origins, etc.),
            # not molecular/basis data. Property drivers legitimately change it.
            IntegralFeatureNumInt._array_identity(mol._env[PTR_ENV_START:]),
        )

    @staticmethod
    def _grid_identity(grids):
        coords = getattr(grids, "coords", None)
        weights = getattr(grids, "weights", None)
        return (
            id(grids),
            id(coords),
            id(weights),
            None if coords is None else tuple(np.asarray(coords).shape),
            None if weights is None else tuple(np.asarray(weights).shape),
            getattr(grids, "level", None),
            getattr(grids, "cutoff", None),
            IntegralFeatureNumInt._array_identity(coords),
            IntegralFeatureNumInt._array_identity(weights),
        )

    def _matching_reference_state(self, mol, grids, dm, *, spin: int, nlcgrids=None):
        state = self._if_reference_state
        if state is None:
            return None
        if (
            state.model is not self.if_model
            or state.spin != spin
            or not np.array_equal(state.dm, np.asarray(dm))
            or state.mol_identity != self._mol_identity(mol)
            or state.grid_identity != self._grid_identity(grids)
            or state.evaluator_identity != self._evaluator_identity()
            or (nlcgrids is not None and state.nlc_grid_identity != self._grid_identity(nlcgrids))
        ):
            return None
        return state

    def _evaluator_identity(self):
        return (id(self.ifxc), self.cutoff, getattr(self, "omega", None),
                id(getattr(self.if_model, "spec", None)),
                id(getattr(self.if_model, "mixer", None)),
                self._array_identity(getattr(self.if_model, "feature_map", None)),
                getattr(self, "_if_method_identity", None))

    def _store_reference_state(
        self,
        mol,
        grids,
        dm,
        *,
        spin: int,
        features,
        mixer_gradient,
        full_mixer_gradient,
        mixer_hessian=None,
        full_mixer_hessian=None,
        nelec=None,
        nlcgrids=None,
    ):
        self._if_reference_state = _IFReferenceState(
            dm=np.array(dm, dtype=np.float64, copy=True),
            mol_identity=self._mol_identity(mol),
            grid_identity=self._grid_identity(grids),
            model=self.if_model,
            spin=int(spin),
            nelec=nelec,
            evaluator_identity=self._evaluator_identity(),
            nlc_grid_identity=None if nlcgrids is None else self._grid_identity(nlcgrids),
            features=np.array(features, dtype=np.float64, copy=True).reshape(-1),
            mixer_gradient=np.array(mixer_gradient, dtype=np.float64, copy=True).reshape(-1),
            mixer_hessian=(
                None if mixer_hessian is None else np.array(mixer_hessian, dtype=np.float64, copy=True)
            ),
            full_mixer_gradient=np.array(full_mixer_gradient, dtype=np.float64, copy=True).reshape(-1),
            full_mixer_hessian=(
                None
                if full_mixer_hessian is None
                else np.array(full_mixer_hessian, dtype=np.float64, copy=True)
            ),
        )
        return self._if_reference_state

    @staticmethod
    def _make_ifxc_evaluator(functional):
        if functional is None:
            return None
        backend = getattr(functional, "backend", None)
        from .mixers.native import NativeModel
        if isinstance(getattr(functional, "mixer", None), NativeModel):
            return backend
        evaluator_factory = getattr(backend, "new_evaluator", None)
        if callable(evaluator_factory):
            return evaluator_factory()
        from .ifxc import IFXCEvaluator

        return IFXCEvaluator(getattr(functional, "feature_set", ""))

    @staticmethod
    def _feature_slice(functional):
        feature_map = getattr(functional, "feature_map", None)
        if feature_map is not None:
            return np.asarray(feature_map, dtype=np.int64)
        return slice(None)

    def _full_feature_coefficients(self, coefficients: np.ndarray) -> np.ndarray:
        if hasattr(self.if_model, "to_backend_gradient"):
            return self.if_model.to_backend_gradient(coefficients)
        coeff = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        if coeff.size != self.ifxc.nfeatures:
            raise ValueError(f"Expected {self.ifxc.nfeatures} feature coefficients, got {coeff.size}")
        return coeff

    def _use_functional(self) -> bool:
        if self.if_model is None:
            return False
        if self.ifxc is None:
            raise NotImplementedError(
                f"Unsupported integral-feature backend {getattr(self.if_model, 'feature_set', None)!r}"
            )
        return True

    def _is_if_xc(self, xc_code) -> bool:
        return (
            self.if_model is not None
            and str(xc_code).strip().upper() == str(getattr(self.if_model, "name", "")).upper()
        )

    def _xc_type(self, xc_code):
        if self._is_if_xc(xc_code):
            return _if_xctype(self.if_model)
        return super()._xc_type(xc_code)

    def hybrid_coeff(self, xc_code, spin=0):
        if self._is_if_xc(xc_code):
            return _if_hf_coeff(self.if_model)
        return super().hybrid_coeff(xc_code, spin)

    def rsh_coeff(self, xc_code):
        if self._is_if_xc(xc_code):
            return _if_rsh_coeff(self.if_model)
        return super().rsh_coeff(xc_code)

    def rsh_and_hybrid_coeff(self, xc_code, spin=0):
        if self._is_if_xc(xc_code):
            omega, alpha, _ = _if_rsh_coeff(self.if_model)
            return omega, alpha, _if_hf_coeff(self.if_model)
        return super().rsh_and_hybrid_coeff(xc_code, spin)

    def nlc_coeff(self, xc_code):
        if self._is_if_xc(xc_code):
            return ()
        return super().nlc_coeff(xc_code)

    @property
    def feature_count(self) -> int:
        if self._use_functional():
            return len(tuple(getattr(self.if_model, "feature_labels", ())))
        return 0

    def integrate_features(
        self,
        mol,
        grids,
        dm,
        *,
        spin: int,
        max_memory=2000,
        method=None,
        nlcgrids=None,
    ):
        if not self._use_functional():
            raise ValueError("No integral-feature functional configured")
        if self.ifxc is None:
            raise NotImplementedError(
                f"Unsupported integral-feature functional {getattr(self.if_model, 'name', None)!r}"
            )
        xctype = _if_xctype(self.if_model)
        grids = IFGridManager(mol, grids).ensure_built(with_non0tab=True)
        integral_evaluator = getattr(self.ifxc, "integrate_features", None)
        if callable(integral_evaluator):
            evaluator_options = {}
            if bool(getattr(self.ifxc, "requires_nlc_grid", False)):
                if nlcgrids is None:
                    nlcgrids = grids
                nlcgrids = IFGridManager(
                    mol, nlcgrids
                ).ensure_built(with_non0tab=True)
                evaluator_options["nlcgrids"] = nlcgrids
            nelec, feat_e = integral_evaluator(
                self,
                mol,
                grids,
                dm,
                spin=spin,
                max_memory=max_memory,
                xctype=xctype,
                method=method,
                **evaluator_options,
            )
        else:
            stream = IFStreamingNumInt(self, mol, grids, spin, max_memory=max_memory)
            nelec, feat_e = stream.integrate_features(dm, xctype=xctype)
        feat_e = np.asarray(self.if_model.select_features(feat_e), dtype=float)
        self.last_feat_e = feat_e.reshape(1, -1)
        self.last_feature_labels = tuple(getattr(self.if_model, "feature_labels", ()))
        return feat_e, nelec

    def nr_composite_scf(
        self,
        mol,
        grids,
        dm,
        *,
        spin: int,
        raw_k,
        nlcgrids=None,
        hermi=1,
        max_memory=2000,
        jk_time=0.0,
    ):
        evaluator = getattr(self.ifxc, "evaluate_scf", None)
        if not callable(evaluator):
            raise NotImplementedError(
                f"{getattr(self.if_model, 'name', 'IF functional')} does not "
                "provide a composite SCF potential"
            )
        grids = IFGridManager(mol, grids).ensure_built(with_non0tab=True)
        evaluator_options = {}
        if bool(getattr(self.ifxc, "requires_nlc_grid", False)):
            if nlcgrids is None:
                nlcgrids = grids
            nlcgrids = IFGridManager(
                mol, nlcgrids
            ).ensure_built(with_non0tab=True)
            evaluator_options["nlcgrids"] = nlcgrids
        context = build_context(
            mol, spin_polarized=bool(spin), grids=grids
        )
        nelec, feat_e, excsum, mix_grad, vmat = evaluator(
            self,
            mol,
            grids,
            dm,
            spin=spin,
            raw_k=raw_k,
            model=self.if_model,
            context=context,
            max_memory=max_memory,
            xctype=_if_xctype(self.if_model),
            hermi=hermi,
            jk_time=jk_time,
            **evaluator_options,
        )
        full_mix_grad = self._full_feature_coefficients(
            np.asarray(mix_grad, dtype=float).reshape(-1)
        )
        self._store_reference_state(
            mol,
            grids,
            dm,
            spin=spin,
            features=feat_e,
            mixer_gradient=mix_grad,
            full_mixer_gradient=full_mix_grad,
            nelec=nelec,
            nlcgrids=nlcgrids,
        )
        self.last_feat_e = np.asarray(feat_e, dtype=float).reshape(1, -1)
        self.last_feature_derivative = np.asarray(
            mix_grad, dtype=float
        ).reshape(1, -1)
        self.last_feature_hessian = None
        self.last_feature_labels = tuple(
            getattr(self.if_model, "feature_labels", ())
        )
        self.last_timing = dict(getattr(self.ifxc, "last_timing", {}) or {})
        return nelec, float(excsum), np.asarray(vmat)

    def _nr_if(self, mol, grids, dm, *, spin, hermi, max_memory):
        from time import perf_counter

        start = perf_counter()
        grids = IFGridManager(mol, grids).ensure_built(with_non0tab=True)
        reference = self._matching_reference_state(mol, grids, dm, spin=spin)
        dms = (dm,) if spin == 0 else numint._format_uks_dm(dm)
        workspace = QuadratureWorkspace(
            self, mol, grids, dms, hermi=hermi, max_memory=max_memory,
            cache=reference is None and getattr(self, "_if_quadrature_cache", "auto") == "auto")
        # Full AO ownership is an explicitly selected benchmark ablation;
        # compact replay has the better measured time/memory tradeoff.
        if getattr(self, "_if_quadrature_level", "derivatives") == "ao":
            workspace.enable_ao()
        stream = IFStreamingNumInt(self, mol, grids, spin, max_memory=workspace.max_memory,
                                   workspace=workspace)
        feature_start = perf_counter()
        if reference is not None:
            features = reference.features
            nelec = reference.nelec
        else:
            nelec, backend_features = stream.integrate_features(dm, xctype=_if_xctype(self.if_model))
            features = self.if_model.select_features(backend_features)
        feature_time = perf_counter() - feature_start
        mixer_start = perf_counter()
        result = self.if_model.evaluate(
            features, order=1, need_energy=True,
            context=build_context(mol, spin_polarized=bool(spin), grids=grids),
        )
        gradient = np.asarray(result.gradient, dtype=float).reshape(-1)
        full_gradient = self._full_feature_coefficients(gradient)
        mixer_time = perf_counter() - mixer_start
        potential_start = perf_counter()
        vmat = stream.contract_vmat(dm, full_gradient, hermi=hermi)
        potential_time = perf_counter() - potential_start
        self._store_reference_state(
            mol, grids, dm, spin=spin, features=features, mixer_gradient=gradient,
            full_mixer_gradient=full_gradient, nelec=nelec,
        )
        self.last_feat_e = np.asarray(features, dtype=float).reshape(1, -1)
        self.last_feature_derivative = gradient.reshape(1, -1)
        self.last_feature_hessian = None
        self.last_feature_labels = self.feature_labels
        self.last_timing = {
            **workspace.stats,
            "grid_passes": 1 if reference is not None else 2,
            "primary_grid_passes": 1 if reference is not None else 2,
            "primary_feature_integration": feature_time,
            "primary_potential_contraction": potential_time,
            "mixer": mixer_time,
            "total": perf_counter() - start,
        }
        return nelec, float(result.energy), vmat

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        if not self._use_functional():
            return super().nr_rks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        if not isinstance(dms, np.ndarray) or dms.ndim != 2:
            raise NotImplementedError("RIF only supports a single density matrix")
        return self._nr_if(mol, grids, dms, spin=0, hermi=hermi, max_memory=max_memory)

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        if not self._use_functional():
            return super().nr_uks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        dma, dmb = numint._format_uks_dm(dms)
        if not isinstance(dma, np.ndarray) or dma.ndim != 2:
            raise NotImplementedError("UIF only supports a single density matrix")
        return self._nr_if(mol, grids, (dma, dmb), spin=1, hermi=hermi, max_memory=max_memory)

    def nr_rks_fxc(self, mol, grids, xc_code, dm0, dms, relativity=0, hermi=0,
                   rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
        if not self._use_functional():
            return super().nr_rks_fxc(
                mol, grids, xc_code, dm0, dms, relativity, hermi, rho0, vxc, fxc, max_memory, verbose
            )
        cache = rho0 if isinstance(rho0, IFResponseCache) else None
        if dm0 is None and cache is not None:
            dm0 = cache.dm0
        if dm0 is None:
            raise ValueError("IF response requires a reference density matrix")
        if hermi == 2:
            return np.zeros_like(np.asarray(dms))
        return apply_if_response(
            self, mol, grids, dm0, dms, spin=0, hermi=hermi,
            max_memory=max_memory, cache=cache
        ).vmat

    def nr_uks_fxc(self, mol, grids, xc_code, dm0, dms, relativity=0, hermi=0,
                   rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
        if not self._use_functional():
            return super().nr_uks_fxc(
                mol, grids, xc_code, dm0, dms, relativity, hermi, rho0, vxc, fxc, max_memory, verbose
            )
        cache = rho0 if isinstance(rho0, IFResponseCache) else None
        if dm0 is None and cache is not None:
            dm0 = cache.dm0
        if dm0 is None:
            raise ValueError("IF response requires a reference density matrix")
        if hermi == 2:
            arr = np.asarray(dms)
            if arr.ndim == 2:
                return np.zeros((2,) + arr.shape, dtype=arr.dtype)
            if arr.ndim == 3 and arr.shape[0] == 2:
                return np.zeros_like(arr)
            if arr.ndim == 4 and arr.shape[0] == 2:
                return np.zeros_like(arr)
            if arr.ndim == 4 and arr.shape[1] == 2:
                return np.zeros_like(np.moveaxis(arr, 1, 0))
            return np.zeros_like(arr)
        return apply_if_response(
            self, mol, grids, dm0, dms, spin=1, hermi=hermi,
            max_memory=max_memory, cache=cache
        ).vmat

    def nr_rks_fxc_st(self, mol, grids, xc_code, dm0, dms_alpha, hermi=0, singlet=True,
                      rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
        if not self._use_functional():
            return super().nr_rks_fxc_st(
                mol, grids, xc_code, dm0, dms_alpha, hermi, singlet, rho0, vxc, fxc, max_memory, verbose
            )
        if hermi == 2:
            return np.zeros_like(np.asarray(dms_alpha))
        cache = rho0 if isinstance(rho0, IFResponseCache) else None
        if dm0 is None and cache is not None:
            dm0 = cache.dm0
        if dm0 is None:
            raise ValueError("IF response requires a reference density matrix")
        dm0 = np.asarray(dm0)
        if dm0.ndim == 2:
            dm0 = np.asarray((dm0 * .5, dm0 * .5))
        # PySCF passes the full restricted trial and halves its fxc tensor.
        # Our tensor is a placeholder: apply that factor to the spin trials
        # instead, then use the complete unrestricted IF chain rule.
        alpha = np.asarray(dms_alpha) * .5
        trials = np.asarray((alpha, alpha if singlet else -alpha))
        return apply_if_response(
            self, mol, grids, dm0, trials, spin=1, hermi=hermi,
            max_memory=max_memory, cache=cache
        ).vmat[0]

    @staticmethod
    def _dm_from_mos(mo_coeff, mo_occ):
        if isinstance(mo_coeff, (tuple, list)) or np.asarray(mo_coeff).ndim == 3:
            return np.asarray([
                (np.asarray(c)[:, np.asarray(o) > 0] * np.asarray(o)[np.asarray(o) > 0]).dot(
                    np.asarray(c)[:, np.asarray(o) > 0].conj().T
                )
                for c, o in zip(mo_coeff, mo_occ)
            ]).real
        coeff = np.asarray(mo_coeff)
        occ = np.asarray(mo_occ)
        occupied = coeff[:, occ > 0]
        return ((occupied * occ[occ > 0]).dot(occupied.conj().T)).real

    @staticmethod
    def _response_placeholders():
        return np.zeros(1, dtype=np.float64), np.zeros((1, 1, 2), dtype=np.float64)

    def cache_xc_kernel(
        self, mol, grids, xc_code, mo_coeff, mo_occ, spin=0, max_memory=2000
    ):
        if not self._use_functional():
            return super().cache_xc_kernel(
                mol, grids, xc_code, mo_coeff, mo_occ, spin=spin, max_memory=max_memory
            )
        dm = self._dm_from_mos(mo_coeff, mo_occ)
        if spin and dm.ndim == 2:
            dm = np.asarray((dm * .5, dm * .5))
        response_spin = 1 if dm.ndim == 3 else 0
        cache = build_if_response_cache(
            self, mol, grids, dm, spin=response_spin, max_memory=max_memory
        )
        vxc, fxc = self._response_placeholders()
        return cache, vxc, fxc

    def cache_xc_kernel1(self, mol, grids, xc_code, dm, spin=0, max_memory=2000):
        if not self._use_functional():
            return super().cache_xc_kernel1(
                mol, grids, xc_code, dm, spin=spin, max_memory=max_memory
            )
        dm_arr = np.asarray(dm)
        if spin and dm_arr.ndim == 2:
            dm_arr = np.asarray((dm_arr * .5, dm_arr * .5))
        response_spin = 1 if dm_arr.ndim == 3 else 0
        cache = build_if_response_cache(
            self, mol, grids, dm_arr, spin=response_spin, max_memory=max_memory
        )
        vxc, fxc = self._response_placeholders()
        return cache, vxc, fxc
