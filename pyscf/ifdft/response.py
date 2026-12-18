from dataclasses import dataclass, field
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from pyscf import dft, lib

from .features import build_context
from .streaming import IFStreamingNumInt


# PySCF copies and wrappers can share NumInt and grids. Each closure belongs
# to the specific method that created it, independently of those shared objects.
_grid_responses = WeakKeyDictionary()


class _ResponseGrid:
    """Observe grid assignments. Reads use PySCF's usual instance attribute."""

    def __set_name__(self, owner, name):
        self.name = name

    def __set__(self, method, grid):
        previous = method.__dict__.get(self.name)
        method.__dict__[self.name] = grid
        if previous is not grid:
            for response in _grid_responses.pop(method, ()):
                response._if_response_cache["primary_identity"] = None


@dataclass(frozen=True)
class IFResponseCache:
    mol: object
    grids: object
    dm0: np.ndarray
    spin: int
    model: object
    mol_identity: tuple
    grid_identity: tuple
    features: np.ndarray
    context: object
    mixer_gradient: np.ndarray
    mixer_hessian: np.ndarray
    full_mixer_gradient: np.ndarray
    full_mixer_hessian: np.ndarray
    feature_labels: tuple[str, ...]
    evaluator_identity: tuple = ()
    _semilocal: dict = field(default_factory=dict, repr=False, compare=False)

    def matches(self, ni, mol, grids, dm0, spin: int) -> bool:
        return (
            self.mol is mol
            and self.grids is grids
            and self.model is ni.if_model
            and self.spin == spin
            and self.mol_identity == ni._mol_identity(mol)
            and self.grid_identity == ni._grid_identity(grids)
            and self.evaluator_identity == ni._evaluator_identity()
            and np.array_equal(self.dm0, np.asarray(dm0))
        )


@dataclass(frozen=True)
class IFResponseResult:
    vmat: np.ndarray
    dfeatures: np.ndarray


def _response_dm_from_mos(mo_coeff, mo_occ):
    if isinstance(mo_coeff, (tuple, list)) or np.asarray(mo_coeff).ndim == 3:
        return np.asarray(
            [
                (
                    np.asarray(coeff)[:, np.asarray(occ) > 0]
                    * np.asarray(occ)[np.asarray(occ) > 0]
                ).dot(np.asarray(coeff)[:, np.asarray(occ) > 0].conj().T)
                for coeff, occ in zip(mo_coeff, mo_occ)
            ],
            dtype=np.float64,
        )
    coeff = np.asarray(mo_coeff)
    occ = np.asarray(mo_occ)
    occupied = coeff[:, occ > 0]
    return np.asarray(
        (occupied * occ[occ > 0]).dot(occupied.conj().T),
        dtype=np.float64,
    )


def _rks_response_batch(dms):
    arr = np.asarray(dms, dtype=np.float64)
    if arr.ndim == 2:
        return arr[None], True
    if arr.ndim == 3:
        return arr, False
    raise ValueError(f"Expected RKS response matrices, got {arr.shape}")


def _uks_response_batch(dms):
    arr = np.asarray(dms, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 2:
        return arr[:, None], True
    if arr.ndim == 4 and arr.shape[0] == 2:
        return arr, False
    if arr.ndim == 4 and arr.shape[1] == 2:
        return np.moveaxis(arr, 1, 0), False
    raise ValueError(f"Expected UKS response matrices, got {arr.shape}")


def gen_composite_response(
    mf,
    mo_coeff=None,
    mo_occ=None,
    *,
    singlet=None,
    hermi=0,
    max_memory=None,
    with_j=True,
    with_nlc=True,
):
    """Generate the response closure for a composite IF evaluator.

    Composite functionals include density-dependent features beyond PySCF's
    semilocal ``rho/vxc/fxc`` representation. The evaluator caches the
    reference state and applies the semilocal, nonlocal, exact orbital exchange,
    and mixer-Hessian contributions to each trial density.

    For ML26, MLX26, and MoE26, call ``gen_response()`` again after replacing
    ``mf.grids`` or ``mf.nlcgrids``. Applying a response generated with the
    previous grids raises ``RuntimeError``.
    """
    # PySCF sets ``with_nlc=False`` automatically when ``mf.do_nlc()`` is
    # false.  ML26 keeps ``do_nlc`` false to prevent a second, additive VV10
    # energy, but VV10 remains an inseparable input to the composite model.
    if mo_coeff is None:
        mo_coeff = mf.mo_coeff
    if mo_occ is None:
        mo_occ = mf.mo_occ
    dm0 = _response_dm_from_mos(mo_coeff, mo_occ)
    spin = int(isinstance(mf, dft.uks.UKS))
    mol = mf.mol
    responses = _grid_responses.setdefault(mf, WeakSet())
    grids = mf._grid_manager(mol).ensure_built(with_non0tab=True)
    nlcgrids = (
        mf._nlc_grid_manager(mol).ensure_built(with_non0tab=True)
        if mf._requires_nlc_grid()
        else None
    )
    if max_memory is None:
        max_memory = max(
            1, mf.max_memory * 0.8 - lib.current_memory()[0]
        )
    evaluator = mf._numint.ifxc

    cache = evaluator.build_response_cache(
        mf,
        dm0,
        grids=grids,
        nlcgrids=nlcgrids,
        spin=spin,
        mo_coeff=mo_coeff,
        mo_occ=mo_occ,
        max_memory=max_memory,
    )

    if spin == 0:
        dm0 = np.asarray(dm0, dtype=np.float64)

        def vind(dms):
            trial_dms, single = _rks_response_batch(dms)
            result = np.asarray(
                evaluator.response(
                    mf,
                    cache,
                    trial_dms,
                    grids=grids,
                    nlcgrids=nlcgrids,
                    spin=0,
                    singlet=singlet,
                    hermi=hermi,
                    max_memory=max_memory,
                ),
                dtype=np.float64,
            )
            if result.ndim == 2:
                result = result[None]
            if singlet is not False and hermi != 2:
                for index, dm1 in enumerate(trial_dms):
                    result[index] += mf.get_j(
                        mol, dm1, hermi=hermi
                    )
            return result[0] if single else result

    else:
        dm0 = np.asarray(dm0, dtype=np.float64)

        def vind(dms):
            trial_dms, single = _uks_response_batch(dms)
            result = np.asarray(
                evaluator.response(
                    mf,
                    cache,
                    trial_dms,
                    grids=grids,
                    nlcgrids=nlcgrids,
                    spin=1,
                    singlet=None,
                    hermi=hermi,
                    max_memory=max_memory,
                ),
                dtype=np.float64,
            )
            if result.ndim == 3:
                result = result[:, None]
            if with_j and hermi != 2:
                for index in range(trial_dms.shape[1]):
                    vj = np.asarray(
                        mf.get_j(
                            mol, trial_dms[:, index], hermi=hermi
                        ),
                        dtype=np.float64,
                    )
                    result[:, index] += vj[0] + vj[1]
            return result[:, 0] if single else result

    vind._if_response_cache = cache
    responses.add(vind)
    # A grid can also be replaced while the reference is being prepared.
    if responses is not _grid_responses.get(mf):
        cache["primary_identity"] = None
    return vind


def build_if_response_cache(ni, mol, grids, dm0, *, spin: int, max_memory=2000):
    if_model = ni.if_model
    reference = ni._matching_reference_state(mol, grids, dm0, spin=spin)
    if reference is None:
        features, _ = ni.integrate_features(mol, grids, dm0, spin=spin, max_memory=max_memory)
    else:
        features = reference.features
    context = build_context(mol, spin_polarized=bool(spin), grids=grids)
    if reference is not None and reference.mixer_hessian is not None:
        mixer_gradient = reference.mixer_gradient
        mixer_hessian = reference.mixer_hessian
        full_mixer_gradient = reference.full_mixer_gradient
        full_mixer_hessian = reference.full_mixer_hessian
    else:
        mixer_result = if_model.evaluate(features, order=2, need_energy=False, context=context)
        mixer_gradient = np.asarray(mixer_result.gradient, dtype=np.float64).reshape(-1)
        mixer_hessian = np.asarray(mixer_result.hessian, dtype=np.float64)
        full_mixer_gradient = ni._full_feature_coefficients(mixer_gradient)
        full_mixer_hessian = if_model.to_backend_hessian(mixer_hessian)
        if reference is not None:
            ni._store_reference_state(
                mol,
                grids,
                dm0,
                spin=spin,
                features=features,
                mixer_gradient=mixer_gradient,
                mixer_hessian=mixer_hessian,
                full_mixer_gradient=full_mixer_gradient,
                full_mixer_hessian=full_mixer_hessian,
                nelec=reference.nelec,
            )
    feature_labels = tuple(getattr(if_model, "feature_labels", ()))

    return IFResponseCache(
        mol=mol,
        grids=grids,
        dm0=np.array(dm0, copy=True),
        spin=spin,
        model=if_model,
        mol_identity=ni._mol_identity(mol),
        grid_identity=ni._grid_identity(grids),
        features=np.asarray(features, dtype=np.float64).reshape(-1),
        context=context,
        mixer_gradient=mixer_gradient,
        mixer_hessian=mixer_hessian,
        full_mixer_gradient=full_mixer_gradient,
        full_mixer_hessian=full_mixer_hessian,
        feature_labels=feature_labels,
        evaluator_identity=ni._evaluator_identity(),
    )


def apply_if_response(ni, mol, grids, dm0, dms, *, spin: int, hermi=0, max_memory=2000, cache=None):
    if cache is None or not cache.matches(ni, mol, grids, dm0, spin):
        cache = build_if_response_cache(ni, mol, grids, dm0, spin=spin, max_memory=max_memory)
    semilocal_cache = None
    if getattr(ni.ifxc, "_cache_semilocal_response", False):
        from ._semilocal_response import SemilocalResponse

        # PySCF can build its reference cache before choosing the response
        # memory allowance. Reserve grid derivatives only on first application.
        semilocal_cache = cache._semilocal.get("response")
        if semilocal_cache is None or semilocal_cache.budget > max(0., max_memory) * 1e6 * .25:
            semilocal_cache = SemilocalResponse(
                ni.ifxc, cache.full_mixer_gradient, spin, len(grids.weights), max_memory)
            cache._semilocal["response"] = semilocal_cache
    stream = IFStreamingNumInt(ni, mol, grids, spin, max_memory=max_memory,
                               response_cache=semilocal_cache)
    semilocal, dfeatures = stream.contract_semilocal_response_and_dfeatures(
        dm0, dms, cache.full_mixer_gradient, hermi=hermi
    )
    dfeatures_arr = np.asarray(dfeatures, dtype=np.float64)
    single = dfeatures_arr.ndim == 1
    dfeature_batch = dfeatures_arr[np.newaxis, :] if single else dfeatures_arr

    if np.any(cache.full_mixer_hessian):
        coeffs = dfeature_batch @ cache.full_mixer_hessian.T
        outer = stream.contract_vmat_batch(dm0, coeffs, hermi=1)
        if single:
            outer = outer[0] if spin == 0 else outer[:, 0]
    else:
        outer = np.zeros_like(semilocal, dtype=np.float64)

    result = np.asarray(semilocal, dtype=np.float64) + np.asarray(outer, dtype=np.float64)
    model_dfeatures = ni.if_model.select_features(dfeatures)

    ni.last_response_features = np.asarray(cache.features, dtype=np.float64).reshape(1, -1)
    ni.last_feature_derivative = np.asarray(cache.mixer_gradient, dtype=np.float64).reshape(1, -1)
    ni.last_feature_hessian = np.asarray(cache.mixer_hessian, dtype=np.float64)
    ni.last_response_dfeatures = np.asarray(model_dfeatures, dtype=np.float64)
    ni.last_feature_labels = cache.feature_labels
    return IFResponseResult(vmat=result, dfeatures=np.asarray(model_dfeatures, dtype=np.float64))
