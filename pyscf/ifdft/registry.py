from collections.abc import Iterable
from dataclasses import replace

from .backends.libifxc import canonical_feature_set_key
from .ifxc import IFXCEvaluator
from .functionals.ml26 import ML26FeatureEvaluator
from .mixers.native import NativeModel
from .mixers.mlx26 import MLX26Mixer
from .functionals.mlx26 import MLX26_FEATURE_KEYS
from .models import IFModel, IFModelSpec, build_feature_map

_SPECS: dict[str, IFModelSpec] = {}
_MODELS: dict[str, IFModel] = {}
_ALIASES: dict[str, str] = {}
_COMPOSITE_EVALUATORS = {ML26FeatureEvaluator.feature_set: ML26FeatureEvaluator}


def _normalize_name(name: str) -> str:
    text = str(name).strip().upper()
    if text.startswith("MGGA_XC_"):
        text = text[len("MGGA_XC_") :]
    return text


def _make_backend(feature_set: str):
    evaluator = _COMPOSITE_EVALUATORS.get(str(feature_set).strip().lower())
    if evaluator is not None:
        return evaluator()
    key = canonical_feature_set_key(feature_set)
    return IFXCEvaluator(key)


def register_functional(spec: IFModelSpec, aliases: Iterable[str] = ()) -> IFModelSpec:
    """Register an integral-feature functional and optional alternative names.

    Feature keys must be unique and follow the mixer's required input order.
    Global hybrids are supported. The range-separation parameter (``omega``)
    must be zero; range-separated hybrids are not supported.
    """
    if not isinstance(spec, IFModelSpec):
        raise TypeError("register_functional expects an IFModelSpec")
    if spec.rsh_coeff[0] != 0:
        raise ValueError("Range-separated IF functionals are unsupported (omega must be zero)")
    evaluator = _COMPOSITE_EVALUATORS.get(str(spec.feature_set).strip().lower())
    trained_keys = getattr(spec.mixer, "feature_keys", None)
    if trained_keys is not None:
        trained_keys = tuple(trained_keys)
    keys = spec.feature_keys if spec.feature_keys is not None else trained_keys
    if keys is not None:
        keys = tuple(keys)
        seen = set()
        for key in keys:
            if key in seen:
                raise ValueError(f"Duplicate feature key {key!r} in {spec.name}")
            seen.add(key)
        if spec.feature_keys is not keys:
            spec = replace(spec, feature_keys=keys)
        if trained_keys is not None and keys != trained_keys:
            raise ValueError("feature_keys must follow the trained mixer input order")
    if trained_keys is None and evaluator is not None and keys is not None:
        backend = evaluator()
        try:
            if keys != backend.feature_labels():
                raise ValueError(
                    "ML26 requires all 79 features in canonical order; "
                    "omit feature_keys or supply the complete ordered feature labels"
                )
        finally:
            backend.close()
    canonical = _normalize_name(spec.name)
    _SPECS[canonical] = spec
    _MODELS.pop(canonical, None)
    _ALIASES[canonical] = canonical
    for alias in aliases:
        _ALIASES[_normalize_name(alias)] = canonical
    return spec


def available_functionals() -> tuple[str, ...]:
    return tuple(sorted(spec.name for spec in _SPECS.values()))


def describe_functional(name: str) -> IFModelSpec:
    key = _ALIASES.get(_normalize_name(name), _normalize_name(name))
    try:
        return _SPECS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown IF functional {name!r}") from exc


def get_functional(name: str) -> IFModel:
    key = _ALIASES.get(_normalize_name(name), _normalize_name(name))
    try:
        model = _MODELS[key]
    except KeyError:
        spec = describe_functional(name)
        backend = _make_backend(spec.feature_set)
        if isinstance(spec.mixer, NativeModel):
            mixer = spec.mixer._for_evaluator(backend)
            spec = replace(spec, mixer=mixer, hf_coeff=mixer.hf_coeff)
        feature_map, inverse_map = build_feature_map(spec, backend)
        model = IFModel(spec=spec, backend=backend, feature_map=feature_map, inverse_map=inverse_map)
        _MODELS[key] = model
    return model


_ml25_mixer = NativeModel(1)
register_functional(
    IFModelSpec(
        name="ML25",
        feature_set="ml25",
        mixer=_ml25_mixer,
        hf_coeff=_ml25_mixer.hf_coeff,
        xctype="MGGA",
    ),
    aliases=("MGGA_XC_ML25",),
)

register_functional(
    IFModelSpec(
        name="ML26",
        feature_set="ml26",
        feature_version=ML26FeatureEvaluator.feature_version,
        mixer=NativeModel(2),
        hf_coeff=0.0,
        xctype="MGGA",
        supports_scf=True,
        supports_gradients=False,
        supports_response=True,
    ),
    aliases=("MGGA_XC_ML26",),
)


_mlx26_mixer = MLX26Mixer.from_npz()
register_functional(
    IFModelSpec(
        name="MLX26",
        feature_set="ml26",
        feature_version=ML26FeatureEvaluator.feature_version,
        feature_keys=MLX26_FEATURE_KEYS,
        mixer=_mlx26_mixer,
        hf_coeff=_mlx26_mixer.hf_coeff,
    ),
    aliases=("MGGA_XC_MLX26",),
)
