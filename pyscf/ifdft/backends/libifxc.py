from functools import lru_cache

from .. import _libifxc
from ..features import FeatureInfo, FeatureSetInfo

_ALIASES = {
    "mgga_xc_ml25": "ml25",
    "ml25": "ml25",
    "mgga_xc_ml26": "ml26",
    "ml26": "ml26",
}

_NAMES = {
    "ml25": "ML25 integral features",
    "ml26": "ML26 semilocal integral features",
}


def canonical_feature_set_key(key: str) -> str:
    text = str(key).strip().lower()
    canonical = _ALIASES.get(text, text)
    if canonical not in _libifxc._feature_set_keys():
        # Let the backend raise its native error message for unknown keys.
        _libifxc._feature_count(canonical)
    return canonical


def available_feature_sets() -> tuple[str, ...]:
    return _libifxc._feature_set_keys()


@lru_cache(None)
def describe_feature_set(key: str) -> FeatureSetInfo:
    canonical = canonical_feature_set_key(key)
    labels = _libifxc._feature_keys(canonical)
    return FeatureSetInfo(
        key=canonical,
        name=_NAMES.get(canonical, canonical),
        nfeatures=_libifxc._feature_count(canonical),
        max_deriv_order=_libifxc._feature_set_max_deriv_order(canonical),
        xctype=_libifxc._feature_set_xctype(canonical),
        labels=labels,
    )


def describe_feature(key: str, index: int) -> FeatureInfo:
    info = describe_feature_set(key)
    return FeatureInfo(index=int(index), key=info.labels[int(index)])


class IFXCFeatureSet:
    """Evaluate libifxc features and their density derivatives.

    Use ``exc``, ``vxc``, ``fxc``, and ``kxc`` for values and derivatives
    through third order, or their combined forms for several orders at once.
    These operations return named arrays in :class:`MGGAResult`. Values use
    ``(point, feature)`` order; full derivatives use
    ``(component, point, feature)`` order. ``integrate`` returns features
    integrated with the supplied quadrature weights.

    Use as a context manager or call ``close()`` to release backend resources.
    """

    def __init__(self, key: str):
        self.key = canonical_feature_set_key(key)
        self.info = describe_feature_set(self.key)
        self._handle = _libifxc._create_evaluator(self.key)
        self._closed = False

    def close(self):
        if not self._closed:
            _libifxc._destroy_evaluator(self._handle)
            self._handle = None
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("IFXCFeatureSet is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def nfeatures(self) -> int:
        return self.info.nfeatures

    def feature_labels(self) -> tuple[str, ...]:
        return self.info.labels

    def _evaluate(self, operation, rho, sigma, tau, *, spin, **kwargs):
        if self._closed:
            raise RuntimeError("IFXCFeatureSet is closed")
        return _libifxc._evaluate(self._handle, self.nfeatures, operation,
                                 rho, sigma, tau, spin=spin, **kwargs)

    def integrate(self, rho, sigma, tau, weights, *, spin, out=None):
        return self._evaluate("integrate", rho, sigma, tau, spin=spin, weights=weights, out=out)

    def vxc_contracted(self, rho, sigma, tau, coefficients, *, spin, out=None):
        return self._evaluate("vxc_contracted", rho, sigma, tau, spin=spin,
                              coefficients=coefficients, out=out)

    def vxc_fxc_contracted(self, rho, sigma, tau, coefficients, *, spin, out=None, jacobian=None):
        return self._evaluate("vxc_fxc_contracted", rho, sigma, tau, spin=spin,
                              coefficients=coefficients, out=out, jacobian=jacobian)

    def exc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("exc", rho, sigma, tau, spin=spin, out=out)

    def vxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("vxc", rho, sigma, tau, spin=spin, out=out)

    def fxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("fxc", rho, sigma, tau, spin=spin, out=out)

    def kxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("kxc", rho, sigma, tau, spin=spin, out=out)

    def exc_vxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("exc_vxc", rho, sigma, tau, spin=spin, out=out)

    def vxc_fxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("vxc_fxc", rho, sigma, tau, spin=spin, out=out)

    def exc_vxc_fxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("exc_vxc_fxc", rho, sigma, tau, spin=spin, out=out)

    def vxc_fxc_kxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("vxc_fxc_kxc", rho, sigma, tau, spin=spin, out=out)

    def exc_vxc_fxc_kxc(self, rho, sigma, tau, *, spin, out=None):
        return self._evaluate("exc_vxc_fxc_kxc", rho, sigma, tau, spin=spin, out=out)
