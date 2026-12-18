"""API-7 layouts, contractions, batching, and validation (unit-test grids)."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from itertools import combinations_with_replacement
import numpy as np
import pytest
from pyscf import lib
from pyscf.ifdft import IFXCFeatureSet
from pyscf.ifdft import _libifxc
from pyscf.ifdft._libifxc import MGGAResult
from pyscf.ifdft.ifxc import IFXCEvaluator


def inputs(spin, n=1051):
    rng = np.random.default_rng(610+spin)
    rho = rng.uniform(.3, .8, (spin+1, n))
    sigma = rng.uniform(.005, .02, (3 if spin else 1, n))
    tau = rng.uniform(.1, .2, (spin+1, n))
    return rho, sigma, tau


@pytest.mark.parametrize("key,feature,rho,sigma,tau,expected", [
    ("ml26", "lak_x",
     [0.06993566410906872, 7.208485414129057e-5],
     [0.024053493789036724, -3.6440759514553e-5, 7.786312071027057e-8],
     [0.04325934982153253, 0.00013501990403846532],
     [-0.056513258912323984, 3.59837730723447, 4.80002662484224e-12]),
    ("ml25", "mn15_cc011",
     [0.07186258091829083, 1.925808606666333e-6],
     [0.033145100064867775, 1.8014567759388603e-7, 2.2300767883210897e-12],
     [0.05765444909866371, 1.447493783002052e-7],
     [0.012177845693764164, 557.383914008092, 0.0026663546382044204]),
])
def test_single_beta_orbital_exchange_partials(key, feature, rho, sigma, tau, expected):
    # LiH+ grid points contributing to the hydrogen 1s Fock discrepancy.
    # Reference partials were differentiated at 80 and 120 decimal digits
    # using spin-scaled LAK exchange and the MN15 LDA-exchange * u * w term.
    with IFXCFeatureSet(key) as backend:
        index = backend.feature_labels().index(feature)
        result = backend.vxc(np.array(rho)[:, None], np.array(sigma)[:, None],
                             np.array(tau)[:, None], spin=1)
        actual = (result.vrho[1, 0, index], result.vsigma[2, 0, index],
                  result.vtau[1, 0, index])
    np.testing.assert_allclose(actual, expected, rtol=5e-11, atol=0, equal_nan=False)


def test_metadata_and_handle_lifetime():
    assert (3, 2, 0) <= _libifxc._version() < (4, 0, 0)
    assert _libifxc._lib.IFDFT_ifxc_api_version() == 7
    assert _libifxc._feature_set_keys() == ("ml25", "ml26")
    with IFXCFeatureSet("ml26") as b:
        assert b.nfeatures == 69 and b.info.max_deriv_order == 2
        assert b.feature_labels()[-3:] == ("cs1_same_spin_1", "cs1_same_spin_2", "cs1_opposite_spin")
    with pytest.raises(RuntimeError, match="closed"):
        b.exc(*inputs(0, 1), spin=0)


@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("key", ["ml25", "ml26"])
def test_full_and_contracted_named_calls(spin, key):
    args = inputs(spin, 9)
    rng = np.random.default_rng(617)
    with IFXCFeatureSet(key) as b:
        nf = b.nfeatures
        full = b.exc_vxc_fxc(*args, spin=spin)
        assert full.zk.shape == (9, nf)
        for name in ("exc", "vxc", "fxc", "exc_vxc", "vxc_fxc"):
            subset = getattr(b, name)(*args, spin=spin)
            for field, values in subset.arrays().items():
                np.testing.assert_allclose(values, getattr(full, field), rtol=2e-12, atol=2e-12)
        weights = rng.uniform(-.1, .2, 9)
        expected = weights @ full.zk
        out = np.empty(nf)
        assert b.integrate(*args, weights, spin=spin, out=out) is out
        np.testing.assert_allclose(out, expected, rtol=2e-12, atol=2e-12)
        coeff = rng.normal(size=(3, nf))
        jac = MGGAResult()
        actual = b.vxc_fxc_contracted(*args, coeff, spin=spin, jacobian=jac)
        for field, values in actual.arrays().items():
            expected = np.einsum("tf,kgf->tkg", coeff, getattr(full, field))
            np.testing.assert_allclose(values, expected, rtol=2e-12, atol=2e-12)
        for field, values in jac.arrays().items():
            np.testing.assert_allclose(values, getattr(full, field), rtol=2e-12, atol=2e-12)
        first = b.vxc_contracted(*args, coeff, spin=spin)
        for field, values in first.arrays().items():
            np.testing.assert_allclose(values, getattr(actual, field), rtol=2e-12, atol=2e-12)
        saved = {f: x.copy() for f, x in actual.arrays().items()}
        assert b.vxc_fxc_contracted(*args, coeff*.5, spin=spin, out=actual) is actual
        for f, x in actual.arrays().items():
            np.testing.assert_allclose(x, saved[f]*.5, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("spin", [0, 1])
def test_prefix_and_third_order(spin):
    args = inputs(spin, 5)
    with IFXCFeatureSet("ml25") as a, IFXCFeatureSet("ml26") as b:
        x = a.exc_vxc_fxc_kxc(*args, spin=spin)
        y = b.exc_vxc_fxc(*args, spin=spin)
        for field, value in y.arrays().items():
            prefix = value[..., :66]
            np.testing.assert_allclose(prefix, getattr(x, field), rtol=2e-12, atol=2e-12)
        for operation in ("kxc", "vxc_fxc_kxc"):
            third = getattr(a, operation)(*args, spin=spin)
            for field, value in third.arrays().items():
                np.testing.assert_allclose(value, getattr(x, field), rtol=2e-12, atol=2e-12)
        with pytest.raises(_libifxc.IFDFTBackendError, match="unsupported derivative"):
            b.kxc(*args, spin=spin)


def _partial_derivatives(result, variables, order):
    # Within each named field, spin components are packed in lexicographic
    # order. For example v2rho2 contains (a,a), (a,b), (b,b).
    components = defaultdict(list)
    for indices in combinations_with_replacement(range(len(variables)), order):
        names = [variables[i] for i in indices]
        field = f"v{order}"
        for name in dict.fromkeys(names):
            count = names.count(name)
            field += name if count == 1 else f"{name}{count}"
        components[field].append(indices)
    partials = {}
    for field, indices in components.items():
        partials.update(zip(indices, getattr(result, field), strict=True))
    return partials


@pytest.mark.parametrize("spin", [0, 1])
def test_ml25_kxc_matches_finite_difference_of_fxc(spin):
    rho = np.array([[.4, .7], [.31, .53]])[:spin+1]
    sigma = np.array([[.012, .020], [.003, -.004], [.018, .024]])[:2*spin+1]
    tau = np.array([[.20, .40], [.15, .27]])[:spin+1]
    args = (rho, sigma, tau)
    variables = ["rho"] * len(rho) + ["sigma"] * len(sigma) + ["tau"] * len(tau)
    step = 2e-6
    with IFXCFeatureSet("ml25") as backend:
        third = _partial_derivatives(backend.kxc(*args, spin=spin), variables, 3)
        # Vary each independent input at both points, keeping the other
        # inputs fixed. Compare every feature, including mixed-spin partials.
        for axis, (group, row) in enumerate(
            (g, r) for g, array in enumerate(args) for r in range(len(array))
        ):
            plus = [array.copy() for array in args]
            minus = [array.copy() for array in args]
            plus[group][row] += step
            minus[group][row] -= step
            upper = _partial_derivatives(backend.fxc(*plus, spin=spin), variables, 2)
            lower = _partial_derivatives(backend.fxc(*minus, spin=spin), variables, 2)
            for pair in upper:
                indices = tuple(sorted((*pair, axis)))
                difference = (upper[pair] - lower[pair]) / (2 * step)
                np.testing.assert_allclose(
                    third[indices], difference, rtol=2e-6, atol=2e-8,
                    err_msg=f"spin={spin}, derivative inputs={indices}",
                )


@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("operation", ["exc_vxc_fxc", "integrate", "vxc_contracted", "vxc_fxc_contracted"])
def test_threads_subgrids_and_reused_outputs(spin, operation):
    args = inputs(spin)
    with IFXCFeatureSet("ml26") as b:
        rng = np.random.default_rng(771)
        extra = ([rng.uniform(-.1, .2, args[0].shape[1])] if operation == "integrate" else
                 [rng.normal(size=(3, 69))] if operation.endswith("contracted") else [])
        method = getattr(b, operation)
        with lib.with_omp_threads(1):
            expected = method(*args, *extra, spin=spin)
        with lib.with_omp_threads(8):
            actual = method(*args, *extra, spin=spin)
            if operation == "integrate":
                np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
                split = 503
                pieces = [method(*(a[:, sl] for a in args), extra[0][sl], spin=spin)
                          for sl in (slice(0, split), slice(split, None))]
                np.testing.assert_allclose(sum(pieces), actual, rtol=2e-12, atol=2e-12)
            else:
                for field, value in actual.arrays().items():
                    np.testing.assert_allclose(value, getattr(expected, field), rtol=2e-12, atol=2e-12)
                saved = {f: a.copy() for f, a in actual.arrays().items()}
                # Direct subinterval writes must neither copy nor touch neighbors.
                target = MGGAResult(**{f: (a[..., 31:1019] if operation.endswith("contracted")
                                         else a[..., 31:1019, :])
                                      for f, a in actual.arrays().items()})
                for a in target.arrays().values():
                    a.fill(np.nan)
                method(*(a[:, 31:1019] for a in args), *extra, spin=spin, out=target)
                for f, a in actual.arrays().items():
                    np.testing.assert_allclose(a, saved[f], rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("spin", [0, 1])
def test_empty_vacuum_and_validation(spin):
    with IFXCFeatureSet("ml26") as b:
        r, s, t = inputs(spin, 0)
        assert b.exc(r, s, t, spin=spin).zk.shape == (0, 69)
        assert not b.integrate(r, s, t, np.empty(0), spin=spin).any()
        r, s, t = inputs(spin, 4)
        r[:, :2] = 0
        output = b.exc_vxc_fxc(r, s, t, spin=spin)
        for a in output.arrays().values():
            assert not a[..., :2, :].any()
            assert np.isfinite(a).all()
        with pytest.raises(ValueError, match="shape"):
            b.exc(r, s[:, :3], t, spin=spin)
        with pytest.raises(ValueError, match="coefficients"):
            b.vxc_contracted(r, s, t, np.ones(68), spin=spin)
        bad = MGGAResult(zk=np.empty((4, 69), dtype=np.float32))
        with pytest.raises(ValueError, match="float64"):
            b.exc(r, s, t, spin=spin, out=bad)
        overlap = np.ones((4, 69))
        with pytest.raises(ValueError, match="overlap"):
            b.exc(overlap.ravel()[:4*(spin+1)].reshape(spin+1, 4), s, t,
                  spin=spin, out=MGGAResult(zk=overlap))
        with pytest.raises(ValueError, match="spin"):
            b.exc(r, s, t, spin=3)


def test_concurrent_native_handle_is_reentrant():
    # Exercise the C guarantee directly; Python evaluators own mutable worker pools.
    class Model(ct.Structure):
        _fields_ = [("info", ct.c_void_p), ("impl", ct.c_void_p)]

    class Handle(ct.Structure):
        _fields_ = [("info", ct.c_void_p), ("impl", ct.c_void_p), ("model", Model)]
    native = _libifxc._lib
    native.ifxc_init.argtypes = [ct.POINTER(Handle), ct.c_int, ct.c_int]
    native.ifxc_end.argtypes = [ct.POINTER(Handle)]
    native.ifxc_model_init.argtypes = [ct.POINTER(Handle), ct.c_int, ct.c_char_p]
    native.ifxc_mgga_vxc_fxc.argtypes = [ct.POINTER(Handle), ct.POINTER(_libifxc._Input),
        ct.POINTER(_libifxc._OUTPUTS[1]), ct.POINTER(_libifxc._OUTPUTS[2])]
    native.ifxc_mgga_exc.argtypes = [ct.POINTER(Handle), ct.POINTER(_libifxc._Input),
                                   ct.POINTER(_libifxc._OUTPUTS[0])]
    h = Handle()
    assert native.ifxc_init(ct.byref(h), 2, 2) == 0
    assert native.ifxc_model_init(ct.byref(h), 2, None) == 0
    r, s, t = inputs(1, 256)
    inp = _libifxc._Input(256, *map(_libifxc._ptr, (r, s, t)), 0, 0, 0)
    def call(_):
        out = np.empty((256, 69))
        descriptor = _libifxc._OUTPUTS[0](256, _libifxc._ptr(out))
        assert native.ifxc_mgga_exc(ct.byref(h), ct.byref(inp), ct.byref(descriptor)) == 0
        return out
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(call, range(8)))
        for a in outputs[1:]:
            np.testing.assert_allclose(a, outputs[0], rtol=2e-12, atol=2e-12)
    finally:
        native.ifxc_end(ct.byref(h))


@pytest.mark.parametrize("spin", [0, 1])
def test_native_api_does_not_depend_on_pyscf_weighting(spin):
    evaluator = IFXCEvaluator("ml26")
    rng = np.random.default_rng(115)
    rho = rng.uniform(.1, .3, (2, 5, 9) if spin else (5, 9))
    trial = rng.normal(size=rho.shape)*.005
    weights = rng.uniform(-.1, .3, 9)
    coefficients = rng.normal(size=69)
    analytic = evaluator.eval_weighted_second_derivative_response(rho, trial, weights, coefficients, spin=spin)
    step = 1e-4
    plus = evaluator.eval_weighted_first_derivatives(rho+step*trial, weights, coefficients, spin=spin)
    minus = evaluator.eval_weighted_first_derivatives(rho-step*trial, weights, coefficients, spin=spin)
    np.testing.assert_allclose(analytic, (plus-minus)/(2*step), atol=2e-7, rtol=2e-6)
    evaluator.close()


@pytest.mark.parametrize("spin", [0, 1])
def test_directional_derivative_streams_bounded_scratch(spin, monkeypatch):
    rng = np.random.default_rng(715)
    n = 4101  # Cross two full scratch blocks and a tail.
    rho = rng.uniform(.1, .3, (2, 5, n) if spin else (5, n))
    trial = rng.normal(size=rho.shape)*.005
    weights = rng.uniform(-.1, .3, n)
    with IFXCEvaluator("ml26") as evaluator, lib.with_omp_threads(1):
        original = evaluator._backend.vxc
        first = original(*evaluator._inputs(rho, spin), spin=spin)
        direction = evaluator._directions(rho, trial[None], spin)[0]
        jac = np.concatenate((first.vrho, first.vsigma, first.vtau))
        expected = np.einsum('kgf,kg,g->f', jac, direction, weights)
        def bounded(r, s, t, **kwargs):
            assert r.shape[-1] < n  # Stream bounded blocks rather than the whole grid.
            return original(r, s, t, **kwargs)
        monkeypatch.setattr(evaluator._backend, "vxc", bounded)
        actual = evaluator.eval_feature_directional_derivative(rho, trial, weights, spin=spin)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('key', ['ml25', 'ml26'])
def test_full_feature_strides_and_fused_parent_slices(spin, key):
    n, start, stop = 1073, 17, 1054  # Multiple bridge workers and a tail.
    args = inputs(spin, n)
    with IFXCFeatureSet(key) as backend, lib.with_omp_threads(4):
        nf = backend.nfeatures
        operation = 'exc_vxc_fxc_kxc' if key == 'ml25' else 'exc_vxc_fxc'
        reference = getattr(backend, operation)(*args, spin=spin)
        parents = {name: np.full(a.shape[:-2]+(n+9, nf), np.nan)
                   for name, a in reference.arrays().items()}
        views = MGGAResult(**{name: a[..., start:stop, :] for name, a in parents.items()})
        sliced = tuple(a[:, start:stop] for a in args)
        getattr(backend, operation)(*sliced, spin=spin, out=views)
        for name, parent in parents.items():
            assert getattr(views, name).base is parent
            np.testing.assert_allclose(parent[..., start:stop, :],
                getattr(reference, name)[..., start:stop, :], rtol=2e-12, atol=2e-12)
            assert np.isnan(parent[..., :start, :]).all()
            assert np.isnan(parent[..., stop:, :]).all()
        jac = MGGAResult(**{name: getattr(views, name) for name in ('vrho', 'vsigma', 'vtau')})
        for a in jac.arrays().values():
            a.fill(np.nan)
        coefficients = np.arange(2*nf).reshape(2, nf)/nf
        contracted = backend.vxc_fxc_contracted(*sliced, coefficients, spin=spin, jacobian=jac)
        for name, a in jac.arrays().items():
            np.testing.assert_allclose(a, getattr(reference, name)[..., start:stop, :],
                                       rtol=2e-12, atol=2e-12)
        for name, a in contracted.arrays().items():
            expected = np.einsum('tf,kgf->tkg', coefficients,
                                 getattr(reference, name)[:, start:stop, :])
            np.testing.assert_allclose(a, expected, rtol=2e-12, atol=2e-12)
        for parent in parents.values():
            assert np.isnan(parent[..., :start, :]).all()
            assert np.isnan(parent[..., stop:, :]).all()


def test_full_output_validation_rejects_old_and_irregular_layouts():
    with IFXCFeatureSet('ml26') as backend:
        args = inputs(1, 4)
        for bad in (np.empty((69, 4)), np.empty((4, 138))[:, ::2],
                    np.empty((8, 69))[::2], np.empty((4, 69))[:, ::-1]):
            with pytest.raises(ValueError):
                backend.exc(*args, spin=1, out=MGGAResult(zk=bad))
        bad = np.empty((4, 69))
        bad.flags.writeable = False
        with pytest.raises(ValueError, match='writable'):
            backend.exc(*args, spin=1, out=MGGAResult(zk=bad))
        # Different component strides within the same order cannot share ld.
        outputs = MGGAResult(vrho=np.full((2, 7, 69), np.nan)[:, :4],
                             vsigma=np.full((3, 8, 69), np.nan)[:, :4],
                             vtau=np.full((2, 7, 69), np.nan)[:, :4])
        with pytest.raises(ValueError, match='leading dimension'):
            backend.vxc(*args, spin=1, out=outputs)
        assert all(np.isnan(a).all() for a in outputs.arrays().values())


@pytest.mark.parametrize('api,version,message', [
    (6, (2, 1, 0), 'API version 7'),
    (7, (2, 1, 0), r'libifxc >=3\.2\.0'),
    (7, (3, 0, 0), r'libifxc >=3\.2\.0'),
    (7, (3, 1, 0), r'libifxc >=3\.2\.0'),
    (7, (4, 0, 0), r'libifxc >=3\.2\.0'),
])
def test_binding_rejects_incompatible_backend_before_evaluation(monkeypatch, api, version, message):
    import importlib.util
    import sys
    from types import SimpleNamespace

    backend = SimpleNamespace(
        IFDFT_ifxc_api_version=lambda: api,
        ifxc_version_major=lambda: version[0],
        ifxc_version_minor=lambda: version[1],
        ifxc_version_patch=lambda: version[2],
    )
    monkeypatch.setattr(lib, 'load_library', lambda _: backend)
    name = 'pyscf.ifdft._incompatible_binding_test'
    spec = importlib.util.spec_from_file_location(name, _libifxc.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(ImportError, match=message):
        spec.loader.exec_module(module)
