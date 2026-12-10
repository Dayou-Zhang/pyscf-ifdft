"""Native model ownership and parameter handling."""
from types import SimpleNamespace
import ctypes as ct
import numpy as np
import pytest
from pyscf import ifdft, gto
from pyscf.ifdft import _libifxc as native
from pyscf.ifdft.mixers import NativeModel


def test_native_metadata_and_instance_ownership():
    info = native._model_info(2)
    assert info['nfeatures'] == 79
    assert info['feature_version'] == 'ml26-r35'
    np.testing.assert_array_equal(info['local_to_model'], np.r_[0:66,74:77])
    model = ifdft.get_functional('ML26')
    assert model.feature_labels == info['feature_names']
    np.testing.assert_allclose(model.backend._semilocal_coefficients(np.arange(79)),
                               info['local_to_model'], rtol=0, atol=0)
    mol = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    a, b = ifdft.RIF(mol,xc='ML26'), ifdft.UIF(mol,xc='ML26')
    assert a.if_model.mixer._backend is a._numint.ifxc._semilocal._backend
    assert b.if_model.mixer._backend is b._numint.ifxc._semilocal._backend
    assert a.if_model.mixer._backend is not b.if_model.mixer._backend


def test_native_error_preserves_outputs():
    model = NativeModel(1)
    values = np.zeros(66)
    context = np.array([np.nan])
    e, g, h = np.full(1,1.), np.full(66,2.), np.full((66,66),3.)
    out = native._ModelOut(*(native._ptr(a) for a in (e,g,h)))
    rc = native._lib.IFDFT_ifxc_model_evaluate(model._backend._handle,0,
        native._ptr(values),native._ptr(context),ct.byref(out))
    assert rc != 0
    np.testing.assert_allclose(e, 1.0, rtol=0, atol=0)
    np.testing.assert_allclose(g, 2.0, rtol=0, atol=0)
    np.testing.assert_allclose(h, 3.0, rtol=0, atol=0)


def test_native_linear_custom_parameters(tmp_path):
    path = tmp_path/'linear.params'
    coefficients = np.linspace(-1,1,66)
    path.write_text('IFXC_MODEL_V1 3 66 0\n'+ '\n'.join(map(str,[.2,.5,*coefficients])))
    model = NativeModel(3, path)
    np.testing.assert_allclose(model.hf_coeff, .2, rtol=0, atol=1e-12)
    features = np.arange(66,dtype=float)
    result = model.evaluate(features,order=2,need_energy=True)
    np.testing.assert_allclose(result.energy,.5+coefficients@features)
    np.testing.assert_allclose(result.gradient, coefficients, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.hessian, 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize('contents', [
    'IFXC_MODEL_V1 3 65 0\n',
    'IFXC_MODEL_V1 3 66 0\n0 0 nan',
    'IFXC_MODEL_V1 3 66 0\n' + '0 '*68 + 'extra',
])
def test_failed_model_init_preserves_features(tmp_path, contents):
    path = tmp_path/'bad.params'
    path.write_text(contents)
    with ifdft.IFXCFeatureSet('ml25') as backend:
        rc = native._lib.IFDFT_ifxc_model_init(backend._handle,0,3,str(path).encode())
        assert rc == 12
        result = backend.integrate(np.array([[.4]]),np.array([[.02]]),
                                   np.array([[.1]]),np.ones(1),spin=0)
        assert result.shape == (66,) and np.all(np.isfinite(result))
        native._raise_on_status(native._lib.IFDFT_ifxc_model_init(backend._handle,0,3,None))


def test_model_defined_context_array():
    model = NativeModel(2)
    features = np.linspace(-1, 1, 79)
    array = model.evaluate(features, order=2, need_energy=True, context=[2.0])
    named = model.evaluate(features, order=2, need_energy=True,
                           context=SimpleNamespace(nelec=(1., 1.)))
    np.testing.assert_allclose(array.energy, named.energy, rtol=1e-12, atol=1e-12, equal_nan=False)
    np.testing.assert_allclose(array.gradient, named.gradient, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(array.hessian, named.hessian, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='context must have shape'):
        model.evaluate(features, order=0, need_energy=True, context=[1., 1.])
