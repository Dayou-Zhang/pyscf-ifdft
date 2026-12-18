"""Native model ownership and parameter handling."""
from types import SimpleNamespace
import ctypes as ct
import subprocess
import sys

import numpy as np
import pytest
from pyscf import dft, gto, ifdft
from pyscf.ifdft import _libifxc as native
from pyscf.ifdft.mixers import NativeModel


def test_builtin_models_need_no_npz_files():
    # Start before registration so a load during import cannot hide in the registry.
    code = '''
from pathlib import Path
import sys
import numpy as np
from pyscf import dft

def reject_npz(event, args):
    if event == 'open' and str(args[0]).endswith('.npz'):
        raise AssertionError(args[0])

sys.addaudithook(reject_npz)
from pyscf import ifdft
from pyscf.ifdft.mixers import NativeModel

assert not list(Path(ifdft.__file__).parent.rglob('*.npz'))
for name in ('ML25', 'ML26', 'MLX26', 'MoE26'):
    model = ifdft.get_functional(name)
    assert isinstance(model.mixer, NativeModel)
    assert model.mixer.parameter_file is None
    result = model.evaluate(np.zeros(model.nfeatures), order=2, need_energy=True, context=[2])
    assert np.isfinite(result.energy)
    assert np.isfinite(result.gradient).all()
    assert np.isfinite(result.hessian).all()
'''
    subprocess.run([sys.executable, '-c', code], check=True, timeout=30)


@pytest.mark.parametrize('name,number', [('ML26', 2), ('MoE26', 4), ('MLX26', 5)])
def test_native_metadata_and_instance_ownership(name, number):
    info = native._model_info(number)
    assert info['nfeatures'] == (78 if name == 'MLX26' else 79)
    assert info['feature_version'] == 'ml26-r35'
    np.testing.assert_array_equal(info['local_to_model'], np.r_[0:66,74:77])
    model = ifdft.get_functional(name)
    assert model.feature_labels == info['feature_names']
    np.testing.assert_allclose(model.backend._semilocal_coefficients(np.arange(79)),
                               info['local_to_model'], rtol=0, atol=0)
    mol = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    a, b = ifdft.RIF(mol, xc=name), ifdft.UIF(mol, xc=name)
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


def _write_moe26_parameters(path, *, temperature=.5, std=3., hf=0.):
    # Only the first expert returns one. Its router logit is log(5)/2
    # plus GELU of the standardized exchange feature.
    with path.open('w') as file:
        file.write(f'IFXC_MODEL_V1 4 79 5000 6 32\n{hf} {temperature}\n')
        file.write('0 ' * 78 + '-1\n')
        file.write('1 ' * 78 + f'{std}\n')
        file.write(f'{np.log(5)/2} ' + '0 ' * (5 + 32))
        file.write('1 ' + '0 ' * (6 * 32 - 1))
        file.write('0 ' * 78 + '1 ' + '0 ' * (31 * 79))
        for expert in range(6):
            file.write('1 ' if expert == 0 else '0 ')
            file.write('0 ' * (5000 * (2 + 79)))


def test_moe26_custom_router_parameters(tmp_path):
    path = tmp_path / 'moe26.params'
    temperature, std = .5, 3.
    _write_moe26_parameters(path, temperature=temperature, std=std)
    model = NativeModel(4, path)
    nelec = 10
    features = np.zeros(79)
    features[-1] = -nelec
    result = model.evaluate(features, order=2, need_energy=True, context=[nelec])

    # At the mean, p = 1/2, dp/dlogit = 1/(4T) and d²p/dlogit² = 0.
    # GELU has slope 1/2 and curvature sqrt(2/pi) at zero.
    gradient = np.zeros(79)
    hessian = np.zeros((79, 79))
    gradient[-1] = .5 / (4 * temperature * std)
    hessian[-1, -1] = np.sqrt(2 / np.pi) / (4 * temperature * std**2 * nelec)
    np.testing.assert_allclose(result.energy, nelec / 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.gradient, gradient, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.hessian, hessian, rtol=0, atol=1e-12)


@pytest.mark.parametrize('parameter,value', [
    ('temperature', 0.), ('temperature', -1.), ('std', 0.), ('std', -1.), ('hf', 1.),
])
def test_moe26_rejects_invalid_parameters(tmp_path, parameter, value):
    path = tmp_path / 'invalid.params'
    _write_moe26_parameters(path, **{parameter: value})
    with pytest.raises(native.IFDFTBackendError, match='invalid model parameter file'):
        NativeModel(4, path)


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


def test_moe26_native_model_and_exchange():
    model = ifdft.get_functional('moe26')
    assert model.name == 'MoE26'
    assert isinstance(model.mixer, NativeModel)
    assert model.mixer.model_id == 4
    assert model.mixer.info['name'] == model.name
    assert model.mixer.info['feature_names'] == model.feature_labels
    assert model.feature_labels == ifdft.get_functional('ML26').feature_labels
    assert model.feature_labels[-1] == 'e_hf_exchange'
    assert model.nfeatures == 79
    assert model.supports_scf and model.supports_response
    assert not model.supports_gradients
    np.testing.assert_allclose(model.hf_coeff, 0., atol=1e-14)
    mol = gto.M(atom='Li 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = ifdft.UIF(mol, xc='MoE26')
    assert mf.if_model.mixer._backend is mf._numint.ifxc._semilocal._backend
    assert mf.if_model.mixer._backend is not model.mixer._backend
    mf.grids.level = mf.nlcgrids.level = 0
    post = ifdft.IFPostUKS(mf, xc='MoE26', grids=mf.grids, nlcgrids=mf.nlcgrids)
    result = post.kernel(dm=mf.get_init_guess())
    assert result.features[-1] < 0
    np.testing.assert_allclose(result.e_hf_exchange, 0., atol=1e-14)
    np.testing.assert_allclose(result.e_tot, result.e_classical + result.e_ifxc,
                               rtol=0, atol=1e-12)


# Fixed-density energies from the MoE26 checkpoint in double precision.
@pytest.mark.parametrize('post_cls,density_cls,atom,spin,exchange,neural,total', [
    (ifdft.IFPostRKS, dft.RKS, 'H 0 0 0; H 0 0 0.74', 0,
     -0.6747559268144484, -0.7141816508887556, -1.156185031470733),
    (ifdft.IFPostUKS, dft.UKS, 'Li 0 0 0', 1,
     -1.8254525329277822, -1.811297909695753, -7.300933410372665),
])
def test_moe26_converged_mn15_postscf_components(
    post_cls, density_cls, atom, spin, exchange, neural, total
):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    source = density_cls(mol, xc='MN15')
    source.grids.level = 0
    source.grids.prune = None
    source.conv_tol = 1e-10
    source.kernel()
    assert source.converged
    result = post_cls(source, xc='MoE26', grids=source.grids, nlcgrids=source.grids).kernel()
    assert result.feature_labels[-1] == 'e_hf_exchange'
    np.testing.assert_allclose(
        [result.features[-1], result.e_hf_exchange, result.e_ifxc, result.e_tot],
        [exchange, 0., neural, total], rtol=0, atol=1e-10,
    )


@pytest.mark.parametrize('spin', [0, 1])
def test_moe26_response_matches_potential_difference(spin):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', charge=spin,
                spin=spin, verbose=0)
    mf = (ifdft.UIF if spin else ifdft.RIF)(mol, xc='MoE26')
    mf.grids.level = mf.nlcgrids.level = 0
    mf.grids.prune = mf.nlcgrids.prune = None
    mf.conv_tol = 1e-9
    mf.kernel()
    assert mf.converged
    # Fractional occupations keep both displacements positive definite and
    # avoid crossing the iso-orbital floor in the beta channel of LiH+.
    coeff = mf.mo_coeff
    occ = .8 * mf.mo_occ + .2 * mf.mo_occ.mean(axis=-1, keepdims=True)
    dm = mf.make_rdm1(coeff, occ)
    trial = np.zeros_like(dm)
    trial[..., 0, -1] = trial[..., -1, 0] = 1.
    trial = coeff @ trial @ coeff.swapaxes(-2, -1)
    response = mf.gen_response(coeff, occ, hermi=1)(trial)
    for step in (1e-5, 5e-6):
        h = step / np.max(np.abs(trial))
        plus = np.asarray(mf.get_veff(dm=dm + h * trial))
        minus = np.asarray(mf.get_veff(dm=dm - h * trial))
        np.testing.assert_allclose(response, (plus - minus)/(2*h), rtol=2e-7, atol=2e-8)


def test_moe26_h2_response_along_single_orbital_density():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = ifdft.RIF(mol, xc='MoE26')
    mf.grids.level = mf.nlcgrids.level = 0
    mf.grids.prune = mf.nlcgrids.prune = None
    mf.kernel()
    assert mf.converged
    dm = np.asarray(mf.make_rdm1())
    direction = dm / np.linalg.norm(dm)
    # Scaling preserves the single-orbital density. Check the curvature
    # along that path, where the iso-orbital limit is maintained.
    response = mf.gen_response(hermi=1)(direction)
    curvature = np.sum(response * direction)
    post = ifdft.IFPostRKS(mol, xc='MoE26', grids=mf.grids, nlcgrids=mf.nlcgrids)
    h = 1e-4
    center = post.kernel(dm=dm).e_tot
    plus = post.kernel(dm=dm + h * direction).e_tot
    minus = post.kernel(dm=dm - h * direction).e_tot
    np.testing.assert_allclose(curvature, (plus + minus - 2*center)/h**2,
                               rtol=1e-6, atol=1e-7)
