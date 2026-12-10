import numpy as np
import pytest

from pyscf import dft, gto, ifdft
from pyscf.ifdft import registry as registry_mod
from pyscf.ifdft.mixers import LinearMixer
from pyscf.ifdft.models import IFModelSpec


_MN15_WEIGHTS = np.asarray(
    [
        0.073852235,
        -0.839976156,
        -3.082660125,
        -1.02881285,
        -0.811697255,
        -0.063404387,
        2.54805518,
        -5.031578906,
        0.31702159,
        2.981868205,
        -0.749503735,
        0.231825661,
        1.261961411,
        1.665920815,
        7.483304941,
        -2.544245723,
        1.384720031,
        6.902569885,
        1.657399451,
        2.98526709,
        6.89391326,
        2.489813993,
        1.454724691,
        -5.054324071,
        2.35273334,
        1.299104132,
        1.203168217,
        0.121595877,
        8.048348238,
        21.91203659,
        -1.852335832,
        -3.4722735,
        -1.564591493,
        -2.29578769,
        3.666482991,
        10.87074639,
        9.696691388,
        0.630701064,
        -0.505825216,
        -3.562354535,
        1.093250748,
        -0.269735037,
        6.368997613,
        -0.245337101,
        -1.587103441,
        0.124698862,
        1.605819855,
        0.466206031,
        3.484978654,
        1.427424993,
        -3.57883682,
        7.398727547,
        3.927810559,
        2.789804639,
        4.988320462,
        3.079464318,
        3.521636859,
        4.769671992,
    ],
    dtype=np.float64,
)

_TEST_FUNCTIONAL = "TEST_MN15_LINEAR"


@pytest.fixture
def mn15_linear_functional():
    labels = ifdft.get_functional("ML25").feature_labels
    spec = IFModelSpec(
        name=_TEST_FUNCTIONAL,
        feature_set="ml25",
        mixer=LinearMixer(_MN15_WEIGHTS),
        hf_coeff=0.44,
        rsh_coeff=(0.0, 0.44, 0.0),
        xctype="MGGA",
        feature_keys=labels[8:],
    )
    ifdft.register_functional(spec)
    try:
        yield _TEST_FUNCTIONAL
    finally:
        registry_mod._SPECS.pop(_TEST_FUNCTIONAL, None)
        registry_mod._MODELS.pop(_TEST_FUNCTIONAL, None)
        registry_mod._ALIASES.pop(_TEST_FUNCTIONAL, None)


@pytest.mark.parametrize(
    "if_cls,post_cls,native_cls,atom,spin,basis",
    (
        (
            ifdft.RIF,
            ifdft.IFPostRKS,
            dft.RKS,
            "Si 0 0 0; H 0 0 1.48; H 1.25 0 -0.45; H -0.625 1.082 -0.45; H -0.625 -1.082 -0.45",
            0,
            "cc-pvdz",
        ),
        (ifdft.UIF, ifdft.IFPostUKS, dft.UKS, "Li 0 0 0", 1, "cc-pvdz"),
    ),
)
def test_x2c_mn15_linear_matches_native(
    mn15_linear_functional, if_cls, post_cls, native_cls, atom, spin, basis
):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)

    native = native_cls(mol, xc="MN15").x2c()
    native.grids.level = 1
    native.conv_tol = 1e-10
    native.max_cycle = 100
    e_native = native.kernel()

    if_mf = if_cls(mol, xc=mn15_linear_functional).x2c()
    if_mf.grids.level = 1
    if_mf.conv_tol = 1e-10
    if_mf.max_cycle = 100
    e_if = if_mf.kernel()

    post = post_cls(
        native, xc=mn15_linear_functional, grids=native.grids
    ).x2c()
    e_post = post.kernel().e_tot

    assert native.converged
    assert if_mf.converged
    assert np.allclose(e_if, e_native, rtol=1e-10, atol=1e-8)
    assert np.allclose(e_post, e_native, rtol=1e-10, atol=1e-8)


def test_x2c_zero_cycle_scf_matches_postscf_for_explicit_density(monkeypatch):
    mol = gto.M(atom="Li 0 0 0", basis="sto-3g", spin=1, verbose=0)
    dm = dft.UKS(mol).x2c().get_init_guess()

    if_mf = ifdft.UIF(mol, xc="ML25").x2c()
    if_mf.grids.level = 0
    if_mf.max_cycle = 0
    e_zero_cycle = if_mf.kernel(dm0=dm)

    def fail_classical_build(*args, **kwargs):
        raise AssertionError("post-SCF rebuilt J/K instead of using the fixed-density cache")

    monkeypatch.setattr(
        "pyscf.ifdft.postscf._classical_energy_and_hf_exchange", fail_classical_build
    )
    post = ifdft.IFPostUKS(if_mf, xc="ML25", dm=dm, grids=if_mf.grids).x2c()
    result = post.kernel()

    assert getattr(result.density_mf, "with_x2c", None) is not None
    assert np.allclose(result.e_tot, e_zero_cycle, rtol=1e-11, atol=1e-9)
