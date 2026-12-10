import numpy as np
import pytest

from pyscf import ifdft
from pyscf.ifdft import registry as registry_mod
from pyscf.ifdft.models import IFModel, IFModelSpec, build_feature_map


class ToyBackend:
    nfeatures = 3

    def feature_labels(self):
        return ("a", "b", "c")


def test_linear_mixer_evaluate_contract():
    mixer = ifdft.mixers.LinearMixer([1.0, -2.0, 0.5], intercept=0.25)
    features = np.array([3.0, 4.0, 5.0])

    result = mixer.evaluate(features, order=1, need_energy=True)
    assert np.allclose(result.energy, 0.25 + 3.0 - 8.0 + 2.5)
    assert np.allclose(result.gradient, [1.0, -2.0, 0.5])
    assert result.hessian is None

    result = mixer.evaluate(features, order=2, need_energy=False)
    assert result.energy is None
    assert np.allclose(result.gradient, [1.0, -2.0, 0.5])
    assert result.hessian.shape == (3, 3)
    np.testing.assert_allclose(result.hessian, 0.0, rtol=0, atol=1e-12)


def test_model_feature_key_reordering_and_backend_embedding():
    mixer = ifdft.mixers.LinearMixer([2.0, -1.0])
    spec = IFModelSpec(
        name="TOY",
        feature_set="toy",
        mixer=mixer,
        feature_keys=("c", "a"),
    )
    feature_map, inverse_map = build_feature_map(spec, ToyBackend())
    model = IFModel(spec=spec, backend=ToyBackend(), feature_map=feature_map, inverse_map=inverse_map)

    backend_features = np.array([10.0, 20.0, 30.0])
    model_features = model.select_features(backend_features)
    result = model.evaluate(model_features, order=2, need_energy=True)

    assert np.allclose(model_features, [30.0, 10.0])
    assert np.allclose(result.energy, 50.0)
    assert np.allclose(result.gradient, [2.0, -1.0])
    assert np.allclose(model.to_backend_gradient(result.gradient), [-1.0, 0.0, 2.0])
    assert np.allclose(model.to_backend_hessian(result.hessian), np.zeros((3, 3)))


def test_register_functional_requires_model_spec():
    mixer = ifdft.mixers.LinearMixer([1.0])
    spec = IFModelSpec(
        name="TMP_LINEAR",
        feature_set="mgga_xc_ml25",
        mixer=mixer,
        feature_keys=("lak_x",),
    )

    try:
        ifdft.register_functional(spec, aliases=("TMP_LINEAR_ALIAS",))
        model = ifdft.get_functional("TMP_LINEAR_ALIAS")
        assert "TMP_LINEAR" in ifdft.available_functionals()
        assert ifdft.describe_functional("TMP_LINEAR_ALIAS") is spec
        assert model.backend.feature_set == "ml25"
        assert model.feature_labels == ("lak_x",)
    finally:
        registry_mod._SPECS.pop("TMP_LINEAR", None)
        registry_mod._MODELS.pop("TMP_LINEAR", None)
        registry_mod._ALIASES.pop("TMP_LINEAR", None)
        registry_mod._ALIASES.pop("TMP_LINEAR_ALIAS", None)


@pytest.mark.parametrize("inherited", [False, True], ids=["explicit", "trained"])
def test_register_rejects_repeated_feature_keys(inherited, monkeypatch):
    for name in ("_SPECS", "_MODELS", "_ALIASES"):
        monkeypatch.setattr(registry_mod, name, getattr(registry_mod, name).copy())
    model = ifdft.get_functional("ML25")
    original = ifdft.describe_functional("ML25")
    keys = ("lak_x", "lak_x")
    mixer = ifdft.mixers.LinearMixer([1., 2.])
    if inherited:
        mixer.feature_keys = keys
    spec = IFModelSpec(name="ML25", feature_set="ml25", mixer=mixer,
                       feature_keys=None if inherited else keys)
    with pytest.raises(ValueError, match="Duplicate feature key 'lak_x'"):
        ifdft.register_functional(spec, aliases=("INVALID_DUPLICATE",))
    assert ifdft.describe_functional("ML25") is original
    assert ifdft.get_functional("ML25") is model
    with pytest.raises(KeyError):
        ifdft.describe_functional("INVALID_DUPLICATE")


def test_register_accepts_reordered_ml25_subset(monkeypatch):
    for name in ("_SPECS", "_MODELS", "_ALIASES"):
        monkeypatch.setattr(registry_mod, name, getattr(registry_mod, name).copy())
    labels = ifdft.get_functional("ML25").feature_labels
    keys = (labels[1], labels[0])
    spec = IFModelSpec(name="REORDERED", feature_set="ml25", feature_keys=keys,
                       mixer=ifdft.mixers.LinearMixer([1., 2.]))
    ifdft.register_functional(spec)
    model = ifdft.get_functional("REORDERED")
    assert model.feature_labels == keys
    np.testing.assert_allclose(
        model.select_features(np.arange(len(labels))), [1, 0], rtol=0, atol=0
    )


@pytest.mark.parametrize("selection", ["partial", "reordered", "duplicate", "empty"])
@pytest.mark.parametrize("feature_set", ["ml26", " ML26 "])
def test_register_ml26_rejects_noncanonical_features_atomically(selection, feature_set):
    model = ifdft.get_functional("ML26")
    labels = model.feature_labels
    keys = {
        "partial": labels[:1],
        "reordered": labels[::-1],
        "duplicate": labels[:-1] + labels[:1],
        "empty": (),
    }[selection]
    spec = IFModelSpec(
        name="ML26", feature_set=feature_set, feature_keys=keys,
        mixer=ifdft.mixers.LinearMixer(np.ones(len(keys))),
    )
    before = tuple(mapping.copy() for mapping in (
        registry_mod._SPECS, registry_mod._MODELS, registry_mod._ALIASES,
    ))
    message = "Duplicate feature key" if selection == "duplicate" else "all 79 features in canonical order"
    with pytest.raises(ValueError, match=message):
        ifdft.register_functional(spec, aliases=("INVALID_ML26",))
    assert ifdft.get_functional("ML26") is model
    for mapping, original in zip((registry_mod._SPECS, registry_mod._MODELS,
                                 registry_mod._ALIASES), before):
        assert mapping == original


@pytest.mark.parametrize("explicit_keys", [False, True])
def test_register_ml26_accepts_complete_canonical_features(explicit_keys, monkeypatch):
    from pyscf import gto

    for name in ("_SPECS", "_MODELS", "_ALIASES"):
        monkeypatch.setattr(registry_mod, name, getattr(registry_mod, name).copy())
    labels = ifdft.get_functional("ML26").feature_labels
    coefficients = np.zeros(len(labels))
    coefficients[0] = 1.
    spec = IFModelSpec(
        name="CANONICAL_ML26", feature_set="ml26",
        feature_keys=labels if explicit_keys else None,
        mixer=ifdft.mixers.LinearMixer(coefficients),
    )
    ifdft.register_functional(spec)
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = ifdft.RIF(mol, xc=spec.name)
    # Small numerical regression, not a timing benchmark.
    mf.grids.atom_grid = mf.nlcgrids.atom_grid = (10, 14)
    dm = mf.get_init_guess()
    potential = mf.get_veff(dm=dm)
    result = ifdft.IFPostRKS(
        mf, xc=spec.name, dm=dm, grids=mf.grids, nlcgrids=mf.nlcgrids,
    ).kernel()
    np.testing.assert_allclose(potential.exc, result.e_ifxc, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mf._numint.last_feat_e[0], result.features,
                               atol=1e-12, rtol=0)
