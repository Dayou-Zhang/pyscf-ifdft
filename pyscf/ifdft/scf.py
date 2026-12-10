import numpy as np
from pyscf import dft, lib
from pyscf.lib import logger

from ._density import validated_density
from ._energy import classical_energy_identity, exchange_coefficients
from .features import build_context
from .grids import IFGridManager
from .numint import IntegralFeatureNumInt
from .registry import get_functional
from .response import _ResponseGrid


def _apply_options(obj, options):
    removed = {"if_coeff_mix", "if_coeff_tol"}.intersection(options)
    if removed:
        names = ", ".join(sorted(removed))
        raise TypeError(f"Coupled-SCF options were removed: {names}")
    for key, value in options.items():
        setattr(obj, key, value)


class _IFSCFMixin:
    grids = _ResponseGrid()
    nlcgrids = _ResponseGrid()

    @property
    def if_quadrature_cache(self):
        return getattr(self, "_if_quadrature_cache", "auto")

    @if_quadrature_cache.setter
    def if_quadrature_cache(self, value):
        if not isinstance(value, str) or value not in ("auto", "off"):
            raise ValueError("if_quadrature_cache must be 'auto' or 'off'")
        self._if_quadrature_cache = value

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, "IF quadrature cache = %s", self.if_quadrature_cache)
        return self

    def _require_capability(self, capability, operation):
        if not bool(getattr(self.if_model, capability)):
            raise NotImplementedError(
                f"{self.if_model.name} does not support {operation}"
            )

    def _require_scf_support(self, operation="SCF"):
        self._require_capability("supports_scf", operation)

    def _init_if_model(self, xc, *, grids=None, **options):
        self.if_model = get_functional(xc)._for_calculation()
        self.if_xc = self.if_model.name
        self.xc = self.if_xc
        base_ni = self._numint
        self._numint = IntegralFeatureNumInt(self.if_model, base_ni=base_ni)
        if grids is not None:
            self.grids = grids
        self.small_rho_cutoff = 0.0
        _apply_options(self, options)
        self._ifdft_grids = IFGridManager(self.mol, self.grids)
        self._ifdft_nlcgrids = None

    def _requires_nlc_grid(self):
        evaluator = getattr(getattr(self, "_numint", None), "ifxc", None)
        return bool(getattr(evaluator, "requires_nlc_grid", False))

    def _grid_manager(self, mol=None):
        if mol is None:
            mol = self.mol
        manager = getattr(self, "_ifdft_grids", None)
        if manager is None or manager.grids is not self.grids or manager.mol is not mol:
            manager = IFGridManager(mol, self.grids)
            self._ifdft_grids = manager
        return manager

    def _nlc_grid_manager(self, mol=None):
        if mol is None:
            mol = self.mol
        grids = getattr(self, "nlcgrids", None)
        if grids is None:
            grids = self.grids
        manager = getattr(self, "_ifdft_nlcgrids", None)
        if manager is None or manager.grids is not grids or manager.mol is not mol:
            manager = IFGridManager(mol, grids)
            self._ifdft_nlcgrids = manager
        return manager

    def initialize_grids(self, mol=None, dm=None):
        if mol is None:
            mol = self.mol
        self._grid_manager(mol).ensure_built(with_non0tab=True)
        if self._requires_nlc_grid():
            self._nlc_grid_manager(mol).ensure_built(with_non0tab=True)
        return self

    def _sync_if_method_identity(self):
        df = getattr(self, "with_df", None)
        # Newton shares NumInt with its base SCF object and evaluates keyframe
        # potentials through that base while reusing the wrapper's response.
        # The optimizer class is not a physical-method change. Keep the current
        # DF/X2C settings in the key, including wrapper-specific settings.
        method_class = type(self.remove_soscf())
        identity = (method_class, id(df), repr(getattr(df, "auxbasis", None)),
                    getattr(self, "only_dfj", None),
                    id(getattr(self, "with_x2c", None)), self.direct_scf_tol)
        if getattr(self._numint, "_if_method_identity", None) != identity:
            self._numint._if_method_identity = identity
            self._invalidate_if_caches()

    def _invalidate_if_caches(self):
        self._numint._if_reference_state = None
        if hasattr(self._numint.ifxc, "_nonlocal_cache"):
            self._numint.ifxc._nonlocal_cache = None
        self._ifdft_fixed_density_cache = None

    def _if_jk_identity(self, mol, hermi):
        builder = self.get_jk
        df = getattr(self, "with_df", None)
        return (
            self._numint._if_method_identity,
            self._numint._mol_identity(mol),
            getattr(mol, "omega", None),
            getattr(builder, "__func__", builder),
            id(getattr(df, "_cderi", None)),
            hermi,
        )

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        self._sync_if_method_identity()
        self._numint._if_quadrature_cache = self.if_quadrature_cache
        if dm is None:
            dm = self.make_rdm1()
        dm = validated_density(dm)
        evaluator = getattr(getattr(self, "_numint", None), "ifxc", None)
        composite = getattr(evaluator, "evaluate_scf", None)
        if not callable(composite):
            return super().get_veff(
                mol=mol,
                dm=dm,
                dm_last=dm_last,
                vhf_last=vhf_last,
                hermi=hermi,
            )

        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.make_rdm1()
        spin = int(isinstance(self, dft.uks.UKS))
        if spin:
            if dm.ndim == 2:
                logger.warn(
                    self,
                    "Incompatible dm dimension. Treat dm as RHF density matrix.",
                )
                dm = np.repeat(dm[None] * 0.5, 2, axis=0)
            if dm.ndim != 3 or dm.shape[0] != 2:
                raise NotImplementedError(
                    "Composite UIF supports one alpha/beta density pair"
                )
        elif dm.ndim != 2:
            raise NotImplementedError(
                "Composite RIF supports one density matrix"
            )

        if self.grids.coords is None:
            self.initialize_grids(mol, dm)
        if hermi == 2:
            zeros = np.zeros_like(dm)
            return lib.tag_array(
                zeros,
                ecoul=0.0,
                exc=0.0,
                vj=np.zeros_like(dm[0] if spin else dm),
                vk=np.zeros_like(dm),
            )

        previous_dm = np.asarray(dm_last)
        if spin and previous_dm.ndim == 2:
            previous_dm = np.repeat(previous_dm[None] * 0.5, 2, axis=0)
        incremental_jk = (
            self._eri is None and self.direct_scf
            and previous_dm.shape == dm.shape
            and np.shape(getattr(vhf_last, "vj", None)) == dm.shape[-2:]
            and np.shape(getattr(vhf_last, "vk", None)) == dm.shape
            and getattr(vhf_last, "_if_jk_state", None) == (
                self._if_jk_identity(mol, hermi),
                self._numint._array_identity(previous_dm),
            )
        )
        # Follow PySCF's direct-SCF policy. Retain raw K: its nonlinear mixer
        # coefficient belongs to the current density and cannot be accumulated.
        jk_dm = np.asarray(dm) - previous_dm if incremental_jk else dm
        jk_start = logger.perf_counter()
        raw_j, raw_k = self.get_jk(mol, jk_dm, hermi)
        jk_time = logger.perf_counter() - jk_start
        if spin:
            vj = np.asarray(raw_j[0] + raw_j[1])
            total_dm = dm[0] + dm[1]
        else:
            vj = np.asarray(raw_j)
            total_dm = dm
        if incremental_jk:
            vj = vj + vhf_last.vj
            raw_k = np.asarray(raw_k) + vhf_last.vk

        max_memory = self.max_memory - lib.current_memory()[0]
        nelec, exc, vif = self._numint.nr_composite_scf(
            mol,
            self.grids,
            dm,
            spin=spin,
            raw_k=raw_k,
            nlcgrids=getattr(self, "nlcgrids", None),
            hermi=hermi,
            max_memory=max_memory,
            jk_time=jk_time,
        )
        logger.debug(self, "nelec by numeric integration = %s", nelec)
        veff = vif + vj
        ecoul = 0.5 * np.einsum(
            "ij,ji->", total_dm, vj, optimize=True
        ).real
        return lib.tag_array(
            veff,
            ecoul=float(ecoul),
            exc=float(exc),
            vj=vj,
            vk=np.asarray(raw_k),
            _if_jk_state=(self._if_jk_identity(mol, hermi),
                          self._numint._array_identity(dm)),
        )

    def reset(self, mol=None):
        result = super().reset(mol)
        self._invalidate_if_caches()
        return result

    def scf(self, *args, **kwargs):
        self._require_scf_support("SCF")
        self._grid_manager().ensure_built(with_non0tab=True)
        dm0 = kwargs.get("dm0", args[0] if args else None)
        energy = super().scf(*args, **kwargs)
        if int(getattr(self, "max_cycle", 0)) <= 0 and dm0 is not None:
            density_dm = dm0
        else:
            density_dm = self.make_rdm1()
        self._cache_fixed_density_energy(density_dm)
        return energy

    kernel = lib.alias(scf, alias_name="kernel")

    def _cache_fixed_density_energy(self, dm):
        summary = getattr(self, "scf_summary", {})
        state = self._numint._matching_reference_state(
            self.mol, self.grids, dm, spin=int(isinstance(self, dft.uks.UKS)),
            nlcgrids=getattr(self, "nlcgrids", None) if self._requires_nlc_grid() else None)
        features = None if state is None else state.features
        required = ("nuc", "e1", "coul", "exc")
        if features is None or any(key not in summary for key in required):
            self._ifdft_fixed_density_cache = None
            return
        context = build_context(
            self.mol,
            spin_polarized=isinstance(self, dft.uks.UKS),
            grids=self.grids,
        )
        e_ifxc = float(
            self.if_model.evaluate(
                np.asarray(features, dtype=np.float64).reshape(-1),
                order=0,
                need_energy=True,
                context=context,
            ).energy
        )
        hf_coeff = float(getattr(self.if_model, "hf_coeff", 0.0))
        e_hf_exchange = float(summary["exc"]) - e_ifxc
        self._ifdft_fixed_density_cache = {
            "method_identity": classical_energy_identity(self),
            "exchange_coefficients": exchange_coefficients(hf_coeff, self.if_model.rsh_coeff),
            "dm": np.array(dm, dtype=np.float64, copy=True),
            "e_classical": float(summary["nuc"] + summary["e1"] + summary["coul"]),
            # Store the actual weighted exchange, including any range split.
            "e_hf_exchange": e_hf_exchange,
        }

    def x2c(self):
        """Return the PySCF spin-free X2C version of this IF method."""
        return super().x2c()

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        """Return the PySCF density-fitted version of this IF method."""
        evaluator = getattr(getattr(self, "_numint", None), "ifxc", None)
        composite = getattr(evaluator, "evaluate_scf", None)
        if auxbasis is None and with_df is None:
            from pyscf.df.addons import make_auxbasis

            omega, alpha, beta = self.if_model.rsh_coeff
            needs_k = (
                callable(composite)
                or abs(float(self.if_model.hf_coeff)) > 0.0
                or any(abs(value) > 0.0 for value in (omega, alpha, beta))
            )
            # Choose through ordinary PySCF aliases so its auxiliary-basis
            # selector never has to interpret a private IF functional name.
            auxbasis = make_auxbasis(
                self.mol, xc="HF" if needs_k else "LDA"
            )
        mf = super().density_fit(
            auxbasis=auxbasis, with_df=with_df, only_dfj=only_dfj
        )
        from pyscf.df.df_jk import _DFHF
        from ._density_fit import _IFDensityFit

        if not isinstance(mf, _IFDensityFit):
            mf = lib.view(mf, lib.replace_class(type(mf), _DFHF, _IFDensityFit))
        mf._sync_if_method_identity()
        return mf

    def do_nlc(self):
        return False

    def gen_response(self, *args, **kwargs):
        self._sync_if_method_identity()
        self._require_capability("supports_response", "response calculations")
        evaluator = getattr(getattr(self, "_numint", None), "ifxc", None)
        if callable(getattr(evaluator, "evaluate_scf", None)):
            from .response import gen_composite_response

            if isinstance(self, dft.uks.UKS):
                names = (
                    "mo_coeff",
                    "mo_occ",
                    "with_j",
                    "hermi",
                    "max_memory",
                    "with_nlc",
                )
            else:
                names = (
                    "mo_coeff",
                    "mo_occ",
                    "singlet",
                    "hermi",
                    "max_memory",
                    "with_nlc",
                )
            if len(args) > len(names):
                raise TypeError(
                    f"gen_response expected at most {len(names)} positional arguments"
                )
            options = dict(zip(names, args))
            overlap = set(options).intersection(kwargs)
            if overlap:
                name = sorted(overlap)[0]
                raise TypeError(
                    f"gen_response got multiple values for argument {name!r}"
                )
            options.update(kwargs)
            return gen_composite_response(self, **options)
        return super().gen_response(*args, **kwargs)

    def nuc_grad_method(self, *args, **kwargs):
        raise NotImplementedError("IF nuclear gradients are unavailable")

    Gradients = nuc_grad_method

    def TDA(self, *args, **kwargs):
        raise NotImplementedError("IF excited-state calculations are unavailable")

    TDDFT = TDA

    def stability(self, *args, **kwargs):
        self._require_capability("supports_response", "stability analysis")
        from ._stability import stability

        return stability(self, *args, **kwargs)


class RIF(_IFSCFMixin, dft.rks.RKS):
    _keys = dft.rks.RKS._keys | {
        "if_model",
        "if_xc",
        "if_quadrature_cache",
        "_ifdft_grids",
        "_ifdft_nlcgrids",
        "_ifdft_fixed_density_cache",
    }

    def __init__(self, mol, xc="ML25", *, grids=None, **options):
        self.if_model = None
        self.if_xc = None
        super().__init__(mol, xc="LDA,VWN")
        self._init_if_model(xc, grids=grids, **options)


class UIF(_IFSCFMixin, dft.uks.UKS):
    _keys = dft.uks.UKS._keys | {
        "if_model",
        "if_xc",
        "if_quadrature_cache",
        "_ifdft_grids",
        "_ifdft_nlcgrids",
        "_ifdft_fixed_density_cache",
    }

    def __init__(self, mol, xc="ML25", *, grids=None, **options):
        self.if_model = None
        self.if_xc = None
        super().__init__(mol, xc="LDA,VWN")
        self._init_if_model(xc, grids=grids, **options)
