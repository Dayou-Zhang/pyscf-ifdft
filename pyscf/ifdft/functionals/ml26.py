"""Composite feature evaluator for the ground-state ML26 functional.

The Rung-3.5 formulas and stretched atomic-orbital construction are adapted
from ``pyscf-r35dft`` (Apache License 2.0). The NGA coefficient is 0.893686,
and the ELF density floor is 1e-6. Fixed-density calculations evaluate
feature values; self-consistent RIF and UIF calculations also evaluate
the derivatives needed for the potential and response.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
from pyscf import gto, lib, scf
from pyscf.dft import numint, xc_deriv
from scipy.special import erf

from ..features import build_context
from ..features import FeatureSetInfo
from ..grids import grids_are_equivalent
from ..ifxc import IFXCEvaluator
from .._libifxc import _model_info
from .._ao_contraction import _dot_ao_ao_sparse, _tau_dot_sparse
from .._native_ml26 import R35Block, _ELF_DENSITY_FLOOR, _NGA_B10

_MODEL_INFO = _model_info(2)


_BETAS = (0.1, 0.2, 1.0, 3.0)
_BETA_TAGS = ("0p1", "0p2", "1p0", "3p0")
_SLOTS = {name: i for i, name in enumerate(_MODEL_INFO["feature_names"])}
_R35_SLOTS = np.array([[_SLOTS[f"r35_2_beta{tag}_{kind}"]
                        for kind in ("local_hybrid", "b05")] for tag in _BETA_TAGS])
_VV10_SLOT = _SLOTS["vv10"]
_HF_SLOT = _SLOTS["e_hf_exchange"]
_NMAX = 0.6
# NGA and e35 share this density floor.
_R35_DENSITY_FLOOR = 1e-10
_NGA_COEFFICIENTS = (
    (1.0, 1.3493, 0.0),
    (_NGA_B10, 3.642, 0.0),
    (0.889355, 0.0, 0.06202),
)
_M11PO_C = np.asarray(
    (-0.170265960, 0.32610431, 0.0, 0.173830277, -0.337808383),
    dtype=np.float64,
)
_M11PO_D = np.asarray(
    (0.0, -0.002379857, 2.026450260, -0.943023593, -4.195668115),
    dtype=np.float64,
)


def _primary_block_memory(max_memory, nao, nspin, nvectors, *, response=False):
    """Translate the available MB to NumInt's five-AO-array block estimate.

    NumInt budgets four AO derivatives and one scratch array. Rung3.5 also
    holds stretched AOs and reference/trial AO-density products. Building a
    trial batch can briefly retain the previous batch, the individual new
    products, and their stacked copy. Reserve for that peak, not just the
    arrays left after assignment. The potential pass has no trial products.

    Conservatively allow 32 KiB per point for feature first derivatives and
    response scratch, plus density-coordinate arrays and the two real Rung3.5
    HVP outputs (24 doubles per point) for each vector. The native directional
    kernel uses fixed point-local scratch per thread; the allowance also
    covers its shared curvature cache (60 doubles per grid point). Feature
    Hessians are separately chunked by SemilocalResponse. Callers subtract
    retained quadrature caches before this calculation. NumInt's minimum
    block size still applies when the requested memory cannot fit a block.
    """
    ao_arrays = 6 + nspin * (1 + 3 * nvectors) if response else 6 + 2 * nspin
    point_bytes = 8 * (ao_arrays * nao + 4096 + 128 * nvectors)
    # Output matrices, their Hermitian sums, and density-matrix scratch.
    matrix_bytes = 5 * nspin * nvectors * nao**2 * 8
    remaining = max(0., max_memory - matrix_bytes / 1e6)
    return remaining * (5 * nao * 8) / point_bytes


def _stretch_ao_molecule(mol, beta: float):
    if mol.cart:
        raise ValueError("ML26 Rung3.5 features do not support Cartesian AOs")
    for shell in range(mol.nbas):
        if mol.bas_nctr(shell) > 1:
            raise ValueError(
                "ML26 Rung3.5 features require at most one contraction per shell"
            )

    # Rebuilding can reorder element-specific data after a checkpoint load.
    # Preserve the original shell offsets and own the buffer we modify.
    stretched = mol.copy()
    stretched._env = mol._env.copy()
    original_env = mol._env.copy()
    for shell in range(stretched.nbas):
        angular_momentum = stretched._bas[shell, gto.ANG_OF]
        nprim = stretched._bas[shell, gto.NPRIM_OF]
        exponent_start = stretched._bas[shell, gto.PTR_EXP]
        coefficient_start = stretched._bas[shell, gto.PTR_COEFF]
        for primitive in range(nprim):
            exponent = original_env[exponent_start + primitive]
            coefficient = original_env[coefficient_start + primitive]
            denominator = exponent + beta
            stretched._env[exponent_start + primitive] = exponent * beta / denominator
            stretched._env[coefficient_start + primitive] = (
                coefficient
                * (2.0 * math.pi * beta) ** 0.75
                / denominator**1.5
                * (beta / denominator) ** angular_momentum
            )
    return stretched


def _nga_energy(rho: np.ndarray, beta: float) -> np.ndarray:
    a01 = (4.0 * math.pi / 3.0) ** (2.0 / 3.0)
    a11 = 4.869
    cl = -(3.0 / 4.0) * (6.0 / math.pi) ** (1.0 / 3.0)
    y2_factor = beta**-1 * (4.0 * math.pi / 3.0) ** (2.0 / 3.0)

    density = np.maximum(rho[:, 0], _R35_DENSITY_FLOOR)
    gradient_squared = np.maximum(np.sum(rho[:, 1:4] ** 2, axis=1), 1e-12)
    x32 = gradient_squared**0.75 / density**2
    y2 = y2_factor * density ** (2.0 / 3.0)
    numerator = a01 * y2 + a11 * x32 * y2
    denominator = np.full_like(numerator, 1e-22)
    for y_power in range(3):
        for x_power in range(3):
            denominator += (
                _NGA_COEFFICIENTS[y_power][x_power]
                * x32**x_power
                * y2**y_power
            )
    return numerator / denominator * cl * density ** (4.0 / 3.0)


def _one_minus_elf(rho: np.ndarray, factor: float) -> np.ndarray:
    ctl = 0.3 * (6.0 * math.pi**2) ** (2.0 / 3.0)
    density = np.maximum(rho[:, 0], _ELF_DENSITY_FLOOR)
    tau = np.maximum(rho[:, 5], 1e-10)
    gradient_squared = np.sum(rho[:, 1:4] ** 2, axis=1)
    tau_weizsaecker = gradient_squared / (8.0 * density)
    tau_lda = ctl * density ** (5.0 / 3.0)
    elf = 1.0 / (1.0 + ((tau - tau_weizsaecker) / tau_lda) ** 2)
    return 1.0 - factor * elf


def _r35_values(rho: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return pointwise ``(local_hybrid_by_spin, b05)`` values."""
    density = np.maximum(rho[:, 0], _R35_DENSITY_FLOOR)
    eta = np.maximum(np.abs(rho[:, 6]), 1e-10)
    e35 = -(density ** (2.0 / 3.0)) * eta ** (4.0 / 3.0)
    enga = _nga_energy(rho, beta)
    enga_for_normalization = np.minimum(enga, -1e-10)
    n35 = (e35 - 2e-6) / (enga_for_normalization - 1e-6)
    fn35 = 0.5 * (1.0 - erf(5.0 * (n35 - _NMAX)))

    ymax = (256.0 / 3.0) ** (1.0 / 3.0)
    yfactor = beta**-0.5 * (4.0 * math.pi / 3.0) ** (1.0 / 3.0)
    sd = 0.5 * (1.0 - erf(yfactor * density ** (1.0 / 3.0) - ymax))

    ra, rb = density
    eb1 = e35[0] * rb / ra + e35[1] * ra / rb
    eb05 = 0.5 * fn35[0] * fn35[1] * eb1 * sd[0] * sd[1]

    omelf = _one_minus_elf(rho, 1.0)
    om2elf = _one_minus_elf(rho, 2.0)
    efit0 = (enga - e35) * sd
    local_hybrid = efit0 * sum(
        coefficient * omelf**power
        for power, coefficient in enumerate(_M11PO_C)
    )
    b05_factor = np.full_like(eb05, _M11PO_D[0])
    for power, coefficient in enumerate(_M11PO_D[1:], start=1):
        b05_factor += coefficient * (om2elf[0] ** power + om2elf[1] ** power)
    return local_hybrid, eb05 * b05_factor


def _r35_values_and_derivatives(
    rho: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Rung3.5 values and analytic derivatives.

    Derivative slots are ``(n, grad_x, grad_y, grad_z, tau, eta)``.  Values
    clipped by the existing regularizers have a zero derivative on the
    clipped branch.
    """
    rho = np.asarray(rho)
    if rho.ndim != 3 or rho.shape[:2] != (2, 7):
        raise ValueError(f"Expected Rung3.5 rho shape (2, 7, ngrid), got {rho.shape}")
    complex_step = np.iscomplexobj(rho)

    nraw = rho[:, 0]
    grad = rho[:, 1:4]
    tauraw = rho[:, 5]
    etaraw = rho[:, 6]
    n_active = np.real(nraw) > _R35_DENSITY_FLOOR
    n = (
        np.where(n_active, nraw, _R35_DENSITY_FLOOR)
        if complex_step
        else np.maximum(nraw, _R35_DENSITY_FLOOR)
    )
    eta_sign = np.sign(np.real(etaraw))
    eta_active = np.abs(np.real(etaraw)) > 1e-10
    eta = (
        np.where(eta_active, eta_sign * etaraw, 1e-10)
        if complex_step
        else np.maximum(np.abs(etaraw), 1e-10)
    )
    ngrid = n.shape[1]

    e35 = -(n ** (2.0 / 3.0)) * eta ** (4.0 / 3.0)
    de35 = np.zeros((2, 6, ngrid), dtype=rho.dtype)
    de35[:, 0] = (
        -(2.0 / 3.0) * n ** (-1.0 / 3.0) * eta ** (4.0 / 3.0)
        * n_active
    )
    de35[:, 5] = (
        -(4.0 / 3.0) * n ** (2.0 / 3.0) * eta ** (1.0 / 3.0)
        * eta_sign
        * eta_active
    )

    p_raw = np.sum(grad * grad, axis=1)
    p_active = np.real(p_raw) > 1e-12
    p = (
        np.where(p_active, p_raw, 1e-12)
        if complex_step
        else np.maximum(p_raw, 1e-12)
    )
    x = p**0.75 / n**2
    y_factor = beta**-1 * (4.0 * math.pi / 3.0) ** (2.0 / 3.0)
    y = y_factor * n ** (2.0 / 3.0)
    dx = np.zeros_like(de35)
    dx[:, 0] = -2.0 * x / n * n_active
    dx[:, 1:4] = (
        1.5 * x[:, None, :] / p[:, None, :]
        * grad
        * p_active[:, None, :]
    )
    dy = np.zeros_like(de35)
    dy[:, 0] = (2.0 / 3.0) * y / n * n_active

    a01 = (4.0 * math.pi / 3.0) ** (2.0 / 3.0)
    a11 = 4.869
    numerator = y * (a01 + a11 * x)
    denominator = np.full_like(numerator, 1e-22)
    denominator_x = np.zeros_like(numerator)
    denominator_y = np.zeros_like(numerator)
    for y_power in range(3):
        for x_power in range(3):
            coefficient = _NGA_COEFFICIENTS[y_power][x_power]
            denominator += coefficient * x**x_power * y**y_power
            if x_power:
                denominator_x += (
                    coefficient * x_power * x ** (x_power - 1) * y**y_power
                )
            if y_power:
                denominator_y += (
                    coefficient * y_power * x**x_power * y ** (y_power - 1)
                )
    ratio = numerator / denominator
    ratio_x = (
        a11 * y * denominator - numerator * denominator_x
    ) / denominator**2
    ratio_y = (
        (a01 + a11 * x) * denominator - numerator * denominator_y
    ) / denominator**2
    cl = -(3.0 / 4.0) * (6.0 / math.pi) ** (1.0 / 3.0)
    n43 = n ** (4.0 / 3.0)
    enga = cl * n43 * ratio
    denga = cl * n43[:, None, :] * (
        ratio_x[:, None, :] * dx + ratio_y[:, None, :] * dy
    )
    denga[:, 0] += (
        cl * (4.0 / 3.0) * n ** (1.0 / 3.0) * ratio * n_active
    )

    enga_active = np.real(enga) < -1e-10
    enga_norm = (
        np.where(enga_active, enga, -1e-10)
        if complex_step
        else np.minimum(enga, -1e-10)
    )
    denga_norm = denga * enga_active[:, None, :]
    numerator35 = e35 - 2e-6
    denominator35 = enga_norm - 1e-6
    n35 = numerator35 / denominator35
    dn35 = (
        de35 * denominator35[:, None, :]
        - numerator35[:, None, :] * denga_norm
    ) / denominator35[:, None, :] ** 2
    fn35 = 0.5 * (1.0 - erf(5.0 * (n35 - _NMAX)))
    dfn35 = (
        -5.0
        / math.sqrt(math.pi)
        * np.exp(-25.0 * (n35 - _NMAX) ** 2)[:, None, :]
        * dn35
    )

    ymax = (256.0 / 3.0) ** (1.0 / 3.0)
    sd_factor = beta**-0.5 * (4.0 * math.pi / 3.0) ** (1.0 / 3.0)
    sd_arg = sd_factor * n ** (1.0 / 3.0) - ymax
    sd = 0.5 * (1.0 - erf(sd_arg))
    dsd = np.zeros_like(de35)
    dsd[:, 0] = (
        -np.exp(-(sd_arg**2))
        / math.sqrt(math.pi)
        * (sd_factor / 3.0)
        * n ** (-2.0 / 3.0)
        * n_active
    )

    def one_minus_elf(factor):
        ctl = 0.3 * (6.0 * math.pi**2) ** (2.0 / 3.0)
        elf_n_active = np.real(nraw) > _ELF_DENSITY_FLOOR
        elf_n = np.where(elf_n_active, nraw, _ELF_DENSITY_FLOOR)
        tau_active = np.real(tauraw) > 1e-10
        tau = (
            np.where(tau_active, tauraw, 1e-10)
            if complex_step
            else np.maximum(tauraw, 1e-10)
        )
        a = tau - p_raw / (8.0 * elf_n)
        q = a / (ctl * elf_n ** (5.0 / 3.0))
        dq = np.zeros_like(de35)
        dq[:, 0] = (
            p_raw / (8.0 * elf_n**2) * elf_n_active
            - a * (5.0 / 3.0) / elf_n * elf_n_active
        ) / (ctl * elf_n ** (5.0 / 3.0))
        dq[:, 1:4] = (
            -grad / (4.0 * elf_n[:, None, :])
            / (ctl * elf_n[:, None, :] ** (5.0 / 3.0))
        )
        dq[:, 4] = tau_active / (ctl * elf_n ** (5.0 / 3.0))
        elf = 1.0 / (1.0 + q * q)
        value = 1.0 - factor * elf
        derivative = (
            2.0 * factor * q[:, None, :] * elf[:, None, :] ** 2 * dq
        )
        return value, derivative

    omelf, domelf = one_minus_elf(1.0)
    om2elf, dom2elf = one_minus_elf(2.0)

    efit = (enga - e35) * sd
    defit = (denga - de35) * sd[:, None, :] + (
        enga - e35
    )[:, None, :] * dsd
    local_factor = np.zeros_like(efit)
    dlocal_factor = np.zeros_like(de35)
    for power, coefficient in enumerate(_M11PO_C):
        local_factor += coefficient * omelf**power
        if power:
            dlocal_factor += (
                coefficient
                * power
                * omelf[:, None, :] ** (power - 1)
                * domelf
            )
    local_hybrid = efit * local_factor
    dlocal_hybrid = (
        defit * local_factor[:, None, :]
        + efit[:, None, :] * dlocal_factor
    )

    na, nb = n
    ea, eb = e35
    eb1 = ea * nb / na + eb * na / nb
    deb1 = np.zeros_like(de35)
    deb1[0] = nb[None, :] / na[None, :] * de35[0]
    deb1[1] = na[None, :] / nb[None, :] * de35[1]
    deb1[0, 0] += (
        -ea * nb / na**2 + eb / nb
    ) * n_active[0]
    deb1[1, 0] += (
        ea / na - eb * na / nb**2
    ) * n_active[1]

    b05_factor = np.full(
        ngrid, _M11PO_D[0], dtype=rho.dtype
    )
    db05_factor = np.zeros_like(de35)
    for power, coefficient in enumerate(_M11PO_D[1:], start=1):
        b05_factor += coefficient * (
            om2elf[0] ** power + om2elf[1] ** power
        )
        db05_factor += (
            coefficient
            * power
            * om2elf[:, None, :] ** (power - 1)
            * dom2elf
        )

    b05 = (
        0.5
        * fn35[0]
        * fn35[1]
        * eb1
        * sd[0]
        * sd[1]
        * b05_factor
    )
    db05 = np.zeros_like(de35)
    db05[0] = 0.5 * (
        dfn35[0] * fn35[1] * eb1 * sd[0] * sd[1] * b05_factor
        + fn35[0] * fn35[1] * deb1[0] * sd[0] * sd[1] * b05_factor
        + fn35[0] * fn35[1] * eb1 * dsd[0] * sd[1] * b05_factor
        + fn35[0] * fn35[1] * eb1 * sd[0] * sd[1] * db05_factor[0]
    )
    db05[1] = 0.5 * (
        fn35[0] * dfn35[1] * eb1 * sd[0] * sd[1] * b05_factor
        + fn35[0] * fn35[1] * deb1[1] * sd[0] * sd[1] * b05_factor
        + fn35[0] * fn35[1] * eb1 * sd[0] * dsd[1] * b05_factor
        + fn35[0] * fn35[1] * eb1 * sd[0] * sd[1] * db05_factor[1]
    )
    return local_hybrid, b05, dlocal_hybrid, db05


def _r35_hessian_direction(
    rho: np.ndarray, direction: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return directional derivatives of the two Rung3.5 gradients.

    The native analytic kernel evaluates the Hessian-vector product without
    perturbing the density. Response calculations reuse its preparation and
    evaluate all trial directions in one batch.
    """
    local, b05 = R35Block(rho, deriv=True).hessian_direction(
        rho, np.asarray(direction)[None], beta)
    return local[0], b05[0]


def _r35_rho(
    semilocal_rho: np.ndarray, eta: np.ndarray, *, out=None
) -> np.ndarray:
    shape = (2, 7, semilocal_rho.shape[-1])
    if out is None or out.shape != shape:
        rho = np.empty(shape, dtype=np.float64)
    else:
        rho = out
    rho[:, :4] = semilocal_rho[:, :4]
    rho[:, 4] = 0.0
    rho[:, 5] = semilocal_rho[:, 4]
    rho[:, 6] = eta
    rho[:, 0] = np.maximum(rho[:, 0], 1e-12)
    rho[:, 5] = np.maximum(rho[:, 5], 1e-12)
    return rho


def _r35_ao_dm(
    mol, ao: np.ndarray, dm: np.ndarray, mask, ao_loc=None
) -> np.ndarray:
    if ao_loc is None:
        ao_loc = mol.ao_loc_nr()
    return numint._dot_ao_dm(
        mol,
        ao,
        dm,
        mask,
        (0, mol.nbas),
        ao_loc,
    )


def _mixed_ao_screen(stretched_mol, coords, original_mask, cutoff):
    """Conservative bins for both bases in a primary/stretched AO product.

    A primary-basis zero does not imply a stretched-basis zero. In particular,
    reusing the primary mask makes results depend on block_loop's choice to
    retain or discard that mask. No mask is needed for its dense path.
    """
    if original_mask is None:
        return None
    stretched_mask = numint.make_mask(stretched_mol, coords, cutoff=cutoff)
    return np.maximum(original_mask[:len(stretched_mask)], stretched_mask)


def _eta35_from_ao_dm(
    stretched_ao: np.ndarray, ao_dm: np.ndarray
) -> np.ndarray:
    return np.asarray(numint._contract_rho(stretched_ao, ao_dm), dtype=np.float64)


def _eta35(
    mol, ao: np.ndarray, stretched_ao: np.ndarray, dm: np.ndarray, mask
) -> np.ndarray:
    """Evaluate eta from atomic orbitals, stretched orbitals, and a density matrix."""
    return _eta35_from_ao_dm(
        stretched_ao, _r35_ao_dm(mol, ao[0], dm, mask)
    )


def _collect_total_gga_density(
    ni,
    mol,
    grids,
    dm_total,
    *,
    hermi,
    max_memory,
) -> np.ndarray:
    nao = mol.nao_nr()
    rho = np.empty((4, len(grids.weights)), dtype=np.float64)
    make_rho = ni._gen_rho_evaluator(
        mol, dm_total, hermi, False, grids
    )[0]
    offset = 0
    for ao, mask, weight, _ in ni.block_loop(
        mol, grids, nao, 1, max_memory=max_memory
    ):
        stop = offset + weight.size
        rho[:, offset:stop] = make_rho(0, ao, mask, "GGA")
        offset = stop
    return rho


def _contract_vv10_potential(
    ni,
    mol,
    grids,
    vv10_vxc,
    *,
    max_memory,
) -> np.ndarray:
    nao = mol.nao_nr()
    ao_loc = mol.ao_loc_nr()
    cutoff = grids.cutoff * 1e2
    nbins = numint.NBINS * 2 - int(
        numint.NBINS * np.log(cutoff) / np.log(grids.cutoff)
    )
    pair_mask = mol.get_overlap_cond() < -np.log(ni.cutoff)
    vmat = np.zeros((nao, nao), dtype=np.float64)
    aow = None
    offset = 0
    for ao, mask, weight, _ in ni.block_loop(
        mol, grids, nao, 1, max_memory=max_memory
    ):
        stop = offset + weight.size
        weighted = np.array(
            vv10_vxc[:, offset:stop] * weight, copy=True
        )
        weighted[0] *= 0.5
        aow = numint._scale_ao_sparse(
            ao[:4], weighted[:4], mask, ao_loc, out=aow
        )
        _dot_ao_ao_sparse(
            ao[0],
            aow,
            None,
            nbins,
            mask,
            pair_mask,
            ao_loc,
            hermi=0,
            out=vmat,
        )
        offset = stop
    return lib.hermi_sum(vmat)


def _vv10_energy(rho: np.ndarray, coords: np.ndarray, weights: np.ndarray) -> float:
    """Evaluate only the PySCF VV10 nonlocal energy on a total density."""
    energy = 0.0
    vv10_numint = numint.NumInt()
    for parameters, factor in vv10_numint.nlc_coeff("VV10"):
        exc, _ = numint._vv10nlc(
            rho,
            coords,
            rho,
            weights,
            coords,
            parameters,
        )
        energy += factor * np.dot(rho[0] * weights, exc)
    return float(energy)


def _vv10_energy_and_potential(
    rho: np.ndarray, coords: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    """Evaluate VV10 once and return its energy and transformed GGA potential."""
    energy = 0.0
    vxc = np.zeros((2, rho.shape[1]), dtype=np.float64)
    vv10_numint = numint.NumInt()
    for parameters, factor in vv10_numint.nlc_coeff("VV10"):
        exc, raw_vxc = numint._vv10nlc(
            rho,
            coords,
            rho,
            weights,
            coords,
            parameters,
        )
        energy += factor * np.dot(rho[0] * weights, exc)
        vxc += factor * raw_vxc
    return float(energy), np.asarray(
        xc_deriv.transform_vxc(rho, vxc, "GGA", spin=0),
        dtype=np.float64,
    )


def _hf_exchange_energy(mol, dm, *, spin: int, method=None) -> float:
    """Return the Hartree-Fock exchange energy used as ML26's final feature."""
    if method is None:
        method = scf.UHF(mol) if spin else scf.RHF(mol)

    if spin == 0:
        dm = np.asarray(dm, dtype=np.float64)
        vk = np.asarray(method.get_k(mol, dm, hermi=1), dtype=np.float64)
        return float(-0.25 * np.einsum("ij,ji->", dm, vk, optimize=True))

    dma, dmb = numint._format_uks_dm(dm)
    spin_dm = np.asarray((dma, dmb), dtype=np.float64)
    vk = np.asarray(method.get_k(mol, spin_dm, hermi=1), dtype=np.float64)
    return float(
        -0.5
        * (
            np.einsum("ij,ji->", spin_dm[0], vk[0], optimize=True)
            + np.einsum("ij,ji->", spin_dm[1], vk[1], optimize=True)
        )
    )


def _density_orbitals(dm):
    values, vectors = np.linalg.eigh(
        0.5 * (np.asarray(dm, dtype=np.float64) + np.asarray(dm).T)
    )
    values[np.abs(values) < 1e-13] = 0.0
    return vectors, values


def _vv10_response(
    mol,
    nlcgrids,
    dm0,
    dms,
    *,
    mo_coeff,
    mo_occ,
    max_memory,
):
    from pyscf.hessian.rks import get_vnlc_resp

    if mo_coeff is None or mo_occ is None:
        dm0_arr = np.asarray(dm0)
        if dm0_arr.ndim == 2:
            mo_coeff, mo_occ = _density_orbitals(dm0_arr)
        else:
            pairs = tuple(_density_orbitals(dm0_arr[s]) for s in range(2))
            mo_coeff = tuple(pair[0] for pair in pairs)
            mo_occ = tuple(pair[1] for pair in pairs)
    proxy = SimpleNamespace(
        nlcgrids=nlcgrids,
        _numint=numint.NumInt(),
        xc="VV10",
        nlc="VV10",
    )
    return np.asarray(
        get_vnlc_resp(
            proxy,
            mol,
            mo_coeff,
            mo_occ,
            np.asarray(dms, dtype=np.float64),
            max_memory,
        ),
        dtype=np.float64,
    )


class ML26FeatureEvaluator:
    feature_set = "ml26"
    feature_version = _MODEL_INFO["feature_version"]
    requires_nlc_grid = True

    def _make_orbital_response(self, method, occupied, virtual, *, singlet, max_memory):
        from ._ml26_orbital import ML26OrbitalResponse
        try:
            return ML26OrbitalResponse(self, method, occupied, virtual,
                                      singlet=singlet, max_memory=max_memory)
        except MemoryError:
            # Both a budget rejection and a failed allocation use the same
            # complete AO response chain through the caller's fallback.
            return None

    def _prepare_r35(self, rho, *, deriv):
        if not self._native_r35:
            return None
        return R35Block(rho, deriv=deriv)

    def _evaluate_r35(self, rho, beta, *, deriv=True, prepared=None):
        if self._native_r35 and not np.iscomplexobj(rho):
            if prepared is None:
                prepared = self._prepare_r35(rho, deriv=deriv)
            return prepared.evaluate(rho, beta)
        evaluate = _r35_values_and_derivatives if deriv else _r35_values
        return evaluate(rho, beta)

    def _evaluate_vv10(self, rho, coords, weights, *, deriv, max_memory):
        if self._native_vv10:
            from .._native_ml26 import vv10
            energy, potential, stats = vv10(rho, coords, weights, deriv=deriv, max_memory=max_memory)
            self._last_vv10_stats = stats
            return (energy, potential) if deriv else energy
        self._last_vv10_stats = {}
        return (_vv10_energy_and_potential if deriv else _vv10_energy)(rho, coords, weights)

    def _apply_vv10_response(self, cache, mol, grids, dm0, trials, max_memory):
        prepared = cache.get("vv10_response")
        if prepared is not None:
            result = prepared.apply(trials)
            self._last_vv10_response_stats = dict(prepared.stats)
            return result
        return _vv10_response(mol, grids, dm0, trials, mo_coeff=cache["mo_coeff"],
                              mo_occ=cache["mo_occ"], max_memory=max_memory)

    def __init__(self):
        self._semilocal = IFXCEvaluator("ml26")
        # Production-validated defaults; private switches support benchmark ablations.
        self._compact_spin_replay = True
        # Controls values/first derivatives only; HVPs are always analytic native.
        self._native_r35 = True
        self._native_vv10 = True
        self._cache_vv10_response = True
        self._cache_semilocal_response = True
        self._stretched_cache_key = None
        self._stretched_molecules = None
        self._stretched_pair_masks = None
        self.last_timing = None
        self._labels = _MODEL_INFO["feature_names"]
        self._local_to_model = _MODEL_INFO["local_to_model"]
        self.info = FeatureSetInfo(
            key=self.feature_set,
            name="ML26 composite integral features",
            nfeatures=len(self._labels),
            max_deriv_order=0,
            xctype="MGGA",
            labels=self._labels,
        )

    @property
    def nfeatures(self) -> int:
        return self.info.nfeatures

    def feature_labels(self) -> tuple[str, ...]:
        return self._labels

    def new_evaluator(self):
        return type(self)()

    def close(self):
        self._semilocal.close()

    @staticmethod
    def _geometry_key(mol):
        from ..numint import IntegralFeatureNumInt
        return IntegralFeatureNumInt._mol_identity(mol)

    def _stretched_data(self, mol, cutoff):
        key = (self._geometry_key(mol), float(cutoff))
        if key != self._stretched_cache_key:
            stretched = tuple(
                _stretch_ao_molecule(mol, beta) for beta in _BETAS
            )
            threshold = -math.log(float(cutoff))
            original_cond = mol.get_overlap_cond()
            pair_masks = tuple(
                np.logical_or(
                    original_cond < threshold,
                    stretched_mol.get_overlap_cond() < threshold,
                )
                for stretched_mol in stretched
            )
            self._stretched_cache_key = key
            self._stretched_molecules = stretched
            self._stretched_pair_masks = pair_masks
        return self._stretched_molecules, self._stretched_pair_masks

    def _uses_fused_nlc_grid(self, grids, nlcgrids):
        return grids_are_equivalent(grids, nlcgrids)

    def _semilocal_coefficients(self, coefficients):
        coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        if coefficients.size != 79:
            raise ValueError(
                f"ML26 composite potential expects 79 coefficients, got {coefficients.size}"
            )
        return coefficients[self._local_to_model]

    @staticmethod
    def _unsupported(*args, **kwargs):
        raise NotImplementedError(
            "ML26 public feature derivatives are unavailable; its analytic "
            "first derivatives are private to ground-state RIF/UIF SCF"
        )

    eval_integral_features = _unsupported
    eval_local_values = _unsupported
    eval_weighted_first_derivatives = _unsupported
    eval_weighted_first_derivatives_batch = _unsupported
    eval_feature_directional_derivative = _unsupported
    eval_weighted_second_derivative_response = _unsupported
    eval_response_batch = _unsupported

    def _primary_response(
        self,
        ni,
        mol,
        grids,
        dm0,
        dms,
        *,
        spin: int,
        coefficients,
        hermi,
        max_memory,
        semilocal_cache=None,
    ):
        """Contract semilocal and Rung3.5 response and feature directions."""
        coefficients = np.asarray(
            coefficients, dtype=np.float64
        ).reshape(-1)
        semilocal_coefficients = self._semilocal_coefficients(
            coefficients
        )
        nao = mol.nao_nr()
        ao_loc = mol.ao_loc_nr()
        cutoff = grids.cutoff * 1e2
        nbins = numint.NBINS * 2 - int(
            numint.NBINS * np.log(cutoff) / np.log(grids.cutoff)
        )
        pair_mask = mol.get_overlap_cond() < -np.log(ni.cutoff)
        stretched_molecules, stretched_pair_masks = self._stretched_data(
            mol, ni.cutoff
        )

        if spin == 0:
            dm0 = np.asarray(dm0, dtype=np.float64)
            trial_dms = np.asarray(dms, dtype=np.float64)
            if trial_dms.ndim == 2:
                trial_dms = trial_dms[None]
            ntrial = trial_dms.shape[0]
            make_rho0 = ni._gen_rho_evaluator(
                mol, dm0, 1, False, grids
            )[0]
            make_rho1 = ni._gen_rho_evaluator(
                mol, trial_dms, hermi, False, grids
            )[0]
            vmat = np.zeros((ntrial, nao, nao), dtype=np.float64)
            vtau = np.zeros_like(vmat)
        else:
            dm0 = np.asarray(dm0, dtype=np.float64)
            trial_dms = np.asarray(dms, dtype=np.float64)
            if trial_dms.ndim == 3:
                trial_dms = trial_dms[:, None]
            ntrial = trial_dms.shape[1]
            make_rhoa0 = ni._gen_rho_evaluator(
                mol, dm0[0], 1, False, grids
            )[0]
            make_rhob0 = ni._gen_rho_evaluator(
                mol, dm0[1], 1, False, grids
            )[0]
            make_rhoa1 = ni._gen_rho_evaluator(
                mol, trial_dms[0], hermi, False, grids
            )[0]
            make_rhob1 = ni._gen_rho_evaluator(
                mol, trial_dms[1], hermi, False, grids
            )[0]
            vmat = np.zeros((2, ntrial, nao, nao), dtype=np.float64)
            vtau = np.zeros_like(vmat)
        dfeatures = np.zeros((ntrial, 79), dtype=np.float64)
        aow = None

        offset = 0

        def semilocal_response(rho, trials, weight):
            if semilocal_cache is not None:
                return semilocal_cache.apply(offset, rho, trials, weight)
            return self._semilocal.eval_response_batch(
                rho, trials, weight, semilocal_coefficients, spin=spin)

        block_memory = max_memory
        if semilocal_cache is not None:
            block_memory -= semilocal_cache.reserved_bytes / 1e6
        block_memory = _primary_block_memory(
            block_memory, nao, spin + 1, ntrial, response=True)
        for ao, mask, weight, coords in ni.block_loop(
            mol, grids, nao, 1, max_memory=block_memory
        ):
            ngrid = weight.size
            if spin == 0:
                rho0 = make_rho0(0, ao, mask, "MGGA")
                rho1 = np.asarray(
                    [
                        make_rho1(index, ao, mask, "MGGA")
                        for index in range(ntrial)
                    ]
                )
                wv_batch, semilocal_dfeatures = (
                    semilocal_response(
                        rho0,
                        rho1,
                        weight,
                    )
                )
                spin_rho0 = np.asarray((0.5 * rho0, 0.5 * rho0))
                spin_rho1 = np.repeat(
                    (0.5 * rho1)[:, None], 2, axis=1
                )
                ao_dm0 = _r35_ao_dm(
                    mol, ao[0], dm0, mask, ao_loc
                )
                ao_dm1 = np.asarray(
                    [
                        _r35_ao_dm(
                            mol, ao[0], trial_dms[index], mask, ao_loc
                        )
                        for index in range(ntrial)
                    ]
                )
            else:
                rho_a0 = make_rhoa0(0, ao, mask, "MGGA")
                rho_b0 = make_rhob0(0, ao, mask, "MGGA")
                rho_a1 = np.asarray(
                    [
                        make_rhoa1(index, ao, mask, "MGGA")
                        for index in range(ntrial)
                    ]
                )
                rho_b1 = np.asarray(
                    [
                        make_rhob1(index, ao, mask, "MGGA")
                        for index in range(ntrial)
                    ]
                )
                wv_batch, semilocal_dfeatures = (
                    semilocal_response(
                        (rho_a0, rho_b0),
                        (rho_a1, rho_b1),
                        weight,
                    )
                )
                wv_batch = np.moveaxis(wv_batch, 1, 0)
                spin_rho0 = np.asarray((rho_a0, rho_b0))
                spin_rho1 = np.stack((rho_a1, rho_b1), axis=1)
                ao_dm0 = np.asarray(
                    (
                        _r35_ao_dm(
                            mol, ao[0], dm0[0], mask, ao_loc
                        ),
                        _r35_ao_dm(
                            mol, ao[0], dm0[1], mask, ao_loc
                        ),
                    )
                )
                ao_dm1 = np.asarray(
                    [
                        [
                            _r35_ao_dm(
                                mol,
                                ao[0],
                                trial_dms[spin_index, index],
                                mask,
                                ao_loc,
                            )
                            for index in range(ntrial)
                        ]
                        for spin_index in range(2)
                    ]
                )
            dfeatures[:, self._local_to_model] += semilocal_dfeatures

            eta0 = np.zeros((2, ngrid), dtype=np.float64)
            r35_rho0 = _r35_rho(spin_rho0, eta0)
            prepared_r35 = self._prepare_r35(r35_rho0, deriv=True)
            response_r35 = prepared_r35
            if response_r35 is None:
                response_r35 = R35Block(r35_rho0, deriv=True)
            for beta_index, (
                beta,
                stretched_mol,
                stretched_pair_mask,
            ) in enumerate(
                zip(_BETAS, stretched_molecules, stretched_pair_masks)
            ):
                mixed_mask = _mixed_ao_screen(stretched_mol, coords, mask, grids.cutoff)
                stretched_ao = ni.eval_ao(
                    stretched_mol,
                    coords,
                    deriv=0,
                    non0tab=mixed_mask,
                    cutoff=grids.cutoff,
                )
                if spin == 0:
                    eta0_total = _eta35_from_ao_dm(
                        stretched_ao, ao_dm0
                    )
                    eta0[:] = 0.5 * eta0_total
                    eta1_total = np.asarray(
                        [
                            _eta35_from_ao_dm(
                                stretched_ao, ao_dm1[index]
                            )
                            for index in range(ntrial)
                        ]
                    )
                    eta1 = np.repeat(
                        (0.5 * eta1_total)[:, None], 2, axis=1
                    )
                else:
                    eta0[0] = _eta35_from_ao_dm(
                        stretched_ao, ao_dm0[0]
                    )
                    eta0[1] = _eta35_from_ao_dm(
                        stretched_ao, ao_dm0[1]
                    )
                    eta1 = np.empty(
                        (ntrial, 2, ngrid), dtype=np.float64
                    )
                    for spin_index in range(2):
                        for index in range(ntrial):
                            eta1[index, spin_index] = (
                                _eta35_from_ao_dm(
                                    stretched_ao,
                                    ao_dm1[spin_index, index],
                                )
                            )
                r35_rho0[:, 6] = eta0
                _, _, dlocal, db05 = self._evaluate_r35(
                    r35_rho0, beta, prepared=prepared_r35
                )
                r35_direction = np.zeros(
                    (ntrial, 2, 7, ngrid), dtype=np.float64
                )
                r35_direction[:, :, :4] = spin_rho1[:, :, :4]
                r35_direction[:, :, 5] = spin_rho1[:, :, 4]
                r35_direction[:, :, 6] = eta1
                compact_direction = r35_direction[
                    :, :, (0, 1, 2, 3, 5, 6)
                ]
                local_index, b05_index = _R35_SLOTS[beta_index]
                dfeatures[:, local_index] += np.einsum(
                    "sxg,tsxg,g->t",
                    dlocal,
                    compact_direction,
                    weight,
                    optimize=True,
                )
                dfeatures[:, b05_index] += np.einsum(
                    "sxg,tsxg,g->t",
                    db05,
                    compact_direction,
                    weight,
                    optimize=True,
                )

                dlocal_batch, db05_batch = response_r35.hessian_direction(
                    r35_rho0, r35_direction, beta)
                for index in range(ntrial):
                    direction = r35_direction[index]
                    amplitude = float(np.max(np.abs(direction)))
                    if amplitude == 0.0:
                        continue
                    response_derivative = (
                        coefficients[local_index]
                        * dlocal_batch[index]
                        + coefficients[b05_index]
                        * db05_batch[index]
                    )
                    if spin == 0:
                        response_derivative = 0.5 * (
                            response_derivative[0]
                            + response_derivative[1]
                        )
                        wv_batch[index] += (
                            weight[None]
                            * response_derivative[:5]
                        )
                        eta_weight = (
                            0.5
                            * weight
                            * response_derivative[5]
                        )
                        aow = numint._scale_ao_sparse(
                            ao[0], eta_weight, mixed_mask, ao_loc, out=aow
                        )
                        _dot_ao_ao_sparse(
                            stretched_ao,
                            aow,
                            None,
                            nbins,
                            mixed_mask,
                            stretched_pair_mask,
                            ao_loc,
                            hermi=0,
                            out=vmat[index],
                        )
                    else:
                        wv_batch[:, index] += (
                            weight[None, None]
                            * response_derivative[:, :5]
                        )
                        for spin_index in range(2):
                            eta_weight = (
                                0.5
                                * weight
                                * response_derivative[spin_index, 5]
                            )
                            aow = numint._scale_ao_sparse(
                                ao[0],
                                eta_weight,
                                mixed_mask,
                                ao_loc,
                                out=aow,
                            )
                            _dot_ao_ao_sparse(
                                stretched_ao,
                                aow,
                                None,
                                nbins,
                                mixed_mask,
                                stretched_pair_mask,
                                ao_loc,
                                hermi=0,
                                out=vmat[spin_index, index],
                            )

            if spin == 0:
                for index in range(ntrial):
                    weighted = wv_batch[index]
                    weighted[0] *= 0.5
                    weighted[4] *= 0.5
                    aow = numint._scale_ao_sparse(
                        ao[:4], weighted[:4], mask, ao_loc, out=aow
                    )
                    _dot_ao_ao_sparse(
                        ao[0],
                        aow,
                        None,
                        nbins,
                        mask,
                        pair_mask,
                        ao_loc,
                        hermi=0,
                        out=vmat[index],
                    )
                    _tau_dot_sparse(
                        ao,
                        ao,
                        weighted[4],
                        nbins,
                        mask,
                        pair_mask,
                        ao_loc,
                        out=vtau[index],
                    )
            else:
                for spin_index in range(2):
                    for index in range(ntrial):
                        weighted = wv_batch[spin_index, index]
                        weighted[0] *= 0.5
                        weighted[4] *= 0.5
                        aow = numint._scale_ao_sparse(
                            ao[:4],
                            weighted[:4],
                            mask,
                            ao_loc,
                            out=aow,
                        )
                        _dot_ao_ao_sparse(
                            ao[0],
                            aow,
                            None,
                            nbins,
                            mask,
                            pair_mask,
                            ao_loc,
                            hermi=0,
                            out=vmat[spin_index, index],
                        )
                        _tau_dot_sparse(
                            ao,
                            ao,
                            weighted[4],
                            nbins,
                            mask,
                            pair_mask,
                            ao_loc,
                            out=vtau[spin_index, index],
                        )
            offset += ngrid
        if spin == 0:
            vmat = lib.hermi_sum(vmat, axes=(0, 2, 1)) + vtau
        else:
            vmat = lib.hermi_sum(
                vmat.reshape(-1, nao, nao), axes=(0, 2, 1)
            ).reshape(2, ntrial, nao, nao)
            vmat += vtau
        return vmat, dfeatures

    def build_response_cache(
        self,
        method,
        dm0,
        *,
        grids,
        nlcgrids,
        spin: int,
        mo_coeff,
        mo_occ,
        max_memory,
    ):
        ni = method._numint
        mol = method.mol
        reference = ni._matching_reference_state(
            mol, grids, dm0, spin=spin, nlcgrids=nlcgrids
        )
        if reference is None:
            features, _ = ni.integrate_features(
                mol,
                grids,
                dm0,
                spin=spin,
                max_memory=max_memory,
                method=method,
                nlcgrids=nlcgrids,
            )
        else:
            features = reference.features
        if reference is not None and reference.mixer_hessian is not None:
            gradient, hessian = reference.mixer_gradient, reference.mixer_hessian
        else:
            result = method.if_model.evaluate(
                features,
                order=2,
                need_energy=False,
                context=build_context(
                    mol, spin_polarized=bool(spin), grids=grids
                ),
            )
            gradient, hessian = result.gradient, result.hessian
            if reference is not None:
                ni._store_reference_state(
                    mol, grids, dm0, spin=spin, features=features,
                    mixer_gradient=gradient, mixer_hessian=hessian,
                    full_mixer_gradient=method.if_model.to_backend_gradient(gradient),
                    full_mixer_hessian=method.if_model.to_backend_hessian(hessian),
                    nelec=reference.nelec, nlcgrids=nlcgrids,
                )
        data = self._nonlocal_data(
            ni, mol, grids, nlcgrids, dm0, spin=spin, max_memory=max_memory)
        if "raw_k" not in data:
            data["raw_k"] = np.asarray(method.get_k(mol, dm0, hermi=1))
        if "vv10_vmat" not in data:
            data["vv10_vmat"] = _contract_vv10_potential(
                ni, mol, nlcgrids, data["vv10_vxc"], max_memory=max_memory)
        raw_k, vv10_vmat = data["raw_k"], data["vv10_vmat"]
        self._remember_nonlocal(
            self._intermediate_key(ni, mol, grids, nlcgrids, dm0, spin), data, max_memory)
        ni.last_response_features = np.asarray(
            features, dtype=np.float64
        ).reshape(1, -1)
        ni.last_feature_derivative = np.asarray(
            gradient, dtype=np.float64
        ).reshape(1, -1)
        ni.last_feature_hessian = np.asarray(
            hessian, dtype=np.float64
        )
        ni.last_feature_labels = tuple(
            method.if_model.feature_labels
        )
        vv10_response = None
        if self._cache_vv10_response:
            from .._vv10_response import VV10Response
            vv10_response = VV10Response(
                ni, mol, nlcgrids, dm0, max_memory, native=self._native_vv10)
            self._last_vv10_response_stats = dict(vv10_response.stats)
        return {
            "dm0": np.array(dm0, dtype=np.float64, copy=True),
            "primary_identity": (ni._mol_identity(mol), ni._grid_identity(grids),
                                 ni._evaluator_identity()),
            "vv10_response": vv10_response,
            "semilocal_response": {},
            "features": np.asarray(features, dtype=np.float64),
            "gradient": self._potential_coefficients(method.if_model, gradient),
            "hessian": method.if_model.to_backend_hessian(hessian),
            "raw_k": raw_k,
            "vv10_vmat": vv10_vmat,
            "mo_coeff": mo_coeff,
            "mo_occ": mo_occ,
        }

    def response(
        self,
        method,
        cache,
        dms,
        *,
        grids,
        nlcgrids,
        spin: int,
        singlet,
        hermi,
        max_memory,
    ):
        ni = method._numint
        mol = method.mol
        if cache["primary_identity"] != (
            ni._mol_identity(mol), ni._grid_identity(grids), ni._evaluator_identity()
        ):
            raise RuntimeError("ML26 response reference changed; generate a new response closure")
        gradient = cache["gradient"]
        dm0 = cache["dm0"]
        response_spin = 1 if spin or singlet is False else 0
        semilocal_cache = None
        if self._cache_semilocal_response:
            from .._semilocal_response import SemilocalResponse
            if response_spin not in cache["semilocal_response"]:
                cache["semilocal_response"][response_spin] = SemilocalResponse(
                    self._semilocal, self._semilocal_coefficients(gradient),
                    response_spin, len(grids.weights), max_memory)
            semilocal_cache = cache["semilocal_response"][response_spin]
        if spin == 0:
            trial_dms = np.asarray(dms, dtype=np.float64)
            single = trial_dms.ndim == 2
            if single:
                trial_dms = trial_dms[None]
            if singlet is False:
                response_dm0 = np.asarray((0.5 * dm0, 0.5 * dm0))
                response_dms = np.asarray(
                    (0.5 * trial_dms, -0.5 * trial_dms)
                )
                direct, dfeatures = self._primary_response(
                    ni,
                    mol,
                    grids,
                    response_dm0,
                    response_dms,
                    spin=1,
                    coefficients=gradient,
                    hermi=hermi,
                    max_memory=max_memory,
                    semilocal_cache=semilocal_cache,
                )
                direct = direct[0]
                total_trials = np.zeros_like(trial_dms)
            else:
                response_dm0 = dm0
                response_dms = trial_dms
                direct, dfeatures = self._primary_response(
                    ni,
                    mol,
                    grids,
                    response_dm0,
                    response_dms,
                    spin=0,
                    coefficients=gradient,
                    hermi=hermi,
                    max_memory=max_memory,
                    semilocal_cache=semilocal_cache,
                )
                total_trials = trial_dms
            if singlet is not False:
                vv10_direct = self._apply_vv10_response(
                    cache, mol, nlcgrids, dm0, total_trials, max_memory)
                if vv10_direct.ndim == 2:
                    vv10_direct = vv10_direct[None]
                direct += gradient[_VV10_SLOT] * vv10_direct
                dfeatures[:, _VV10_SLOT] = np.einsum(
                    "ij,tji->t",
                    cache["vv10_vmat"],
                    total_trials,
                    optimize=True,
                )
            for index, dm1 in enumerate(trial_dms):
                k1 = np.asarray(
                    method.get_k(mol, dm1, hermi=hermi),
                    dtype=np.float64,
                )
                direct[index] -= 0.5 * gradient[_HF_SLOT] * k1
                if singlet is not False:
                    dfeatures[index, _HF_SLOT] = -0.5 * np.einsum(
                        "ij,ji->", cache["raw_k"], dm1, optimize=True
                    )
        else:
            trial_dms = np.asarray(dms, dtype=np.float64)
            single = trial_dms.ndim == 3
            if single:
                trial_dms = trial_dms[:, None]
            response_dm0 = dm0
            response_dms = trial_dms
            direct, dfeatures = self._primary_response(
                ni,
                mol,
                grids,
                response_dm0,
                response_dms,
                spin=1,
                coefficients=gradient,
                hermi=hermi,
                max_memory=max_memory,
                semilocal_cache=semilocal_cache,
            )
            total_trials = trial_dms[0] + trial_dms[1]
            vv10_direct = self._apply_vv10_response(
                cache, mol, nlcgrids, dm0, total_trials, max_memory)
            if vv10_direct.ndim == 2:
                vv10_direct = vv10_direct[None]
            direct += gradient[_VV10_SLOT] * vv10_direct[None]
            dfeatures[:, _VV10_SLOT] = np.einsum(
                "ij,tji->t",
                cache["vv10_vmat"],
                total_trials,
                optimize=True,
            )
            for index in range(trial_dms.shape[1]):
                k1 = np.asarray(
                    method.get_k(
                        mol, trial_dms[:, index], hermi=hermi
                    ),
                    dtype=np.float64,
                )
                direct[:, index] -= gradient[_HF_SLOT] * k1
                dfeatures[index, _HF_SLOT] = -sum(
                    np.einsum(
                        "ij,ji->",
                        cache["raw_k"][spin_index],
                        trial_dms[spin_index, index],
                        optimize=True,
                    )
                    for spin_index in range(2)
                )

        outer_coefficients = dfeatures @ cache["hessian"].T
        if spin == 0 and singlet is False:
            raw_k = np.asarray((0.5 * cache["raw_k"], 0.5 * cache["raw_k"]))
            outer = self.contract_vmat_batch(
                ni, mol, grids, response_dm0, outer_coefficients,
                spin=1, max_memory=max_memory, raw_k=raw_k, vv10_vmat=cache["vv10_vmat"],
                semilocal_cache=semilocal_cache)
            direct += outer[0]
        else:
            direct += self.contract_vmat_batch(
                ni, mol, grids, response_dm0, outer_coefficients,
                spin=spin, max_memory=max_memory, raw_k=cache["raw_k"],
                vv10_vmat=cache["vv10_vmat"], semilocal_cache=semilocal_cache)
        ni.last_response_dfeatures = np.asarray(
            method.if_model.select_features(dfeatures), dtype=np.float64
        )
        if spin == 0:
            return direct[0] if single else direct
        return direct[:, 0] if single else direct

    def _intermediate_key(self, ni, mol, grids, nlcgrids, dm, spin):
        return (ni._mol_identity(mol), ni._grid_identity(grids),
                ni._grid_identity(nlcgrids), ni._evaluator_identity(),
                ni._array_identity(dm), spin)

    @staticmethod
    def _exchange_feature(dm, raw_k, spin):
        factor = -0.5 if spin else -0.25
        return float(factor * np.einsum("...ij,...ji->...", dm, raw_k).real.sum())

    def _remember_nonlocal(self, key, data, max_memory):
        size = sum(value.nbytes for value in data.values() if isinstance(value, np.ndarray))
        self._nonlocal_cache = (key, data) if size <= max(0.0, max_memory) * 1e6 * 0.25 else None

    def _nonlocal_data(self, ni, mol, grids, nlcgrids, dm, *, spin, max_memory, raw_k=None, key=None):
        if key is None:
            key = self._intermediate_key(ni, mol, grids, nlcgrids, dm, spin)
        cached = getattr(self, "_nonlocal_cache", None)
        if cached is not None and cached[0] == key:
            data = dict(cached[1])
            data["_timing"] = (0.0, 0.0)
        else:
            total = np.asarray(dm) if spin == 0 else np.asarray(dm[0]) + np.asarray(dm[1])
            start = time.perf_counter()
            rho = _collect_total_gga_density(
                ni, mol, nlcgrids, total, hermi=1, max_memory=max_memory)
            density_time = time.perf_counter() - start
            start = time.perf_counter()
            energy, vxc = self._evaluate_vv10(rho, nlcgrids.coords, nlcgrids.weights,
                                              deriv=True, max_memory=max_memory)
            data = {"vv10_energy": energy, "vv10_vxc": vxc,
                    "_timing": (density_time, time.perf_counter() - start)}
        if raw_k is not None:
            data["raw_k"] = np.array(raw_k, copy=True)
        self._remember_nonlocal(key, data, max_memory)
        return data

    def _primary_vmat(
        self, ni, mol, grids, dm, coefficients, *, spin, max_memory,
        hermi=1, vv10_vxc=None, workspace=None, replay=None, semilocal_cache=None,
    ):
        """Contract primary-grid derivatives for one or more coefficient vectors."""
        from ..streaming import IFStreamingNumInt

        coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1, 79)
        ncoeff = len(coefficients)
        stream = IFStreamingNumInt(ni, mol, grids, spin, max_memory=max_memory,
                                   workspace=workspace, response_cache=semilocal_cache)
        replay = {} if replay is None else replay
        nbins, pair_mask = stream._sparse_contract_setup()
        nao, ao_loc = stream.nao, stream.ao_loc
        if workspace is None:
            stream.max_memory = _primary_block_memory(
                stream.max_memory, nao, spin + 1, ncoeff)
        stretched, stretched_masks = self._stretched_data(mol, ni.cutoff)
        dms = (dm,) if spin == 0 else numint._format_uks_dm(dm)
        nspin = len(dms)
        makers = stream._makers(dms, hermi)
        vmat = np.zeros((ncoeff, nspin, nao, nao))
        vtau = np.zeros_like(vmat)
        nelec = np.zeros(nspin)
        semilocal_indices = self._local_to_model
        offset = 0
        aow = None
        for ao, mask, weight, coords in stream._blocks():
            rho = np.asarray(stream._rho(makers, ao, mask))
            for s in range(nspin):
                nelec[s] += np.dot(weight, rho[s, 0])
            backend_rho = rho[0] if spin == 0 else rho
            spin_rho = np.repeat(rho * 0.5, 2, axis=0) if spin == 0 else rho
            ao_dm = (None if "eta" in replay else
                     [stream._call("r35_projection", _r35_ao_dm, mol, ao[0], d, mask,
                                   ao_loc, points=len(weight)) for d in dms])
            chunk_size = stream._trial_chunk_size(len(weight), nspin * 5, ncoeff)
            stop = offset + len(weight)
            for start in range(0, ncoeff, chunk_size):
                end = min(start + chunk_size, ncoeff)
                chunk = coefficients[start:end]
                semi_coeff = chunk[:, semilocal_indices]
                wv = (None if semilocal_cache is None else
                      semilocal_cache.first_derivatives(offset, backend_rho, semi_coeff))
                if wv is not None:
                    wv = wv.reshape(end-start, nspin, 5, -1)
                elif end - start == 1:
                    wv = stream._call("feature_derivatives", self._semilocal.eval_weighted_first_derivatives,
                        backend_rho, weight, semi_coeff[0], spin=spin,
                        points=len(weight)).reshape(1, nspin, 5, -1)
                else:
                    wv = self._semilocal.eval_weighted_first_derivatives_batch(
                        backend_rho, weight, semi_coeff, spin=spin).reshape(end-start, nspin, 5, -1)
                if vv10_vxc is not None:
                    wv[:, :, :4] += (chunk[:, _VV10_SLOT, None, None, None] *
                                     vv10_vxc[None, None, :, offset:stop] * weight)
                eta = np.empty((2, len(weight)))
                r35_rho = _r35_rho(spin_rho, eta)
                prepared_r35 = (stream._call("r35_prepare", self._prepare_r35,
                    r35_rho, deriv=True, points=len(weight))
                    if self._native_r35 and "dlocal" not in replay else None)
                # With eta replay we can use the space normally needed by
                # ao_dm for one weighted stretched-AO sum per spin. Allow for
                # the four primary AOs, two stretched AOs and scaling scratch.
                # Screened beta pairs need their individual masks.
                stretched_sum = None
                if (mask is None and ncoeff == 1 and "eta" in replay
                        and (7 + nspin) * ao[0].nbytes <= max_memory * 1e6):
                    try:
                        stretched_sum = np.zeros((nspin, nao, len(weight))).transpose(0, 2, 1)
                    except MemoryError:
                        pass  # Use the per-beta contractions below.
                for b, (beta, smol, smask) in enumerate(zip(_BETAS, stretched, stretched_masks)):
                    mixed_mask = _mixed_ao_screen(smol, coords, mask, grids.cutoff)
                    sao = (workspace.stretched_ao(b, smol, coords, mixed_mask) if workspace is not None else
                           ni.eval_ao(smol, coords, deriv=0, non0tab=mixed_mask, cutoff=grids.cutoff))
                    if "eta" in replay:
                        eta[:] = replay["eta"][b, :, offset:stop]
                        workspace.add("r35_eta_replayed_points", len(weight))
                    elif spin == 0:
                        eta[0] = 0.5 * _eta35_from_ao_dm(sao, ao_dm[0])
                        eta[1] = eta[0]
                    else:
                        eta[0] = _eta35_from_ao_dm(sao, ao_dm[0])
                        eta[1] = _eta35_from_ao_dm(sao, ao_dm[1])
                    r35_rho[:, 6] = eta
                    if "dlocal" in replay:
                        dlocal = replay["dlocal"][b, :, :, offset:stop]
                        db05 = replay["db05"][b, :, :, offset:stop]
                        workspace.add("r35_derivatives_replayed_points", len(weight))
                    else:
                        _, _, dlocal, db05 = stream._call("r35_derivatives",
                            self._evaluate_r35, r35_rho, beta, prepared=prepared_r35, points=len(weight))
                    contraction_start = time.perf_counter()
                    for j, index in enumerate(range(start, end)):
                        derivative = chunk[j, _R35_SLOTS[b, 0]] * dlocal + chunk[j, _R35_SLOTS[b, 1]] * db05
                        if spin == 0 and derivative.shape[0] == 2:
                            derivative = 0.5 * (derivative[0] + derivative[1])[None]
                        wv[j] += weight * derivative[:, :5]
                        for s in range(nspin):
                            eta_weight = 0.5 * weight * derivative[s, 5]
                            if stretched_sum is not None:
                                aow = numint._scale_ao(sao, eta_weight, out=aow)
                                stretched_sum[s] += aow
                                continue
                            # Scaling and contraction must use the same union:
                            # sparse scaling leaves skipped output columns undefined.
                            aow = numint._scale_ao_sparse(
                                ao[0], eta_weight, mixed_mask, ao_loc, out=aow)
                            _dot_ao_ao_sparse(
                                sao, aow, None, nbins, mixed_mask, smask, ao_loc, hermi=0, out=vmat[index, s])
                    stream._contraction_time(contraction_start)
                contraction_start = time.perf_counter()
                for j, index in enumerate(range(start, end)):
                    wv[j, :, 0] *= 0.5
                    wv[j, :, 4] *= 0.5
                    for s in range(nspin):
                        aow = numint._scale_ao_sparse(ao[:4], wv[j, s, :4], mask, ao_loc, out=aow)
                        if stretched_sum is not None:
                            # The final Hermitian sum supplies both orientations.
                            aow += stretched_sum[s]
                        _dot_ao_ao_sparse(
                            ao[0], aow, None, nbins, mask, pair_mask, ao_loc, hermi=0, out=vmat[index, s])
                        _tau_dot_sparse(
                            ao, ao, wv[j, s, 4], nbins, mask, pair_mask, ao_loc, out=vtau[index, s])
                stream._contraction_time(contraction_start)
                del stretched_sum
            offset = stop
        vmat = lib.hermi_sum(vmat.reshape(-1, nao, nao), axes=(0, 2, 1)).reshape(vmat.shape) + vtau
        return (float(nelec[0]) if spin == 0 else nelec,
                vmat[:, 0] if spin == 0 else np.moveaxis(vmat, 1, 0))

    def contract_vmat_batch(
        self, ni, mol, grids, dm, coefficients, *, spin, max_memory, raw_k, vv10_vmat,
        semilocal_cache=None,
    ):
        coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1, 79)
        _, vmat = self._primary_vmat(
            ni, mol, grids, dm, coefficients, spin=spin, max_memory=max_memory,
            semilocal_cache=semilocal_cache)
        if spin == 0:
            vmat += coefficients[:, _VV10_SLOT, None, None] * vv10_vmat
            vmat -= 0.5 * coefficients[:, _HF_SLOT, None, None] * raw_k
        else:
            vmat += coefficients[None, :, _VV10_SLOT, None, None] * vv10_vmat
            vmat -= coefficients[None, :, _HF_SLOT, None, None] * raw_k[:, None]
        return vmat

    @staticmethod
    def _potential_coefficients(model, gradient):
        # The composite evaluator already differentiates the full HF feature.
        # Fixed exchange adds a linear term with zero mixer curvature.
        coefficients = model.to_backend_gradient(gradient).copy()
        coefficients[_HF_SLOT] += model.hf_coeff
        return coefficients

    def evaluate_scf(
        self, ni, mol, grids, dm, *, spin, raw_k, model, context,
        nlcgrids=None, max_memory=2000, xctype="MGGA", hermi=1,
        jk_time=0.0,
    ):
        """Evaluate energy and potential with exact current-density coefficients."""
        if spin not in (0, 1):
            raise ValueError(f"Unsupported spin {spin}")
        nlcgrids = grids if nlcgrids is None else nlcgrids
        fused_nlc = self._uses_fused_nlc_grid(grids, nlcgrids)
        reference = ni._matching_reference_state(mol, grids, dm, spin=spin, nlcgrids=nlcgrids)
        key = self._intermediate_key(ni, mol, grids, nlcgrids, dm, spin)
        cached = getattr(self, "_nonlocal_cache", None)
        reused_nlc = cached is not None and cached[0] == key
        start = time.perf_counter()
        # A new density uses the value-only integrator's private SCF option to
        # obtain VV10 derivatives and reuse raw K without a second evaluation.
        fresh_density = reference is None
        from .._quadrature import QuadratureWorkspace
        dms = (dm,) if spin == 0 else numint._format_uks_dm(dm)
        workspace = QuadratureWorkspace(
            ni, mol, grids, dms, hermi=hermi, max_memory=max_memory,
            cache=fresh_density and getattr(ni, "_if_quadrature_cache", "auto") == "auto")
        replay = {}
        level = getattr(ni, "_if_quadrature_level", "derivatives")
        if workspace._rho is not None:
            replay_spin = 1 if spin == 0 and self._compact_spin_replay else 2
            replay.update(workspace.allocate_tier({"eta": (len(_BETAS), replay_spin, len(grids.weights))}))
            if "eta" in replay and level in ("derivatives", "ao"):
                shape = (len(_BETAS), replay_spin, 6, len(grids.weights))
                replay.update(workspace.allocate_tier({"dlocal": shape, "db05": shape}))
                if "dlocal" in replay:
                    workspace.stats["cache_tier"] = "local_derivatives"
            if level == "ao":
                workspace.enable_ao(len(_BETAS))
        max_memory = workspace.max_memory
        if fresh_density:
            nlc_data = {}
            nelec, features = self.integrate_features(
                ni, mol, grids, dm, spin=spin, max_memory=max_memory,
                nlcgrids=nlcgrids, _scf_raw_k=raw_k, _scf_data=nlc_data,
                _scf_workspace=workspace, _scf_replay=replay)
        else:
            nlc_data = self._nonlocal_data(
                ni, mol, grids, nlcgrids, dm, spin=spin, max_memory=max_memory, raw_k=raw_k, key=key)
        feature_time = time.perf_counter() - start
        density_time, vv10_time = nlc_data["_timing"]
        if reference is not None:
            features = reference.features
        else:
            features = model.select_features(features)
        mix_start = time.perf_counter()
        result = model.evaluate(features, order=1, need_energy=True, context=context)
        mixer_time = time.perf_counter() - mix_start
        coefficients = self._potential_coefficients(model, result.gradient)
        potential_start = time.perf_counter()
        nelec, vmat = self._primary_vmat(
            ni, mol, grids, dm, coefficients, spin=spin, max_memory=max_memory,
            hermi=hermi,
            workspace=workspace, replay=replay,
            vv10_vxc=nlc_data["vv10_vxc"] if fused_nlc else None)
        vmat = vmat[0] if spin == 0 else vmat[:, 0]
        primary_time = time.perf_counter() - potential_start
        nlc_pass = 0
        nlc_start = time.perf_counter()
        if not fused_nlc:
            if "vv10_vmat" not in nlc_data:
                nlc_data["vv10_vmat"] = _contract_vv10_potential(
                    ni, mol, nlcgrids, nlc_data["vv10_vxc"], max_memory=max_memory)
                nlc_pass = 1
            vmat += coefficients[_VV10_SLOT] * nlc_data["vv10_vmat"]
        nlc_potential_time = time.perf_counter() - nlc_start if not fused_nlc else 0.0
        vmat -= (0.5 if spin == 0 else 1.0) * coefficients[_HF_SLOT] * raw_k
        potential_time = time.perf_counter() - potential_start
        self._remember_nonlocal(key, nlc_data, max_memory)
        primary_passes = 1 + int(fresh_density)
        density_passes = int(not fused_nlc) if fresh_density else int(not reused_nlc)
        self.last_timing = {
            **workspace.stats,
            **getattr(self, "_last_vv10_stats", {}),
            "feature_integration": feature_time - vv10_time, "mixer": mixer_time,
            "primary_feature_integration": max(0.0, feature_time - density_time - vv10_time),
            "primary_potential_contraction": primary_time,
            "nlc_density": density_time, "nlc_potential_contraction": nlc_potential_time,
            "potential_contraction": potential_time, "vv10": vv10_time,
            "jk": float(jk_time), "grid_passes": primary_passes + density_passes + nlc_pass,
            "primary_grid_passes": primary_passes,
            "nlc_grid_passes": density_passes + nlc_pass,
            "vv10_evaluations": int(fresh_density or not reused_nlc), "jk_builds": int(jk_time > 0),
        }
        energy = float(result.energy)
        if model.hf_coeff:
            energy += model.hf_coeff * self._exchange_feature(dm, raw_k, spin)
        return nelec, features, energy, np.asarray(result.gradient), vmat

    def integrate_features(
        self,
        ni,
        mol,
        grids,
        dm,
        *,
        spin: int,
        max_memory=2000,
        xctype="MGGA",
        method=None,
        nlcgrids=None,
        _scf_raw_k=None,
        _scf_data=None,
        _scf_workspace=None,
        _scf_replay=None,
    ):
        if spin not in (0, 1):
            raise ValueError(f"Unsupported spin {spin}")
        if nlcgrids is None:
            nlcgrids = grids
        workspace = _scf_workspace
        replay = {} if _scf_replay is None else _scf_replay
        fused_nlc = self._uses_fused_nlc_grid(grids, nlcgrids)
        stretched_molecules = self._stretched_data(mol, ni.cutoff)[0]
        nao = mol.nao_nr()
        ao_loc = mol.ao_loc_nr()
        semilocal_features = np.zeros(self._semilocal.nfeatures, dtype=np.float64)
        semilocal_block = np.empty_like(semilocal_features)
        r35_features = np.zeros(2 * len(_BETAS), dtype=np.float64)
        vv10_rho = (
            np.empty((4, len(grids.weights)), dtype=np.float64)
            if fused_nlc
            else None
        )

        if spin == 0:
            dm_total = np.asarray(dm, dtype=np.float64)
            density_input = dm if _scf_raw_k is not None else dm_total
            make_rho = (workspace.makers[0] if workspace is not None else
                        ni._gen_rho_evaluator(mol, density_input, 1, False, grids)[0])
            nelec = 0.0
        else:
            dma, dmb = numint._format_uks_dm(dm)
            spin_dms = (
                np.asarray(dma, dtype=np.float64),
                np.asarray(dmb, dtype=np.float64),
            )
            dm_total = spin_dms[0] + spin_dms[1]
            density_inputs = (dma, dmb) if _scf_raw_k is not None else spin_dms
            if workspace is not None:
                make_rhoa, make_rhob = workspace.makers
            else:
                make_rhoa = ni._gen_rho_evaluator(mol, density_inputs[0], 1, False, grids)[0]
                make_rhob = ni._gen_rho_evaluator(mol, density_inputs[1], 1, False, grids)[0]
            nelec = np.zeros(2, dtype=np.float64)

        spin_rho = None
        eta = None
        r35_rho = None
        grid_offset = 0
        blocks = (workspace.blocks() if workspace is not None else
                  ni.block_loop(mol, grids, nao, 1, max_memory=max_memory))
        for ao, mask, weight, coords in blocks:
            ngrid = weight.size
            if spin_rho is None or spin_rho.shape != (2, 5, ngrid):
                spin_rho = np.empty((2, 5, ngrid), dtype=np.float64)
                eta = np.empty((2, ngrid), dtype=np.float64)
                r35_rho = None
            if spin == 0:
                rho_total = (workspace.rho(ao, mask)[0] if workspace is not None else
                             make_rho(0, ao, mask, xctype))
                nelec += np.dot(weight, rho_total[0])
                if workspace is None:
                    semilocal_features += self._semilocal.eval_integral_features(
                        rho_total, weight, spin=0, out=semilocal_block)
                else:
                    semilocal_features += workspace.call("feature_values",
                        self._semilocal.eval_integral_features, rho_total, weight,
                        spin=0, out=semilocal_block, points=ngrid)
                np.multiply(rho_total, 0.5, out=spin_rho[0])
                spin_rho[1] = spin_rho[0]
                projection_start = time.perf_counter()
                ao_dm_total = _r35_ao_dm(mol, ao[0], dm_total, mask, ao_loc)
            else:
                if workspace is not None:
                    rho_a, rho_b = workspace.rho(ao, mask)
                else:
                    rho_a = make_rhoa(0, ao, mask, xctype)
                    rho_b = make_rhob(0, ao, mask, xctype)
                nelec[0] += np.dot(weight, rho_a[0])
                nelec[1] += np.dot(weight, rho_b[0])
                if workspace is None:
                    semilocal_features += self._semilocal.eval_integral_features(
                        (rho_a, rho_b), weight, spin=1, out=semilocal_block)
                else:
                    semilocal_features += workspace.call("feature_values",
                        self._semilocal.eval_integral_features, (rho_a, rho_b), weight,
                        spin=1, out=semilocal_block, points=ngrid)
                spin_rho[0] = rho_a
                spin_rho[1] = rho_b
                projection_start = time.perf_counter()
                ao_dm_a = _r35_ao_dm(
                    mol, ao[0], spin_dms[0], mask, ao_loc
                )
                ao_dm_b = _r35_ao_dm(
                    mol, ao[0], spin_dms[1], mask, ao_loc
                )
            if workspace is not None:
                workspace.add("r35_projection_seconds", time.perf_counter() - projection_start)
                workspace.add("r35_projection_points", ngrid * (1 + spin))
            stop = grid_offset + ngrid
            if fused_nlc:
                if spin == 0:
                    vv10_rho[:, grid_offset:stop] = rho_total[:4]
                else:
                    vv10_rho[:, grid_offset:stop] = (
                        rho_a[:4] + rho_b[:4]
                    )
            eta.fill(0.0)
            r35_rho = _r35_rho(spin_rho, eta, out=r35_rho)
            if self._native_r35 and workspace is not None:
                prepared_r35 = workspace.call("r35_prepare", self._prepare_r35,
                    r35_rho, deriv="dlocal" in replay, points=ngrid)
            else:
                prepared_r35 = self._prepare_r35(r35_rho, deriv="dlocal" in replay)
            for beta_index, (beta, stretched_mol) in enumerate(
                zip(_BETAS, stretched_molecules)
            ):
                mixed_mask = _mixed_ao_screen(stretched_mol, coords, mask, grids.cutoff)
                stretched_ao = (workspace.stretched_ao(beta_index, stretched_mol, coords, mixed_mask)
                    if workspace is not None else ni.eval_ao(stretched_mol, coords, deriv=0,
                        non0tab=mixed_mask, cutoff=grids.cutoff))
                if spin == 0:
                    eta_total = _eta35_from_ao_dm(
                        stretched_ao, ao_dm_total
                    )
                    np.multiply(eta_total, 0.5, out=eta[0])
                    eta[1] = eta[0]
                else:
                    eta[0] = _eta35_from_ao_dm(stretched_ao, ao_dm_a)
                    eta[1] = _eta35_from_ao_dm(stretched_ao, ao_dm_b)
                r35_rho[:, 6] = eta
                if "eta" in replay:
                    copy_start = time.perf_counter()
                    replay["eta"][beta_index, :, grid_offset:stop] = eta[:replay["eta"].shape[1]]
                    workspace.add("cache_copy_seconds", time.perf_counter() - copy_start)
                if "dlocal" in replay:
                    local_hybrid, b05, dlocal, db05 = workspace.call(
                        "r35_derivatives", self._evaluate_r35,
                        r35_rho, beta, prepared=prepared_r35, points=ngrid)
                    copy_start = time.perf_counter()
                    if replay["dlocal"].shape[1] == 1:
                        dlocal = .5 * (dlocal[0] + dlocal[1])[None]
                        db05 = .5 * (db05[0] + db05[1])[None]
                    replay["dlocal"][beta_index, :, :, grid_offset:stop] = dlocal
                    replay["db05"][beta_index, :, :, grid_offset:stop] = db05
                    workspace.add("cache_copy_seconds", time.perf_counter() - copy_start)
                elif workspace is not None:
                    local_hybrid, b05 = workspace.call("r35_values", self._evaluate_r35,
                        r35_rho, beta, deriv=False, prepared=prepared_r35, points=ngrid)
                else:
                    local_hybrid, b05 = self._evaluate_r35(r35_rho, beta, deriv=False, prepared=prepared_r35)
                r35_features[2 * beta_index] += np.dot(
                    weight, local_hybrid[0] + local_hybrid[1]
                )
                r35_features[2 * beta_index + 1] += np.dot(weight, b05)
            grid_offset = stop

        nlc_density_start = time.perf_counter()
        if not fused_nlc:
            vv10_rho = _collect_total_gga_density(
                ni,
                mol,
                nlcgrids,
                dm_total,
                hermi=1,
                max_memory=max_memory,
            )
        nlc_density_time = time.perf_counter() - nlc_density_start if not fused_nlc else 0.0
        if _scf_raw_k is None:
            vv10_energy = self._evaluate_vv10(vv10_rho, nlcgrids.coords, nlcgrids.weights,
                                               deriv=False, max_memory=max_memory)
            exchange_energy = _hf_exchange_energy(mol, dm, spin=spin, method=method)
        else:
            vv10_start = time.perf_counter()
            vv10_energy, vv10_vxc = self._evaluate_vv10(
                vv10_rho, nlcgrids.coords, nlcgrids.weights, deriv=True, max_memory=max_memory)
            vv10_time = time.perf_counter() - vv10_start
            exchange_energy = self._exchange_feature(dm, _scf_raw_k, spin)
            data = {"vv10_energy": vv10_energy, "vv10_vxc": vv10_vxc,
                    "raw_k": np.array(_scf_raw_k, copy=True),
                    "_timing": (nlc_density_time, vv10_time)}
            if _scf_data is not None:
                _scf_data.update(data)
            self._remember_nonlocal(
                self._intermediate_key(ni, mol, grids, nlcgrids, dm, spin), data, max_memory)
        features = np.empty(self.nfeatures)
        features[self._local_to_model] = semilocal_features
        features[_R35_SLOTS.ravel()] = r35_features
        features[_VV10_SLOT] = vv10_energy
        features[_HF_SLOT] = exchange_energy
        return nelec, features


__all__ = ["ML26FeatureEvaluator"]
