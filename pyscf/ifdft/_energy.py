"""Private identities for fixed-density classical and exchange energy reuse."""

from .numint import IntegralFeatureNumInt


def exchange_coefficients(hf_coeff, rsh_coeff=(0.0, 0.0, 0.0)):
    """Use the same (omega, long-range, short-range) convention as SCF."""
    omega, alpha, _ = rsh_coeff
    return float(omega), float(alpha) if omega else 0.0, float(hf_coeff)


def classical_energy_identity(method):
    """Snapshot the Hamiltonian without constructing a potential or changing it.

    PySCF wrappers copy the method's attributes, including our energy cache.
    Check the current wrapper and its settings independently of NumInt's SCF
    identity, which may still describe the method that populated that cache.
    """
    df = getattr(method, "with_df", None)
    x2c = getattr(method, "with_x2c", None)
    builders = tuple(getattr(fn, "__func__", fn) for fn in (
        method.get_hcore, method.get_j, method.get_k, method.get_jk,
    ))
    return (
        type(method),
        IntegralFeatureNumInt._mol_identity(method.mol),
        IntegralFeatureNumInt._array_identity(getattr(method.mol, "_ecpbas", None)),
        builders,
        getattr(method, "direct_scf_tol", None),
        id(df), repr(getattr(df, "auxbasis", None)),
        id(getattr(df, "_cderi", None)), getattr(method, "only_dfj", None),
        id(x2c), repr(getattr(x2c, "approx", None)),
        repr(getattr(x2c, "basis", None)), getattr(x2c, "xuncontract", None),
    )
