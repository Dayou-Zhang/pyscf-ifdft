"""Validation of optional PySCF orbital metadata, without mutating inputs."""

import numpy as np
from pyscf import lib


def validated_density(dm):
    """Keep orbital shortcuts only when they represent this density matrix.

    Arithmetic on PySCF tagged arrays can preserve stale orbital attributes.
    Validate once at the SCF boundary, not once per grid block.
    """
    array = np.asarray(dm)
    coefficients = getattr(dm, "mo_coeff", None)
    occupations = getattr(dm, "mo_occ", None)
    if coefficients is None or occupations is None:
        return array
    try:
        coefficients = np.asarray(coefficients)
        occupations = np.asarray(occupations)
        if (array.ndim not in (2, 3) or coefficients.ndim != array.ndim
                or coefficients.shape[:-1] != array.shape[:-1]
                or occupations.shape != coefficients.shape[:-2] + (coefficients.shape[-1],)):
            return array
        reconstructed = ((coefficients * occupations[..., None, :])
                         @ coefficients.conj().swapaxes(-1, -2))
        if not np.allclose(reconstructed, array, atol=1e-12, rtol=1e-12):
            return array
    except (ValueError, TypeError):
        return array
    return lib.tag_array(array, mo_coeff=coefficients, mo_occ=occupations)
