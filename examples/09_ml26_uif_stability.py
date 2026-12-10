"""Find an internally stable ML26 solution for the triplet Ti atom.

The atom, spin, and def2-TZVP basis follow the MR-TM-BE12 dataset.
Start from a Hückel guess and restart SCF along internal instabilities.
The expected stable energy is approximately -849.234002 Hartree; the number
of restarts can vary with numerical details.
"""

from pyscf import gto, ifdft


mol = gto.M(
    atom="Ti 0 0 0",
    basis="def2-TZVP",
    spin=2,
    verbose=4,
)

mf = ifdft.UIF(mol, xc="ML26")
mf.grids.atom_grid = (99, 590)
mf.init_guess = "huckel"
mf.max_cycle = 80

max_attempts = 10
dm0 = None
for attempt in range(1, max_attempts + 1):
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError(
            f"SCF did not converge within {mf.max_cycle} iterations on attempt {attempt}."
        )

    mo_i, mo_e, stable_i, stable_e = mf.stability(return_status=True)
    print(f"Attempt {attempt}: E = {mf.e_tot:.12f} Hartree; stable = {stable_i}")
    if stable_i:
        break
    # Restart SCF from orbitals displaced along the internal instability.
    dm0 = mf.make_rdm1(mo_i, mf.mo_occ)
else:
    raise RuntimeError(
        f"No converged, internally stable solution after {max_attempts} attempts."
    )

print(f"Converged and internally stable after {attempt} attempt(s).")
print(f"Total energy: {mf.e_tot:.12f} Hartree")
