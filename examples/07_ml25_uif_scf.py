"""Run a self-consistent unrestricted ML25 calculation on the NH₂ radical."""

from pyscf import gto, ifdft


mol = gto.M(
    atom="N 0 0 0; H 0 -0.805 0.634; H 0 0.805 0.634",
    basis="sto-3g",
    spin=1,
    verbose=4,
)

mf = ifdft.UIF(mol, xc="ML25")
mf.grids.atom_grid = (99, 590)
print(mf.kernel())
