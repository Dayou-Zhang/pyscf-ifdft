"""Run a self-consistent restricted ML25 calculation."""

from pyscf import gto, ifdft


mol = gto.M(
    atom="H 0 0 0; H 0 0 0.74",
    basis="sto-3g",
    spin=0,
    verbose=4,
)

mf = ifdft.RIF(mol, xc="ML25")
mf.grids.atom_grid = (99, 590)
print(mf.kernel())
