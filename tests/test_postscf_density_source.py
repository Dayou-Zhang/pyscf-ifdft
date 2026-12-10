from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, ifdft, lib


@pytest.mark.parametrize("density_method,post_method", [
    (dft.RKS, ifdft.IFPostRKS), (dft.UKS, ifdft.IFPostUKS),
])
def test_density_generation_preserves_source_checkpoint(
    density_method, post_method, tmp_path
):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    source = density_method(mol, xc="MN15")
    source.grids.level = 0
    source.chkfile = str(tmp_path / "source.chk")
    source.conv_tol = 1e-10
    source.kernel()
    checkpoint = Path(source.chkfile).read_bytes()
    source_energy = source.e_tot
    source_dm = source.make_rdm1().copy()

    result = post_method(
        source, xc="ML25", density_xc="LDA,VWN", grids=source.grids,
    ).kernel()
    generated = result.density_mf
    assert generated.converged
    assert abs(generated.e_tot - source_energy) > 1e-3
    assert Path(source.chkfile).read_bytes() == checkpoint
    assert generated.chkfile != source.chkfile
    np.testing.assert_allclose(
        lib.chkfile.load(generated.chkfile, "scf/e_tot"), generated.e_tot, rtol=0, atol=0
    )
    np.testing.assert_allclose(generated.conv_tol, source.conv_tol, rtol=0, atol=0)
    np.testing.assert_allclose(source.e_tot, source_energy, rtol=0, atol=0)
    np.testing.assert_allclose(source.make_rdm1(), source_dm, rtol=0, atol=0)
