# pyscf-ifdft

`pyscf-ifdft` is a [PySCF](https://pyscf.org) extension for integral-feature
density functional theory, a generalization of Kohn–Sham theory. It supports
self-consistent calculations and evaluation on fixed PySCF densities with
ML25, ML26, MLX26, and MoE26.

## Installation

```bash
python -m pip install pyscf-ifdft
```

Binary wheels include the compiled backend. Source builds require CMake 3.22+,
LP64 OpenBLAS or Intel MKL development files, and libifxc 3.x (3.2.0 or later)
with API 7.
To use an existing libifxc source checkout, set `IFDFT_LIBIFXC_SOURCE_DIR`
to its path before installing.

## Self-consistent calculations

```python
from pyscf import gto, ifdft

mol = gto.M(atom="Li 0 0 0", basis="sto-3g", spin=1)
mf = ifdft.UIF(mol, xc="ML26")
energy = mf.kernel()
print(energy)
```

Use `RIF` for a restricted calculation. Both methods support stability
analysis through `mf.stability()`, Newton SCF, and spin-free X2C. Nuclear
gradients and excited-state calculations are not supported.

## Fixed-density calculations

The following example evaluates ML25 on an unrestricted MN15 density
(ML25@MN15) for the NH₂ radical:

```python
from pyscf import dft, gto, ifdft

mol = gto.M(
    atom="N 0 0 0; H 0 -0.805 0.634; H 0 0.805 0.634",
    basis="sto-3g",
    spin=1,
)
mf = dft.UKS(mol, xc="MN15").run()

result = ifdft.IFPostUKS(mf, xc="ML25").kernel()
print(result.e_tot)
```

`IFPostRKS` provides the corresponding restricted-density interface.
`kernel()` returns an `IFDFTEnergyResult` containing the total energy,
integral features, and energy components.

Pass `feature_file="features.h5"` to save the integral features, classical
energy, and electron count in HDF5 format. Choose a new path for each export;
existing files are not overwritten.

See the [`examples`](examples) directory for density generation with
`density_xc`, checkpoint input, HDF5 feature export, self-consistent
calculations, stability analysis, and X2C calculations.

## References

1. **ML25:** Zhang, D.; Shu, Y.; Truhlar, D. G. Reinventing Density Functional Theory
   with Machine Learning on Integral Features. *J. Chem. Theory Comput.*
   **2026**, *22*, 6295–6303.
   [DOI: 10.1021/acs.jctc.6c00999](https://doi.org/10.1021/acs.jctc.6c00999).
2. **ML26:** Zhang, D.; Shu, Y.; Janesko, B. G.; Truhlar, D. G.
   ML26: New Ingredients for an Integral-Features Density Functional with
   Broad Chemical Accuracy. *J. Chem. Theory Comput.* **2026**, *22*, 9901–9910.
   [DOI: 10.1021/acs.jctc.6c01681](https://doi.org/10.1021/acs.jctc.6c01681).
3. **MLX26:** Shu, Y.; Zhang, D.; Truhlar, D. G. Machine Intelligence Design
   of a Universal Density Functional with Exact Orbital Exchange.
   Manuscript under review.
4. **Self-consistent IF-DFT:** Zhang, D.; Shu, Y.; Truhlar, D. G.
   Self-Consistent Integral-Features Density Functional Theory.
   Manuscript under review.
5. **MoE26:** Shu, Y.; Zhang, D.; Truhlar, D. G.
   A New Level of Accuracy in Density Functional Theory with a Mixture of
   Neural-Network Experts.
   Manuscript under review.

## License

`pyscf-ifdft` is licensed under Apache-2.0. The separately linked `libifxc`
library is licensed under MPL-2.0. See [`LICENSE`](LICENSE), [`NOTICE`](NOTICE),
and [`LICENSES/MPL-2.0.txt`](LICENSES/MPL-2.0.txt).

## Recommended citation

D. Zhang, Y. Shu, and D. G. Truhlar, *pyscf-ifdft*, version 0.7.0,
University of Minnesota, Minneapolis, 2026.
[https://github.com/Dayou-Zhang/pyscf-ifdft](https://github.com/Dayou-Zhang/pyscf-ifdft).
