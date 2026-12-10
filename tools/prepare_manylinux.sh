#!/usr/bin/env bash
# The minimal manylinux image can omit RPM documentation and license files.
set -euo pipefail
dnf install -y openblas-devel

notices=/tmp/ifdft-wheel-licenses
mkdir -p "$notices/OpenBLAS" "$notices/GCC-runtime"
blas_version=$(rpm -q --qf '%{VERSION}' openblas)
gcc_version=$(rpm -q --qf '%{VERSION}' libgfortran)
curl -fsSL --retry 3 "https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v$blas_version/LICENSE" \
    -o "$notices/OpenBLAS/LICENSE"
for notice in COPYING3 COPYING.RUNTIME; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-$gcc_version/$notice" \
        -o "$notices/GCC-runtime/$notice"
done
