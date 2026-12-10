#ifndef IFDFT_KERNELS_H
#define IFDFT_KERNELS_H
#include "ifdft_ifxc.h"

/* Functional-private, double precision kernels. No public functional ABI. */
IFDFT_IFXC_API int IFDFT_r35_prepare(size_t n, const double *rho,
    double elf_density_floor, int deriv, int threads, double *prepared);
IFDFT_IFXC_API int IFDFT_r35_eval(size_t n, const double *prepared,
    const double *eta, double beta, double nga_b10, int deriv, int threads,
    double *local, double *b05, double *dlocal, double *db05);
IFDFT_IFXC_API int IFDFT_r35_prepare_curvature(size_t n, const double *rho,
    const double *prepared, double elf_density_floor, int threads, double *curvature);
IFDFT_IFXC_API int IFDFT_r35_direction(size_t n, size_t ntrial,
    const double *prepared, const double *curvature,
    const double *rho, const double *directions,
    double beta, double nga_b10, int threads, double *dlocal, double *db05);
IFDFT_IFXC_API int IFDFT_vv10_pairs(size_t n, const double *xyz,
    const double *omega, const double *kappa, const double *rho_weight,
    int deriv, int threads, size_t scratch_limit, double *fuw, int *used_symmetric);
IFDFT_IFXC_API int IFDFT_vv10_direction(size_t n, const double *xyz,
    const double *omega, const double *kappa, const double *rho_weight,
    const double *weights, const double *rho_t, const double *omega_t,
    const double *kappa_t, int threads, size_t scratch_limit,
    double *out, int *symmetric);
IFDFT_IFXC_API int IFDFT_vv10_reference(size_t n, const double *xyz,
    const double *omega, const double *kappa, const double *rho_weight,
    int threads, size_t scratch_limit, double *out, int *symmetric);
IFDFT_IFXC_API int IFDFT_vv10_hessian(size_t n, size_t ntrial,
    const double *xyz, const double *omega, const double *kappa,
    const double *rho, const double *omega_rho, const double *omega_gamma,
    const double *kappa_rho, const double *weighted_rho_t,
    const double *weighted_gamma_t, int threads, size_t scratch_limit,
    double *out, int *symmetric);
#endif
