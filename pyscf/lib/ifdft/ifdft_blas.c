/* Host-owned dense AO contractions. No process-wide BLAS/thread settings. */
#include "ifdft_ifxc.h"
#ifdef IFDFT_WITH_BLAS
#ifdef IFXC_BLAS_MKL
#include <mkl_cblas.h>
typedef char ifdft_lp64_required[sizeof(MKL_INT) == 4 ? 1 : -1];
#else
#include <cblas.h>
#include <openblas_config.h>
typedef char ifdft_lp64_required[sizeof(blasint) == 4 ? 1 : -1];
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

IFDFT_IFXC_API int IFDFT_has_blas(void)
{
#ifdef IFDFT_WITH_BLAS
  return 1;
#else
  return 0;
#endif
}

/* A and B are column-major (points, nao); C is row-major (nao, nao).
 * Each worker owns disjoint output rows, so there is no reduction, shared
 * scratch, or allocation. The grid dimension is never copied or truncated.
 * Python validates sizes, layouts and non-aliasing before entering here.
 * Return zero with C untouched when the caller should use PySCF's ddot. */
IFDFT_IFXC_API int IFDFT_try_ao_contract(int nao, int points, const double *a,
    const double *b, double *c, int threads)
{
#ifdef IFDFT_WITH_BLAS
  if(nao <= 0 || points <= 0) return 1;
  if(threads < 1 || (double)nao * nao * points < 1000000.) threads = 1;
#ifdef _OPENMP
  if(omp_in_parallel()) threads = 1;
#endif
#ifndef IFXC_BLAS_MKL
  /* Use an outer team only for a pthread build running with one BLAS thread.
   * Sequential OpenBLAS builds need not support concurrent callers. OpenMP
   * providers and already-threaded providers own their own parallelism.
   * https://www.openmathlib.org/OpenBLAS/docs/faq/ */
  int parallel = openblas_get_parallel();
  if(parallel == 0 && threads > 1) return 0;
  if(parallel != 1 || openblas_get_num_threads() > 1) threads = 1;
#endif
#ifndef _OPENMP
  threads = 1;
#endif
  int blocks = (nao - 1) / 32 + 1;
  if(threads > blocks) threads = blocks;
  if(threads == 1) {
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, nao, nao, points,
        1., b, points, a, points, 1., c, nao);
    return 1;
  }
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
#endif
  for(int block = 0; block < blocks; ++block) {
    int first = block * 32;
    int count = nao - first < 32 ? nao - first : 32;
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, nao, count, points,
        1., b, points, a + (size_t)first * points, points,
        1., c + (size_t)first * nao, nao);
  }
  return 1;
#else
  (void)nao; (void)points; (void)a; (void)b; (void)c; (void)threads;
  return 0;
#endif
}
