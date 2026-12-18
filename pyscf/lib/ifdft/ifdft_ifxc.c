/* Host-owned threading adapter for the allocation-free libifxc API. */
#include "ifdft_ifxc.h"
#include "ifxc.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if IFXC_API_VERSION != 7
#error "pyscf.ifdft requires libifxc API 7 (3.x)"
#endif
#if IFXC_VERSION_MAJOR != 3 || IFXC_VERSION_MINOR < 2
#error "pyscf.ifdft requires libifxc >=3.2.0, <4.0"
#endif

typedef struct {
  int status;
  double features[IFXC_ML26_NFEATURES];
} Worker;
typedef struct {
  ifxc_func_type funcs[2];
  int threads;
  size_t capacity, nfeatures;
  Worker *workers;
} Evaluator;

IFDFT_IFXC_API int IFDFT_ifxc_api_version(void)
{
  return ifxc_api_version()==IFXC_API_VERSION ? IFXC_API_VERSION : 0;
}

IFDFT_IFXC_API int IFDFT_ifxc_evaluator_create(int set, void **result)
{
  if (!result) return IFXC_E_INVALID_ARGUMENT;
  *result=NULL;
  if (ifxc_api_version()!=IFXC_API_VERSION) return IFXC_E_INTERNAL;
  Evaluator *e=calloc(1,sizeof(*e));
  if (!e) return IFXC_E_ALLOCATION;
  int rc=ifxc_init(&e->funcs[0],set,IFXC_UNPOLARIZED);
  if (!rc) rc=ifxc_init(&e->funcs[1],set,IFXC_POLARIZED);
  if (!rc) rc=ifxc_nfeatures(&e->funcs[0],&e->nfeatures);
  if (rc) {
    ifxc_end(&e->funcs[0]); ifxc_end(&e->funcs[1]); free(e);
    return rc;
  }
  e->threads=1;
  *result=e;
  return IFXC_OK;
}
IFDFT_IFXC_API void IFDFT_ifxc_evaluator_destroy(void *ptr)
{
  Evaluator *e=ptr;
  if (!e) return;
  ifxc_end(&e->funcs[0]); ifxc_end(&e->funcs[1]);
  free(e->workers); free(e);
}
IFDFT_IFXC_API int IFDFT_ifxc_evaluator_set_num_threads(void *ptr, int threads)
{
  Evaluator *e=ptr;
  if (!e || threads<1) return IFXC_E_INVALID_ARGUMENT;
  e->threads=threads;
  return IFXC_OK;
}

/* Private operation codes follow _libifxc._OPERATIONS. The public API remains
 * named; this single bridge dispatch avoids a duplicate family of wrappers. */
static int run(const ifxc_func_type *f, int op, const ifxc_mgga_input *in,
    const ifxc_mgga_exc_out *e, const ifxc_mgga_vxc_out *v,
    const ifxc_mgga_fxc_out *h, const ifxc_mgga_kxc_out *k,
    const double *weights, double *features, size_t nc, const double *coeff,
    const ifxc_mgga_vxc_out *j)
{
  switch (op) {
    case 0: return ifxc_mgga_exc(f,in,e);
    case 1: return ifxc_mgga_vxc(f,in,v);
    case 2: return ifxc_mgga_fxc(f,in,h);
    case 3: return ifxc_mgga_kxc(f,in,k);
    case 4: return ifxc_mgga_exc_vxc(f,in,e,v);
    case 5: return ifxc_mgga_vxc_fxc(f,in,v,h);
    case 6: return ifxc_mgga_exc_vxc_fxc(f,in,e,v,h);
    case 7: return ifxc_mgga_vxc_fxc_kxc(f,in,v,h,k);
    case 8: return ifxc_mgga_exc_vxc_fxc_kxc(f,in,e,v,h,k);
    case 9: return ifxc_mgga_integrate(f,in,weights,features);
    case 10: return ifxc_mgga_vxc_contracted(f,in,nc,coeff,v);
    case 11: return ifxc_mgga_vxc_fxc_contracted(f,in,nc,coeff,v,h,j);
    default: return IFXC_E_INVALID_ARGUMENT;
  }
}
#define SHIFT(field) if (out.field) out.field += start
static ifxc_mgga_exc_out exc_slice(const ifxc_mgga_exc_out *p, size_t start, size_t n)
{
  ifxc_mgga_exc_out out=p ? *p : (ifxc_mgga_exc_out){0};
  if (!out.ld) out.ld=n;
  SHIFT(zk); return out;
}
static ifxc_mgga_vxc_out vxc_slice(const ifxc_mgga_vxc_out *p, size_t start, size_t n)
{
  ifxc_mgga_vxc_out out=p ? *p : (ifxc_mgga_vxc_out){0};
  if (!out.ld) out.ld=n;
  SHIFT(vrho); SHIFT(vsigma); SHIFT(vtau); return out;
}
static ifxc_mgga_fxc_out fxc_slice(const ifxc_mgga_fxc_out *p, size_t start, size_t n)
{
  ifxc_mgga_fxc_out out=p ? *p : (ifxc_mgga_fxc_out){0};
  if (!out.ld) out.ld=n;
  SHIFT(v2rho2); SHIFT(v2rhosigma); SHIFT(v2rhotau);
  SHIFT(v2sigma2); SHIFT(v2sigmatau); SHIFT(v2tau2); return out;
}
static ifxc_mgga_kxc_out kxc_slice(const ifxc_mgga_kxc_out *p, size_t start, size_t n)
{
  ifxc_mgga_kxc_out out=p ? *p : (ifxc_mgga_kxc_out){0};
  if (!out.ld) out.ld=n;
  SHIFT(v3rho3); SHIFT(v3rho2sigma); SHIFT(v3rho2tau); SHIFT(v3rhosigma2);
  SHIFT(v3rhosigmatau); SHIFT(v3rhotau2); SHIFT(v3sigma3); SHIFT(v3sigma2tau);
  SHIFT(v3sigmatau2); SHIFT(v3tau3); return out;
}
#undef SHIFT

IFDFT_IFXC_API int IFDFT_ifxc_mgga(void *ptr, int spin, int op,
    const ifxc_mgga_input *input,
    const ifxc_mgga_exc_out *exc, const ifxc_mgga_vxc_out *vxc,
    const ifxc_mgga_fxc_out *fxc, const ifxc_mgga_kxc_out *kxc,
    const double *weights, double *features, size_t nc, const double *coeff,
    const ifxc_mgga_vxc_out *jacobian)
{
  Evaluator *e=ptr;
  if (!e || !input || spin<0 || spin>1) return IFXC_E_INVALID_ARGUMENT;
  size_t n=input->npoints;
  size_t nw=n/256;
  if (!nw) nw=1;
  if (nw>(size_t)e->threads) nw=e->threads;
#ifndef _OPENMP
  nw=1;
#endif
  /* All checks before worker writes. A zero-point call exercises native
   * metadata validation without touching point arrays or integration sums. */
  ifxc_mgga_input check=*input; check.npoints=0;
  double scratch[IFXC_ML26_NFEATURES];
  int rc=run(&e->funcs[spin],op,&check,exc,vxc,fxc,kxc,weights,
             features ? scratch : NULL,nc,coeff,jacobian);
  if (rc) return rc;
  if (n && (!input->rho || !input->sigma || !input->tau ||
             (op==9 && !weights))) return IFXC_E_MISSING_INPUT;
  size_t unused;
  if (ifxc_buffer_size(n,input->rho_ld,spin+1,&unused) ||
      ifxc_buffer_size(n,input->sigma_ld,spin ? 3 : 1,&unused) ||
      ifxc_buffer_size(n,input->tau_ld,spin+1,&unused)) return IFXC_E_INVALID_ARGUMENT;
  /* Python validates output shapes/strides before entering this private call. */
  if (nw==1)
    return run(&e->funcs[spin],op,input,exc,vxc,fxc,kxc,weights,features,nc,coeff,jacobian);
  if (e->capacity<nw) {
    if (nw>SIZE_MAX/sizeof(Worker)) return IFXC_E_ALLOCATION;
    Worker *workers=realloc(e->workers,nw*sizeof(Worker));
    if (!workers) {
      return run(&e->funcs[spin],op,input,exc,vxc,fxc,kxc,weights,features,nc,coeff,jacobian);
    }
    e->workers=workers; e->capacity=nw;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static,1) num_threads((int)nw)
#endif
  for (size_t w=0; w<nw; ++w) {
    size_t start=n*w/nw, count=n*(w+1)/nw-start;
    ifxc_mgga_input in=*input;
    in.npoints=count;
    in.rho+=start; in.sigma+=start; in.tau+=start;
    if (!in.rho_ld) in.rho_ld=n;
    if (!in.sigma_ld) in.sigma_ld=n;
    if (!in.tau_ld) in.tau_ld=n;
    /* Full fields advance by a feature row; contractions by one grid point.
     * Every descriptor retains the parent leading dimension in grid points. */
    size_t full_start=start*e->nfeatures;
    size_t derivative_start=op<10 ? full_start : start;
    ifxc_mgga_exc_out ex=exc_slice(exc,full_start,n);
    ifxc_mgga_vxc_out vx=vxc_slice(vxc,derivative_start,n);
    ifxc_mgga_vxc_out j=vxc_slice(jacobian,full_start,n);
    ifxc_mgga_fxc_out hx=fxc_slice(fxc,derivative_start,n);
    ifxc_mgga_kxc_out kx=kxc_slice(kxc,full_start,n);
    e->workers[w].status=run(&e->funcs[spin],op,&in,
      exc ? &ex : NULL,vxc ? &vx : NULL,fxc ? &hx : NULL,kxc ? &kx : NULL,
      weights ? weights+start : NULL,features ? e->workers[w].features : NULL,
      nc,coeff,jacobian ? &j : NULL);
  }
  for (size_t w=0; w<nw; ++w)
    if (e->workers[w].status) return e->workers[w].status;
  if (features) {
    memset(features,0,e->nfeatures*sizeof(double));
    for (size_t w=0; w<nw; ++w)
      for (size_t f=0; f<e->nfeatures; ++f) features[f]+=e->workers[w].features[f];
  }
  return IFXC_OK;
}

/* Model operations deliberately bypass the grid scheduler. Each spin-specific
 * feature evaluator owns its model and its evaluation scratch. */
IFDFT_IFXC_API int IFDFT_ifxc_model_init(void *ptr, int spin, int model, const char *path)
{
  Evaluator *e=ptr;
  if(!e || spin<0 || spin>1) return IFXC_E_INVALID_ARGUMENT;
  return ifxc_model_init(&e->funcs[spin], model, path);
}
IFDFT_IFXC_API int IFDFT_ifxc_model_evaluate(void *ptr, int spin,
    const double *features, const double *context, const ifxc_model_out *out)
{
  Evaluator *e=ptr;
  if(!e || spin<0 || spin>1) return IFXC_E_INVALID_ARGUMENT;
  return ifxc_model_evaluate(&e->funcs[spin], features, context, out);
}
IFDFT_IFXC_API int IFDFT_ifxc_model_hf_coeff(void *ptr, int spin, double *coefficient)
{
  Evaluator *e=ptr;
  if(!e || spin<0 || spin>1) return IFXC_E_INVALID_ARGUMENT;
  return ifxc_model_hf_coeff(&e->funcs[spin], coefficient);
}
