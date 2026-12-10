/* Exact self-grid VV10 pair sums. No distance cutoff or pair matrix. */
#include "ifdft_kernels.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define TILE 256u

/* Reference U, W and three moments of phi_ii, where
 * phi=-3/(2*g_i*g_j*(g_i+g_j)). These determine the point-local Hessian.
 * Distinct coincident points are ordinary pairs; the self-pair is included
 * once. The five moments are temporary, never a grid-pair cache.
 */
int IFDFT_vv10_reference(size_t n, const double *xyz, const double *omega,
    const double *kappa, const double *rw, int threads, size_t scratch_limit,
    double *out, int *symmetric) {
  if(!symmetric || threads<1 || n>SIZE_MAX/(5*sizeof(double))) return -1;
  *symmetric=0;
  if(!n) return 0;
  if(!xyz || !omega || !kappa || !rw || !out) return -1;
  #ifndef _OPENMP
  threads=1;
  #endif
  size_t blocks=(n+TILE-1)/TILE, count=5*n;
  if((size_t)threads>blocks) threads=(int)blocks;
  double *scratch=NULL;
  if((size_t)threads<=scratch_limit/(count*sizeof(double)))
    scratch=calloc((size_t)threads*count,sizeof(double));
  *symmetric=scratch!=NULL;
  memset(out,0,count*sizeof(double));
  #pragma omp parallel num_threads(threads)
  {
    int tid=0;
    #ifdef _OPENMP
    tid=omp_get_thread_num();
    #endif
    double *sums=scratch?scratch+(size_t)tid*count:out;
    #pragma omp for schedule(static,1)
    for(size_t a=0;a<blocks;a++) {
      size_t ie=(a+1)*TILE<n?(a+1)*TILE:n;
      for(size_t b=scratch?a:0;b<blocks;b++) {
        size_t je=(b+1)*TILE<n?(b+1)*TILE:n;
        for(size_t i=a*TILE;i<ie;i++) {
          double u=0,w=0,m0=0,m1=0,m2=0;
          size_t begin=scratch && b==a?i+1:b*TILE;
          #pragma omp simd reduction(+:u,w,m0,m1,m2)
          for(size_t j=begin;j<je;j++) {
            double dx=xyz[j]-xyz[i],dy=xyz[n+j]-xyz[n+i],dz=xyz[2*n+j]-xyz[2*n+i];
            double r2=dx*dx+dy*dy+dz*dz;
            double gi=omega[i]*r2+kappa[i],gj=omega[j]*r2+kappa[j];
            double ii=1/gi,ij=1/gj,is=1/(gi+gj),phi=-1.5*ii*ij*is;
            double ui=-phi*(ii+is)*rw[j];
            double mi=2*phi*(ii*ii+ii*is+is*is)*rw[j];
            u+=ui;w+=ui*r2;m0+=mi;m1+=mi*r2;m2+=mi*r2*r2;
            if(scratch) {
              double uj=-phi*(ij+is)*rw[i];
              double mj=2*phi*(ij*ij+ij*is+is*is)*rw[i];
              sums[j]+=uj;sums[n+j]+=uj*r2;sums[2*n+j]+=mj;
              sums[3*n+j]+=mj*r2;sums[4*n+j]+=mj*r2*r2;
            }
          }
          sums[i]+=u;sums[n+i]+=w;sums[2*n+i]+=m0;
          sums[3*n+i]+=m1;sums[4*n+i]+=m2;
          if(scratch && b==a) {
            double inv=1/kappa[i],phi=-.75*inv*inv*inv;
            sums[i]+=-1.5*phi*inv*rw[i];
            sums[2*n+i]+=3.5*phi*inv*inv*rw[i];
          }
        }
      }
    }
  }
  if(scratch) {
    for(int t=0;t<threads;t++)
      for(size_t p=0;p<count;p++) out[p]+=scratch[(size_t)t*count+p];
    free(scratch);
  }
  return 0;
}

/* Mixed derivatives of rho_i*rho_j*phi with respect to (rho,gamma).
 * Let a_i=grad(g_i), v_i=e_rho-rho_i*(1/g_i+1/(g_i+g_j))*a_i,
 * c_i=rho_i*a_i/(g_i+g_j). Then K_ij=phi*(v_i v_j^T+c_i c_j^T).
 * Local second derivatives are already summed in the reference preparation.
 */
static inline void vv10_block(size_t n, size_t i, size_t j,
    const double *xyz, const double *omega, const double *kappa,
    const double *rho, const double *wr, const double *wg, const double *dk,
    double *rr, double *rg, double *gr, double *gg) {
  double dx=xyz[j]-xyz[i],dy=xyz[n+j]-xyz[n+i],dz=xyz[2*n+j]-xyz[2*n+i];
  double r2=dx*dx+dy*dy+dz*dz;
  double gi=omega[i]*r2+kappa[i],gj=omega[j]*r2+kappa[j];
  double ii=1/gi,ij=1/gj,is=1/(gi+gj),phi=-1.5*ii*ij*is;
  double air=rho[i]*(wr[i]*r2+dk[i]),aig=rho[i]*wg[i]*r2;
  double ajr=rho[j]*(wr[j]*r2+dk[j]),ajg=rho[j]*wg[j]*r2;
  double vir=1-(ii+is)*air,vig=-(ii+is)*aig;
  double vjr=1-(ij+is)*ajr,vjg=-(ij+is)*ajg;
  double cross=is*is;
  *rr=phi*(vir*vjr+cross*air*ajr);
  *rg=phi*(vir*vjg+cross*air*ajg);
  *gr=phi*(vig*vjr+cross*aig*ajr);
  *gg=phi*(vig*vjg+cross*aig*ajg);
}

/* Exact pair Hessian for a batch; input directions include quadrature weights.
 * Each 256-point row segment is evaluated once and reused across the batch.
 * Only four short coefficient rows are needed, not four full square tiles.
 * Scalar applications fuse evaluation/accumulation. Thread-index reductions
 * are deterministic; the row-owned fallback requires only bounded stack space.
 */
int IFDFT_vv10_hessian(size_t n, size_t nt, const double *xyz,
    const double *omega, const double *kappa, const double *rho,
    const double *wr, const double *wg, const double *dk,
    const double *qr, const double *qg, int threads, size_t scratch_limit,
    double *out, int *symmetric) {
  if(!symmetric || threads<1 || n>SIZE_MAX/(2*sizeof(double))) return -1;
  *symmetric=0;
  if(!n || !nt) return 0;
  if(nt>SIZE_MAX/(2*n*sizeof(double)) || !xyz || !omega || !kappa || !rho ||
     !wr || !wg || !dk || !qr || !qg || !out) return -1;
  #ifndef _OPENMP
  threads=1;
  #endif
  size_t blocks=(n+TILE-1)/TILE,count=2*nt*n;
  if((size_t)threads>blocks) threads=(int)blocks;
  double *scratch=NULL;
  if((size_t)threads<=scratch_limit/(count*sizeof(double)))
    scratch=calloc((size_t)threads*count,sizeof(double));
  *symmetric=scratch!=NULL;
  memset(out,0,count*sizeof(double));
  #pragma omp parallel num_threads(threads)
  {
    int tid=0;
    #ifdef _OPENMP
    tid=omp_get_thread_num();
    #endif
    double *sums=scratch?scratch+(size_t)tid*count:out;
    double krr[TILE],krg[TILE],kgr[TILE],kgg[TILE];
    #pragma omp for schedule(static,1)
    for(size_t a=0;a<blocks;a++) {
      size_t ie=(a+1)*TILE<n?(a+1)*TILE:n;
      for(size_t b=scratch?a:0;b<blocks;b++) {
        size_t je=(b+1)*TILE<n?(b+1)*TILE:n;
        for(size_t i=a*TILE;i<ie;i++) {
          size_t begin=scratch && b==a?i+1:b*TILE;
          if(nt==1) {
            double fr=0,fg=0;
            #pragma omp simd reduction(+:fr,fg)
            for(size_t j=begin;j<je;j++) {
              double rr,rg,gr,gg;
              vv10_block(n,i,j,xyz,omega,kappa,rho,wr,wg,dk,&rr,&rg,&gr,&gg);
              fr+=rr*qr[j]+rg*qg[j];fg+=gr*qr[j]+gg*qg[j];
              if(scratch) {
                sums[j]+=rr*qr[i]+gr*qg[i];
                sums[n+j]+=rg*qr[i]+gg*qg[i];
              }
            }
            sums[i]+=fr;sums[n+i]+=fg;
          } else {
            #pragma omp simd
            for(size_t j=begin;j<je;j++) {
              size_t p=j-b*TILE;
              vv10_block(n,i,j,xyz,omega,kappa,rho,wr,wg,dk,
                         krr+p,krg+p,kgr+p,kgg+p);
            }
            for(size_t t=0;t<nt;t++) {
              const double *rt=qr+t*n,*gt=qg+t*n;
              double *frt=sums+t*n,*fgt=sums+(nt+t)*n;
              double fr=0,fg=0;
              #pragma omp simd reduction(+:fr,fg)
              for(size_t j=begin;j<je;j++) {
                size_t p=j-b*TILE;
                fr+=krr[p]*rt[j]+krg[p]*gt[j];fg+=kgr[p]*rt[j]+kgg[p]*gt[j];
                if(scratch) {
                  frt[j]+=krr[p]*rt[i]+kgr[p]*gt[i];
                  fgt[j]+=krg[p]*rt[i]+kgg[p]*gt[i];
                }
              }
              frt[i]+=fr;fgt[i]+=fg;
            }
          }
          if(scratch && b==a) {
            double rr,rg,gr,gg;
            vv10_block(n,i,i,xyz,omega,kappa,rho,wr,wg,dk,&rr,&rg,&gr,&gg);
            for(size_t t=0;t<nt;t++) {
              sums[t*n+i]+=rr*qr[t*n+i]+rg*qg[t*n+i];
              sums[(nt+t)*n+i]+=gr*qr[t*n+i]+gg*qg[t*n+i];
            }
          }
        }
      }
    }
  }
  if(scratch) {
    for(int t=0;t<threads;t++)
      for(size_t p=0;p<count;p++) out[p]+=scratch[(size_t)t*count+p];
    free(scratch);
  }
  return 0;
}

/* Directional derivative of the same F/U/W pair sums used by the potential.
 * Evaluate each unordered pair once with thread-owned accumulators when the
 * budget permits, otherwise use row-owned output. Reference and trial scalars
 * are prepared outside the quadratic loop; no pair matrix, cutoff, or
 * approximate kernel is used.
 */
int IFDFT_vv10_direction(size_t n, const double *xyz, const double *omega,
    const double *kappa, const double *rw, const double *weights,
    const double *rho_t, const double *omega_t, const double *kappa_t,
    int threads, size_t scratch_limit, double *out, int *symmetric) {
  if(!xyz || !omega || !kappa || !rw || !weights || !rho_t ||
     !omega_t || !kappa_t || !out || !symmetric || threads<1 ||
     n>SIZE_MAX/(3*sizeof(double))) return -1;
  *symmetric=0;
  if(n==0) return 0;
  #ifndef _OPENMP
  threads=1;
  #endif
  size_t blocks=(n+TILE-1)/TILE, count=3*n;
  if((size_t)threads>blocks) threads=(int)blocks;
  const double *x=xyz,*y=xyz+n,*z=xyz+2*n;
  double *scratch=NULL;
  if((size_t)threads<=SIZE_MAX/(count*sizeof(double)) &&
     count*sizeof(double)*(size_t)threads<=scratch_limit)
    scratch=calloc(count*(size_t)threads,sizeof(double));
  if(scratch) {
    *symmetric=1;
    #pragma omp parallel num_threads(threads)
    {
      int tid=0;
      #ifdef _OPENMP
      tid=omp_get_thread_num();
      #endif
      double *f=scratch+(size_t)tid*count, *u=f+n, *w=u+n;
      #pragma omp for schedule(static,1)
      for(size_t a=0;a<blocks;a++) {
        size_t iend=(a+1)*TILE<n?(a+1)*TILE:n;
        for(size_t b=a;b<blocks;b++) {
          size_t jend=(b+1)*TILE<n?(b+1)*TILE:n;
          for(size_t i=a*TILE;i<iend;i++) {
            double fi=0,ui=0,wi=0;
            size_t begin=b==a?i+1:b*TILE;
            #pragma omp simd reduction(+:fi,ui,wi)
            for(size_t j=begin;j<jend;j++) {
              double dx=x[j]-x[i],dy=y[j]-y[i],dz=z[j]-z[i];
              double r2=dx*dx+dy*dy+dz*dz;
              double gi=omega[i]*r2+kappa[i],gj=omega[j]*r2+kappa[j];
              double ii=1/gi,ij=1/gj,is=1/(gi+gj), kernel=ii*ij*is;
              double dgi=omega_t[i]*r2+kappa_t[i],dgj=omega_t[j]*r2+kappa_t[j];
              double ds=dgi+dgj, log_t=dgi*ii+dgj*ij+ds*is;
              double ti=rw[j]*kernel,tj=rw[i]*kernel;
              double dti=weights[j]*rho_t[j]*kernel-ti*log_t;
              double dtj=weights[i]*rho_t[i]*kernel-tj*log_t;
              double di=dti*(ii+is)-ti*(dgi*ii*ii+ds*is*is);
              double dj=dtj*(ij+is)-tj*(dgj*ij*ij+ds*is*is);
              fi+=dti;ui+=di;wi+=di*r2;
              f[j]+=dtj;u[j]+=dj;w[j]+=dj*r2;
            }
            f[i]+=fi;u[i]+=ui;w[i]+=wi;
            if(b==a) {
              double k=kappa[i], inv=1/k, kernel=.5*inv*inv*inv;
              double t=rw[i]*kernel;
              double dt=weights[i]*rho_t[i]*kernel-3*t*kappa_t[i]*inv;
              f[i]+=dt;
              u[i]+=1.5*inv*(dt-t*kappa_t[i]*inv);
            }
          }
        }
      }
    }
    memset(out,0,count*sizeof(double));
    for(int t=0;t<threads;t++)
      for(size_t p=0;p<count;p++) out[p]+=scratch[(size_t)t*count+p];
    free(scratch);
    for(size_t i=0;i<n;i++) {
      out[i]*=-1.5; out[n+i]*=1.5; out[2*n+i]*=1.5;
    }
    return 0;
  }
  /* Exact row-owned fallback when the per-thread accumulation cannot fit. */
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(size_t i=0;i<n;i++) {
    double df=0,du=0,dw=0;
    for(size_t b=0;b<n;b+=TILE) {
      size_t end=b+TILE<n?b+TILE:n;
      #pragma omp simd reduction(+:df,du,dw)
      for(size_t j=b;j<end;j++) {
        double dx=x[j]-x[i],dy=y[j]-y[i],dz=z[j]-z[i];
        double r2=dx*dx+dy*dy+dz*dz;
        double gi=omega[i]*r2+kappa[i],gj=omega[j]*r2+kappa[j];
        double inv_i=1/gi,inv_j=1/gj,inv_sum=1/(gi+gj);
        double kernel=inv_i*inv_j*inv_sum,t=rw[j]*kernel;
        double dgi=omega_t[i]*r2+kappa_t[i];
        double dgj=omega_t[j]*r2+kappa_t[j];
        double dt=weights[j]*rho_t[j]*kernel
                  -t*(dgi*inv_i+dgj*inv_j+(dgi+dgj)*inv_sum);
        double d=dt*(inv_i+inv_sum)
                 -t*(dgi*inv_i*inv_i+(dgi+dgj)*inv_sum*inv_sum);
        df+=dt;du+=d;dw+=d*r2;
      }
    }
    out[i]=-1.5*df;
    out[n+i]=1.5*du;
    out[2*n+i]=1.5*dw;
  }
  return 0;
}

int IFDFT_vv10_pairs(size_t n, const double *xyz, const double *omega,
    const double *kappa, const double *rw, int deriv, int threads, size_t scratch_limit,
    double *out, int *symmetric) {
  if(!xyz || !omega || !kappa || !rw || !out || !symmetric || threads<1 ||
     n>SIZE_MAX/(3*sizeof(double))) return -1;
  *symmetric=0;
  if(n==0) return 0;
  #ifndef _OPENMP
  threads=1;
  #endif
  size_t blocks=(n+TILE-1)/TILE;
  if((size_t)threads>blocks) threads=(int)blocks;
  size_t count=(deriv?3:1)*n;
  double *scratch=NULL;
  if((size_t)threads<=SIZE_MAX/(count*sizeof(double)) &&
     count*sizeof(double)*(size_t)threads<=scratch_limit)
    scratch=calloc(count*(size_t)threads,sizeof(double));
  memset(out,0,count*sizeof(double));
  const double *x=xyz,*y=xyz+n,*z=xyz+2*n;
  if(scratch) {
    *symmetric=1;
    #pragma omp parallel num_threads(threads)
    {
      int tid=0;
      #ifdef _OPENMP
      tid=omp_get_thread_num();
      #endif
      double *f=scratch+(size_t)tid*count;
      double *u=deriv?f+n:NULL,*w=deriv?f+2*n:NULL;
      /* Round-robin rows balance the triangular workload deterministically. */
      #pragma omp for schedule(static,1)
      for(size_t a=0;a<blocks;a++) {
        size_t iend=(a+1)*TILE<n?(a+1)*TILE:n;
        for(size_t b=a;b<blocks;b++) {
          size_t jend=(b+1)*TILE<n?(b+1)*TILE:n;
          for(size_t i=a*TILE;i<iend;i++) {
            double fi=0,ui=0,wi=0;
            size_t begin=b==a?i+1:b*TILE;
            #pragma omp simd reduction(+:fi,ui,wi)
            for(size_t j=begin;j<jend;j++) {
              double dx=x[j]-x[i],dy=y[j]-y[i],dz=z[j]-z[i];
              double r2=dx*dx+dy*dy+dz*dz;
              double gi=omega[i]*r2+kappa[i],gj=omega[j]*r2+kappa[j],gt=gi+gj;
              double kernel=1/(gi*gj*gt);
              double ti=rw[j]*kernel,tj=rw[i]*kernel;
              fi+=ti;f[j]+=tj;
              if(deriv) {
                double di=ti*(1/gi+1/gt),dj=tj*(1/gj+1/gt);
                ui+=di;wi+=di*r2;u[j]+=dj;w[j]+=dj*r2;
              }
            }
            f[i]+=fi;
            if(deriv) {u[i]+=ui;w[i]+=wi;}
            if(b==a) {
              double k=kappa[i],t=rw[i]/(2*k*k*k);
              f[i]+=t;
              if(deriv) u[i]+=t*1.5/k;
            }
          }
        }
      }
    }
    /* Fixed thread-index order; never race or atomically update shared sums. */
    for(int t=0;t<threads;t++)
      for(size_t p=0;p<count;p++) out[p]+=scratch[(size_t)t*count+p];
    free(scratch);
  } else {
    /* Exact bounded fallback: each row owns its output, no per-thread arrays. */
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(size_t i=0;i<n;i++) {
      double fi=0,ui=0,wi=0;
      for(size_t b=0;b<n;b+=TILE) {
        size_t end=b+TILE<n?b+TILE:n;
        #pragma omp simd reduction(+:fi,ui,wi)
        for(size_t j=b;j<end;j++) {
          double dx=x[j]-x[i],dy=y[j]-y[i],dz=z[j]-z[i];
          double r2=dx*dx+dy*dy+dz*dz;
          double gi=omega[i]*r2+kappa[i],gj=omega[j]*r2+kappa[j],gt=gi+gj;
          double t=rw[j]/(gi*gj*gt);
          fi+=t;
          if(deriv) {double d=t*(1/gi+1/gt);ui+=d;wi+=d*r2;}
        }
      }
      out[i]=fi;
      if(deriv) {out[n+i]=ui;out[2*n+i]=wi;}
    }
  }
  for(size_t i=0;i<n;i++) out[i]*=-1.5;
  return 0;
}
