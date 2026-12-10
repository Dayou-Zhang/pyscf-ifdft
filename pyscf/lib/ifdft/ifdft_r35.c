/* ML26 Rung3.5 expressions, matching functionals/ml26.py.
 * The original formulas are adapted from pyscf-r35dft (Apache-2.0).
 * No fast-math: floor branches and signed eta are part of the functional. */
#include "ifdft_kernels.h"
#include <math.h>
#include <assert.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define PI 3.141592653589793238462643383279502884
/* NGA and e35 share this floor. The caller supplies the ELF floor. */
#define R35_DENSITY_FLOOR 1e-10
typedef struct { double v, d[6]; } jet;
static inline jet constant(double v) { jet a = {v, {0,0,0,0,0,0}}; return a; }
static inline jet add(jet a, jet b) {
  a.v += b.v; for(int k=0;k<6;k++) a.d[k] += b.d[k]; return a;
}
static inline jet scale(jet a, double b) {
  a.v *= b; for(int k=0;k<6;k++) a.d[k] *= b; return a;
}
static inline jet mul(jet a, jet b) {
  jet c; c.v=a.v*b.v;
  for(int k=0;k<6;k++) c.d[k]=a.d[k]*b.v+a.v*b.d[k]; return c;
}
static inline jet divide(jet a, jet b) {
  jet c; c.v=a.v/b.v;
  for(int k=0;k<6;k++) c.d[k]=(a.d[k]*b.v-a.v*b.d[k])/(b.v*b.v); return c;
}
static inline jet gate(jet a) {
  jet c; c.v=.5*(1-erf(a.v)); double d=-exp(-a.v*a.v)/sqrt(PI);
  for(int k=0;k<6;k++) c.d[k]=d*a.d[k]; return c;
}
static inline double poly_value(double a, const double *c) {
  double p=c[4]; for(int k=3;k>=0;k--) p=p*a+c[k]; return p;
}
static const double lc[5]={-.170265960,.32610431,0,.173830277,-.337808383};
static const double bc[5]={0,-.002379857,2.026450260,-.943023593,-4.195668115};

/* Value and first/second ELF partials of a polynomial, shared by all betas. */
static void poly_partials(double elf, double slope, const double *c, double *out) {
  double x=1+slope*elf, v=c[4], d=0, dd=0;
  for(int k=3;k>=0;k--) { dd=dd*x+2*d; d=d*x+v; v=v*x+c[k]; }
  out[0]=v; out[1]=slope*d; out[2]=slope*slope*dd;
}

/* Prepared layouts: six original values + two polynomial values, or the
 * original 19 value/gradient fields + two (value, ELF first, ELF second) triples. */
#define R35_VALUE_STRIDE 8
#define R35_DERIV_STRIDE 25

int IFDFT_r35_prepare(size_t n, const double *rho, double elf_density_floor,
    int deriv, int threads, double *out) {
  if(!rho || !out || threads<1 || (deriv!=0 && deriv!=1)) return -1;
  const size_t stride=deriv?R35_DERIV_STRIDE:R35_VALUE_STRIDE;
  const double ctl=.3*pow(6*PI*PI,2./3.);
  #pragma omp parallel for num_threads(threads) schedule(static) if(n>256)
  for(size_t p=0;p<2*n;p++) {
    size_t s=p/n, i=p%n; const double *r=rho+s*7*n;
    double nr=r[i], density=fmax(nr,R35_DENSITY_FLOOR), na=nr>R35_DENSITY_FLOOR;
    double gx=r[n+i],gy=r[2*n+i],gz=r[3*n+i];
    double rawp=gx*gx+gy*gy+gz*gz, pp=fmax(rawp,1e-12);
    double n13=pow(density,1./3.), n23=pow(density,2./3.), n43=pow(density,4./3.);
    double x=pow(pp,.75)/(density*density), tau=fmax(r[5*n+i],1e-10);
    double elf_n=fmax(nr,elf_density_floor), elf_na=nr>elf_density_floor;
    double a=tau-rawp/(8*elf_n), denom=ctl*pow(elf_n,5./3.);
    double q=a/denom, elf=1/(1+q*q); double *b=out+p*stride;
    if(!deriv) { b[0]=density;b[1]=n13;b[2]=n23;b[3]=n43;b[4]=x;b[5]=elf;
      b[6]=poly_value(1-elf,lc);b[7]=poly_value(1-2*elf,bc);continue; }
    b[0]=density;b[1]=na;b[2]=n13;b[3]=n23;b[4]=n43;b[5]=x;
    b[6]=-2*x/density*na;
    double grad[3]={gx,gy,gz};
    for(int k=0;k<3;k++) b[7+k]=1.5*x/pp*grad[k]*(rawp>1e-12);
    b[10]=b[11]=0;b[12]=elf;
    double fac=2*q*elf*elf;
    b[13]=fac*(rawp/(8*elf_n*elf_n)*elf_na-a*(5./3.)/elf_n*elf_na)/denom;
    for(int k=0;k<3;k++) b[14+k]=fac*(-grad[k]/(4*elf_n))/denom;
    b[17]=fac*(r[5*n+i]>1e-10)/denom;b[18]=0;
    poly_partials(elf,-1,lc,b+19); poly_partials(elf,-2,bc,b+22);
  }
  return 0;
}

int IFDFT_r35_eval(size_t n, const double *base, const double *eta,
    double beta, double nga_b10, int deriv, int threads, double *local, double *b05,
    double *dlocal, double *db05) {
  if(!base || !eta || !local || !b05 || beta<=0 || threads<1 ||
     (deriv!=0 && deriv!=1) || (deriv && (!dlocal || !db05))) return -1;
  const double a01=pow(4*PI/3,2./3.), yf=a01/beta;
  const double cl=-.75*pow(6/PI,1./3.);
  const double sf=pow(beta,-.5)*pow(4*PI/3,1./3.), ymax=pow(256./3.,1./3.);
  #pragma omp parallel for num_threads(threads) schedule(static) if(n>256)
  for(size_t i=0;i<n;i++) {
    if(!deriv) {
      double den[2],ee[2],fn[2],sd[2],factor=0;
      for(int s=0;s<2;s++) {
        const double *b=base+(s*n+i)*R35_VALUE_STRIDE;
        double x=b[4],y=yf*b[2],e=-b[2]*pow(fmax(fabs(eta[s*n+i]),1e-10),4./3.);
        double enga=cl*b[3]*y*(a01+4.869*x)/
            (1e-22+1+1.3493*x+nga_b10*y+3.642*x*y+.889355*y*y+.06202*x*x*y*y);
        den[s]=b[0];ee[s]=e;
        fn[s]=.5*(1-erf(5*((e-2e-6)/(fmin(enga,-1e-10)-1e-6)-.6)));
        sd[s]=.5*(1-erf(sf*b[1]-ymax));
        local[s*n+i]=(enga-e)*sd[s]*b[6];
        factor+=b[7];
      }
      b05[i]=.5*fn[0]*fn[1]*(ee[0]*den[1]/den[0]+ee[1]*den[0]/den[1])*sd[0]*sd[1]*factor;
      continue;
    }
    jet density[2],e35[2],fn[2],sd[2],bf[2];
    for(int s=0;s<2;s++) {
      const double *b=base+(s*n+i)*R35_DERIV_STRIDE;
      jet nr=constant(b[0]);nr.d[0]=b[1];density[s]=nr;
      jet n23=constant(b[3]);n23.d[0]=(2./3.)*b[3]/b[0]*b[1];
      jet n43=constant(b[4]);n43.d[0]=(4./3.)*b[2]*b[1];
      jet n13=constant(b[2]);n13.d[0]=(1./3.)*b[2]/b[0]*b[1];
      jet x=constant(b[5]); for(int k=0;k<6;k++) x.d[k]=b[6+k];
      jet lp=constant(b[19]), bp=constant(b[22]);
      for(int k=0;k<6;k++) {
        lp.d[k]=-b[20]*b[13+k]; bp.d[k]=-b[23]*b[13+k];
      }
      double eraw=eta[s*n+i], ea=fmax(fabs(eraw),1e-10);
      jet ep=constant(pow(ea,4./3.));
      ep.d[5]=(fabs(eraw)>1e-10)?(4./3.)*pow(ea,1./3.)*copysign(1,eraw):0;
      e35[s]=scale(mul(n23,ep),-1);
      jet y=scale(n23,yf), xy=mul(x,y);
      jet denominator=add(constant(1e-22+1),scale(x,1.3493));
      denominator=add(denominator,scale(y,nga_b10));
      denominator=add(denominator,scale(xy,3.642));
      denominator=add(denominator,scale(mul(y,y),.889355));
      denominator=add(denominator,scale(mul(xy,xy),.06202));
      jet enga=scale(mul(n43,divide(mul(y,add(constant(a01),scale(x,4.869))),denominator)),cl);
      jet norm=enga.v < -1e-10 ? enga : constant(-1e-10);
      jet n35=divide(add(e35[s],constant(-2e-6)),add(norm,constant(-1e-6)));
      fn[s]=gate(scale(add(n35,constant(-.6)),5));
      sd[s]=gate(add(scale(n13,sf),constant(-ymax)));
      jet val=mul(mul(add(enga,scale(e35[s],-1)),sd[s]),lp);
      local[s*n+i]=val.v;
      for(int k=0;k<6;k++) dlocal[(s*6+k)*n+i]=val.d[k];
      bf[s]=bp;
    }
    for(int s=0;s<2;s++) {
      jet na=s==0?density[0]:constant(density[0].v);
      jet nb=s==1?density[1]:constant(density[1].v);
      jet ea=s==0?e35[0]:constant(e35[0].v);
      jet eb=s==1?e35[1]:constant(e35[1].v);
      jet eb1=add(divide(mul(ea,nb),na),divide(mul(eb,na),nb));
      jet fa=s==0?fn[0]:constant(fn[0].v), fb=s==1?fn[1]:constant(fn[1].v);
      jet sa=s==0?sd[0]:constant(sd[0].v), sb=s==1?sd[1]:constant(sd[1].v);
      jet factor=add(bf[s],constant(bf[1-s].v));
      jet value=scale(mul(mul(mul(mul(mul(fa,fb),eb1),sa),sb),factor),.5);
      if(s==0) b05[i]=value.v;
      for(int k=0;k<6;k++) db05[(s*6+k)*n+i]=value.d[k];
    }
  }
  return 0;
}

/* Analytic forward-over-reverse directional differentiation. Each scalar
 * expression stores its local first and second partials at the reference.
 * Building this small, point-local graph once amortizes all transcendental
 * functions over the trial batch. No finite steps or full Hessians are used.
 * Both spins share the graph, so B05 mixed-spin curvature is retained. */
#define R35_NODES 256
typedef struct {
  double v, da, db, daa, dab, dbb;
  int a, b;
} r35_node;
typedef struct { r35_node node[R35_NODES]; int count; } r35_graph;

static int r35_leaf(r35_graph *g, double v) {
  assert(g->count < R35_NODES);
  int i=g->count++;
  g->node[i]=(r35_node){v,0,0,0,0,0,-1,-1};
  return i;
}
static int r35_unary(r35_graph *g, int a, double v, double d, double dd) {
  int i=r35_leaf(g,v);
  g->node[i].a=a; g->node[i].da=d; g->node[i].daa=dd;
  return i;
}
static int r35_affine(r35_graph *g, int a, double scale, double shift) {
  return r35_unary(g,a,scale*g->node[a].v+shift,scale,0);
}
static int r35_add(r35_graph *g, int a, int b) {
  int i=r35_leaf(g,g->node[a].v+g->node[b].v);
  g->node[i].a=a; g->node[i].b=b;
  g->node[i].da=g->node[i].db=1;
  return i;
}
static int r35_mul(r35_graph *g, int a, int b) {
  int i=r35_leaf(g,g->node[a].v*g->node[b].v);
  g->node[i].a=a; g->node[i].b=b;
  g->node[i].da=g->node[b].v; g->node[i].db=g->node[a].v;
  g->node[i].dab=1;
  return i;
}
/* Passing a prepared value reuses beta-independent powers from r35_prepare. */
static int r35_power_value(r35_graph *g, int a, double power, double value) {
  double d=power*value/g->node[a].v;
  return r35_unary(g,a,value,d,(power-1)*d/g->node[a].v);
}
static int r35_div(r35_graph *g, int a, int b) {
  int inv=r35_power_value(g,b,-1,1/g->node[b].v);
  return r35_mul(g,a,inv);
}
static int r35_gate(r35_graph *g, int a) {
  double x=g->node[a].v, d=-exp(-x*x)/sqrt(PI);
  return r35_unary(g,a,.5*(1-erf(x)),d,-2*x*d);
}
static int r35_floor(r35_graph *g, int a, double floor) {
  return g->node[a].v > floor ? a : r35_leaf(g,floor);
}

static void r35_reverse(const r35_graph *g, int output, double *adjoint) {
  memset(adjoint,0,g->count*sizeof(double));
  adjoint[output]=1;
  for(int j=g->count-1;j>=0;j--) {
    const r35_node *v=g->node+j;
    if(v->a>=0) adjoint[v->a]+=adjoint[j]*v->da;
    if(v->b>=0) adjoint[v->b]+=adjoint[j]*v->db;
  }
}

static void r35_reverse_direction(const r35_graph *g, const double *adjoint,
    const double *tangent, double *hvp) {
  memset(hvp,0,g->count*sizeof(double));
  for(int j=g->count-1;j>=0;j--) {
    const r35_node *v=g->node+j;
    double ta=v->a>=0?tangent[v->a]:0, tb=v->b>=0?tangent[v->b]:0;
    if(v->a>=0) hvp[v->a]+=hvp[j]*v->da+adjoint[j]*(v->daa*ta+v->dab*tb);
    if(v->b>=0) hvp[v->b]+=hvp[j]*v->db+adjoint[j]*(v->dab*ta+v->dbb*tb);
  }
}

/* Lazy beta-independent curvature of x and ELF in (n,gx,gy,gz,tau).
 * Store symmetric lower triangles (15 doubles each), never full feature
 * Hessians. Energy and first-derivative calculations do not call this. */
int IFDFT_r35_prepare_curvature(size_t n, const double *rho, const double *base,
    double elf_density_floor, int threads, double *out) {
  if(!rho || !base || !out || threads<1) return -1;
  const double ctl=.3*pow(6*PI*PI,2./3.);
  #pragma omp parallel for num_threads(threads) schedule(static) if(n>256)
  for(size_t p=0;p<2*n;p++) {
    size_t s=p/n, i=p%n;
    const double *r=rho+s*7*n, *b=base+p*R35_DERIV_STRIDE;
    double grad[3]={r[n+i],r[2*n+i],r[3*n+i]};
    double rawp=grad[0]*grad[0]+grad[1]*grad[1]+grad[2]*grad[2];
    double pp=fmax(rawp,1e-12), pa=rawp>1e-12;
    double m=fmax(r[i],elf_density_floor), ma=r[i]>elf_density_floor;
    double tau=fmax(r[5*n+i],1e-10), ta=r[5*n+i]>1e-10;
    double a=tau-rawp/(8*m), denom=ctl*pow(m,5./3.), q=a/denom;
    double qd[5]={(rawp/(8*m*m)-(5./3.)*a/m)*ma/denom,
      -grad[0]/(4*m*denom),-grad[1]/(4*m*denom),-grad[2]/(4*m*denom),ta/denom};
    double ep=-2*q*b[12]*b[12], epp=(8*q*q*b[12]-2)*b[12]*b[12];
    double *hx=out+p*30, *he=hx+15;
    int index=0;
    for(int j=0;j<5;j++) for(int k=0;k<=j;k++,index++) {
      double xjk=0, qjk=0;
      if(j==0) {
        xjk=6*b[5]/(b[0]*b[0])*b[1];
        qjk=((40./9.)*a/(m*m)-(2./3.)*rawp/(m*m*m))*ma/denom;
      } else if(k==0) {
        xjk=-2*b[6+j]/b[0]*b[1];
        qjk=j==4 ? -(5./3.)*ta*ma/(m*denom)
                      : (2./3.)*grad[j-1]*ma/(m*m*denom);
      } else if(j<4) {
        xjk=pa*(1.5*b[5]/pp*(j==k)-.75*b[5]/(pp*pp)*grad[j-1]*grad[k-1]);
        qjk=j==k ? -1/(4*m*denom) : 0;
      }
      hx[index]=xjk; he[index]=epp*qd[j]*qd[k]+ep*qjk;
    }
  }
  return 0;
}

int IFDFT_r35_direction(size_t n, size_t ntrial, const double *base,
    const double *curvature, const double *rho, const double *directions,
    double beta, double nga_b10, int threads, double *dlocal, double *db05) {
  if(!base || !curvature || !rho || !directions || !dlocal || !db05 ||
     !isfinite(beta) || beta<=0 || threads<1) return -1;
  const double a01=pow(4*PI/3,2./3.);
  const double cl=-.75*pow(6/PI,1./3.), yf=a01/beta;
  const double sf=pow(beta,-.5)*pow(4*PI/3,1./3.), ymax=pow(256./3.,1./3.);
  const int slots[6]={0,1,2,3,5,6};
  #pragma omp parallel for num_threads(threads) schedule(static) if(n>256)
  for(size_t i=0;i<n;i++) {
    r35_graph g; g.count=0;
    int inputs[2][4], density[2], e35[2], fn[2], sd[2], bf[2], local[2];
    for(int s=0;s<2;s++) {
      const double *r=rho+s*7*n, *b=base+(s*n+i)*R35_DERIV_STRIDE;
      /* The common nonlinear map has already been differentiated once.
       * Only (raw density, x, ELF, eta) enter this beta-dependent graph. */
      inputs[s][0]=r35_leaf(&g,r[i]);
      inputs[s][1]=r35_leaf(&g,b[5]);
      inputs[s][2]=r35_leaf(&g,b[12]);
      inputs[s][3]=r35_leaf(&g,r[6*n+i]);
      int nr=r35_floor(&g,inputs[s][0],R35_DENSITY_FLOOR); density[s]=nr;
      int n13=r35_power_value(&g,nr,1./3.,b[2]);
      int n23=r35_power_value(&g,nr,2./3.,b[3]);
      int n43=r35_power_value(&g,nr,4./3.,b[4]);
      int x=inputs[s][1], elf=inputs[s][2];
      double eraw=r[6*n+i];
      int eta=fabs(eraw)>1e-10 ? r35_affine(&g,inputs[s][3],copysign(1,eraw),0)
                                      : r35_leaf(&g,1e-10);
      int ep=r35_power_value(&g,eta,4./3.,pow(g.node[eta].v,4./3.));
      e35[s]=r35_affine(&g,r35_mul(&g,n23,ep),-1,0);
      int y=r35_affine(&g,n23,yf,0), xy=r35_mul(&g,x,y);
      int den=r35_affine(&g,x,1.3493,1e-22+1);
      den=r35_add(&g,den,r35_affine(&g,y,nga_b10,0));
      den=r35_add(&g,den,r35_affine(&g,xy,3.642,0));
      den=r35_add(&g,den,r35_affine(&g,r35_mul(&g,y,y),.889355,0));
      den=r35_add(&g,den,r35_affine(&g,r35_mul(&g,xy,xy),.06202,0));
      int num=r35_mul(&g,y,r35_affine(&g,x,4.869,a01));
      int enga=r35_affine(&g,r35_mul(&g,n43,r35_div(&g,num,den)),cl,0);
      int norm=g.node[enga].v < -1e-10 ? enga : r35_leaf(&g,-1e-10);
      int n35=r35_div(&g,r35_affine(&g,e35[s],1,-2e-6),r35_affine(&g,norm,1,-1e-6));
      fn[s]=r35_gate(&g,r35_affine(&g,n35,5,-3));
      sd[s]=r35_gate(&g,r35_affine(&g,n13,sf,-ymax));
      int fit=r35_mul(&g,r35_add(&g,enga,r35_affine(&g,e35[s],-1,0)),sd[s]);
      local[s]=r35_mul(&g,fit,r35_unary(&g,elf,b[19],b[20],b[21]));
      bf[s]=r35_unary(&g,elf,b[22],b[23],b[24]);
    }
    int eb1=r35_add(&g,r35_div(&g,r35_mul(&g,e35[0],density[1]),density[0]),
                       r35_div(&g,r35_mul(&g,e35[1],density[0]),density[1]));
    int b05=r35_affine(&g,r35_mul(&g,fn[0],fn[1]),.5,0);
    b05=r35_mul(&g,b05,eb1);
    b05=r35_mul(&g,b05,sd[0]); b05=r35_mul(&g,b05,sd[1]);
    b05=r35_mul(&g,b05,r35_add(&g,bf[0],bf[1]));
    int local_sum=r35_add(&g,local[0],local[1]);
    double local_adj[R35_NODES], b05_adj[R35_NODES];
    double tangent[R35_NODES], hl[R35_NODES], hb[R35_NODES];
    r35_reverse(&g,local_sum,local_adj); r35_reverse(&g,b05,b05_adj);
    for(size_t t=0;t<ntrial;t++) {
      memset(tangent,0,g.count*sizeof(double));
      double hxv[2][5]={{0}}, hev[2][5]={{0}};
      for(int s=0;s<2;s++) {
        const double *b=base+(s*n+i)*R35_DERIV_STRIDE;
        const double *h=curvature+(s*n+i)*30;
        double v[5];
        for(int k=0;k<5;k++) v[k]=directions[((t*2+s)*7+slots[k])*n+i];
        tangent[inputs[s][0]]=v[0];
        tangent[inputs[s][3]]=directions[((t*2+s)*7+6)*n+i];
        for(int k=0;k<5;k++) {
          tangent[inputs[s][1]]+=b[6+k]*v[k];
          tangent[inputs[s][2]]-=b[13+k]*v[k];
        }
        int index=0;
        for(int j=0;j<5;j++) for(int k=0;k<=j;k++,index++) {
          hxv[s][j]+=h[index]*v[k]; hev[s][j]+=h[15+index]*v[k];
          if(j!=k) { hxv[s][k]+=h[index]*v[j]; hev[s][k]+=h[15+index]*v[j]; }
        }
      }
      for(int j=0;j<g.count;j++) {
        const r35_node *v=g.node+j;
        if(v->a>=0) tangent[j]=v->da*tangent[v->a];
        if(v->b>=0) tangent[j]+=v->db*tangent[v->b];
      }
      r35_reverse_direction(&g,local_adj,tangent,hl);
      r35_reverse_direction(&g,b05_adj,tangent,hb);
      for(int s=0;s<2;s++) {
        const double *b=base+(s*n+i)*R35_DERIV_STRIDE;
        int nr=inputs[s][0], x=inputs[s][1], elf=inputs[s][2], eta=inputs[s][3];
        for(int k=0;k<6;k++) {
          size_t out=((t*2+s)*6+k)*n+i;
          if(k==5) { dlocal[out]=hl[eta]; db05[out]=hb[eta]; continue; }
          /* J^T H J v + sum_a gradient_a H(map_a) v. */
          dlocal[out]=(k==0?hl[nr]:0)+b[6+k]*hl[x]-b[13+k]*hl[elf]
            +local_adj[x]*hxv[s][k]+local_adj[elf]*hev[s][k];
          db05[out]=(k==0?hb[nr]:0)+b[6+k]*hb[x]-b[13+k]*hb[elf]
            +b05_adj[x]*hxv[s][k]+b05_adj[elf]*hev[s][k];
        }
      }
    }
  }
  return 0;
}
