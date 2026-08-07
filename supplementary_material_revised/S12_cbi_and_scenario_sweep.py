"""S7(e): (e1) conservative Bayesian inference (CBI) head-to-head comparison
          (e2) extended scenario sweep: activation time, dormant detection rate,
               campaign duration, dormant fault content."""
import numpy as np, sys
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
OUT="/home/claude/work/ress"; res=open(f"{OUT}/N5.txt","w")
def log(s):
    print(s); res.write(str(s)+"\n"); res.flush(); sys.stdout.flush()

# =============== (e1) CBI ===============
# Theta = expected failures in a mission of length tau if released now; R = exp(-Theta).
# Partial prior knowledge: P(Theta <= eps) >= theta_c.  Evidence: failure-free
# operation of length s (units of tau).  Worst-case (least favourable) prior is a
# two-point distribution; we minimise the posterior mean of R over the free atom.
def cbi_lower_R(eps, theta_c, u):
    """u = s/tau = failure-free exposure expressed in mission units."""
    def obj(z):
        z = max(z, eps)
        num = theta_c*np.exp(-eps*(1+u)) + (1-theta_c)*np.exp(-z*(1+u))
        den = theta_c*np.exp(-eps*u)     + (1-theta_c)*np.exp(-z*u)
        return num/den
    zs = np.concatenate([np.linspace(eps, eps+50, 4000), np.array([1e3, 1e4])])
    return float(np.min([obj(z) for z in zs]))

log("=== (e1) conservative Bayesian inference: required failure-free exposure ===")
log("    (exposure expressed as a multiple of the mission horizon tau)")
for theta_c in [0.5, 0.9]:
    for eps in [0.05, 0.10, 0.20]:
        row=[f"  theta_c={theta_c:.1f} eps={eps:.2f}:"]
        for r0 in [0.8, 0.9]:
            lo, hi = 0.0, 400.0
            if cbi_lower_R(eps, theta_c, hi) < r0:
                row.append(f" r0={r0}: not attainable within 400*tau")
            else:
                for _ in range(60):
                    mid=(lo+hi)/2
                    if cbi_lower_R(eps, theta_c, mid) >= r0: hi=mid
                    else: lo=mid
                row.append(f" r0={r0}: u*={hi:7.2f}tau -> {hi*100:7.0f} h (tau=100)")
        log("".join(row))
log("  Reference points from the tempered robust rule on the representative campaign:")
log("    r0=0.80 -> 675 h; r0=0.90 -> 1100 h; oracle at r0=0.80 -> 785 h")
log("  NTDS (tau=60 d): tempered/robust rule r0=0.8 -> 1265 d; r0=0.9 -> 1890 d")
for theta_c in [0.5,0.9]:
    for eps in [0.05,0.1,0.2]:
        outs=[]
        for r0 in [0.8,0.9]:
            lo,hi=0.,400.
            if cbi_lower_R(eps,theta_c,hi)<r0: outs.append(f" r0={r0}: >400tau"); continue
            for _ in range(60):
                mid=(lo+hi)/2
                if cbi_lower_R(eps,theta_c,mid)>=r0: hi=mid
                else: lo=mid
            outs.append(f" r0={r0}: {hi*60:7.0f} d")
        log(f"    NTDS theta_c={theta_c} eps={eps}:"+"".join(outs))

# =============== (e2) extended scenario sweep ===============
def gamma_logpdf(x,mean,cv):
    k=1.0/cv**2; r=k/mean
    return k*np.log(r)-gammaln(k)+(k-1)*np.log(x)-r*x
def trapw(g):
    w=np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2; w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w
NA=NB=200
ag=np.linspace(1.,220.,NA); bg=np.linspace(5e-4,0.12,NB)
A,B=np.meshgrid(ag,bg,indexing="ij"); W2=np.outer(trapw(ag),trapw(bg))
logA,logB=np.log(A),np.log(B)
NOM=(45.,0.5,0.03)
priors=[(ma,ca,mb) for ma in [45.,70.,110.] for ca in [0.5,1.0] for mb in [0.003,0.01,0.03]]
PRG={pr:gamma_logpdf(A,pr[0],pr[1])+gamma_logpdf(B,pr[2],1.0) for pr in priors}
PRG[NOM]=gamma_logpdf(A,45.,0.5)+gamma_logpdf(B,0.03,1.0)
PRS=np.stack([PRG[p] for p in priors])
etas=[0.2,0.5,1.0]

a1t,b1t=38.0,0.030
def simulate(rg,a2,b2,tc,T):
    lam_max=a1t*b1t+a2*b2+1e-12; out=[];s=0.0
    while True:
        s+=rg.exponential(1.0/lam_max)
        if s>T: break
        lam=a1t*b1t*np.exp(-b1t*s)+(a2*b2*np.exp(-b2*(s-tc)) if s>tc else 0.0)
        if rg.uniform()<lam/lam_max: out.append(s)
    return np.array(out)

def run_cell(a2,b2,tc,T,N,seed):
    rg=np.random.default_rng(seed)
    truth=a1t*np.exp(-b1t*T)+(a2*np.exp(-b2*(T-tc)) if T>tc else a2)
    resid=A*np.exp(-B*T); rw=resid*W2; mGO=1-np.exp(-B*T)
    vn=[];vp=[];vt=[]
    for _ in range(N):
        tm=simulate(rg,a2,b2,tc,T)
        n=len(tm)
        if n==0: continue
        ll=n*logA+n*logB-B*tm.sum()-A*mGO
        lp=ll+PRG[NOM]; lp-=lp.max(); p=np.exp(lp)
        vn.append((p*rw).sum()/(p*W2).sum())
        best_p=-np.inf; best_t=-np.inf
        for e in etas:
            LP=e*ll[None]+PRS; LP-=LP.max(axis=(1,2),keepdims=True); P=np.exp(LP)
            m=((P*rw).sum(axis=(1,2))/(P*W2).sum(axis=(1,2))).max()
            if e==1.0: best_p=max(best_p,m)
            best_t=max(best_t,m)
        vp.append(best_p); vt.append(best_t)
    vn,vp,vt=map(np.array,(vn,vp,vt))
    def cr(v):
        c=np.mean(v>=truth); return 100*c, 100*np.sqrt(c*(1-c)/len(v))
    return truth,len(vn),cr(vn),cr(vp),cr(vt),vt.mean()

log("\n=== (e2) extended scenario sweep (conservatism rate with Monte Carlo SE) ===")
log(f"{'scenario':40s} {'truth':>6} {'N':>4} {'nominal':>14} {'prior-rob':>14} {'tempered':>14} {'mean up':>8}")
cells=[("baseline a2=22 tc=120 b2=0.0035 T=300",22.,0.0035,120.,300.),
       ("activation early: tc=60",22.,0.0035,60.,300.),
       ("activation late: tc=180",22.,0.0035,180.,300.),
       ("activation very late: tc=240",22.,0.0035,240.,300.),
       ("slow dormant mode: b2=0.0015",22.,0.0015,120.,300.),
       ("fast dormant mode: b2=0.0080",22.,0.0080,120.,300.),
       ("short campaign: T=200",22.,0.0035,120.,200.),
       ("long campaign: T=450",22.,0.0035,120.,450.),
       ("small dormant mode: a2=6",6.,0.0035,120.,300.),
       ("large dormant mode: a2=36",36.,0.0035,120.,300.),
       ("correctly specified: a2=0",0.,0.0035,120.,300.)]
N=60
for i,(nm,a2,b2,tc,T) in enumerate(cells):
    truth,nn,cn,cp,ct,mu=run_cell(a2,b2,tc,T,N,3000+i)
    log(f"{nm:40s} {truth:6.2f} {nn:4d} {cn[0]:6.1f}+-{cn[1]:4.1f}% {cp[0]:6.1f}+-{cp[1]:4.1f}% "
        f"{ct[0]:6.1f}+-{ct[1]:4.1f}% {mu:8.2f}")
res.close(); print("N5 DONE")
