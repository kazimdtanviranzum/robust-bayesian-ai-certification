"""S7(a2): NTDS certification vs mission horizon; memory-light."""
import numpy as np, sys
from scipy.special import gammaln
OUT="/home/claude/work/ress"; res=open(f"{OUT}/N1c.txt","w")
def log(s):
    print(s); res.write(str(s)+"\n"); res.flush(); sys.stdout.flush()

intervals=np.array([9,12,11,4,7,2,5,8,5,7,1,6,1,9,4,1,3,3,6,1,11,33,7,91,2,1],float)
t=np.cumsum(intervals); n=len(t); T=t[-1]
def gamma_logpdf(x,mean,cv):
    k=1.0/cv**2; r=k/mean
    return k*np.log(r)-gammaln(k)+(k-1)*np.log(x)-r*x
def trapw(g):
    w=np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2; w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w
NA=NB=300
a_grid=np.linspace(26.01,220.,NA); b_grid=np.linspace(1e-4,0.06,NB)
A,B=np.meshgrid(a_grid,b_grid,indexing="ij"); W2=np.outer(trapw(a_grid),trapw(b_grid))
LL=n*np.log(A)+n*np.log(B)-B*t.sum()-A*(1-np.exp(-B*T))
mu_a=[30.,50.,90.]; cv_a=[0.5,1.0]; mu_b=[0.005,0.012,0.025]; cv_b=[0.5,1.0,2.0]
NOM=(50.,1.0,0.012,1.0)
keys54=[(ma,ca,mb,cb) for ma in mu_a for ca in cv_a for mb in mu_b for cb in cv_b]
keys18=[k for k in keys54 if k[3]==1.0]
narrow=[(ma,1.0,mb,1.0) for ma in [40.,60.] for mb in [0.008,0.018]]
wide=[(ma,ca,mb,cb) for ma in [30.,50.,90.,140.] for ca in [0.5,1.0,1.5]
      for mb in [0.003,0.012,0.025] for cb in [1.0]] + \
     [(ma,ca,mb,cb) for ma in [30.,90.,140.] for ca in [0.5,1.0] for mb in [0.003,0.025] for cb in [0.5,2.0]]
P={}
for k in set(keys54+narrow+wide):
    ma,ca,mb,cb=k
    lp=LL+gamma_logpdf(A,ma,ca)+gamma_logpdf(B,mb,cb); lp-=lp.max()
    p=np.exp(lp); p/=(p*W2).sum(); P[k]=p
log(f"posteriors: {len(P)} members (18={len(keys18)}, 54={len(keys54)}, narrow={len(narrow)}, wide={len(wide)})")

xs=np.arange(0.,3000.+1e-9,5.)
def R_curve(p,tau,chunk=40):
    c=np.exp(-B*T)*(1-np.exp(-B*tau)); pw=p*W2; out=np.empty(len(xs))
    for s in range(0,len(xs),chunk):
        xx=xs[s:s+chunk]
        f=np.exp(-A[...,None]*c[...,None]*np.exp(-B[...,None]*xx[None,None,:]))
        out[s:s+chunk]=np.tensordot(pw,f,axes=([0,1],[0,1]))
    return out
def fx(c,th):
    i=np.where(c>=th)[0]; return xs[i[0]] if len(i) else np.inf

CACHE={}
def env(keys,tau):
    return np.min([CACHE.setdefault((k,tau),R_curve(P[k],tau)) for k in keys],axis=0)

log("\n=== certification vs mission horizon tau ===")
for tau in [5.,10.,20.,30.,60.]:
    Rn=CACHE.setdefault((NOM,tau),R_curve(P[NOM],tau))
    R18=env(keys18,tau); R54=env(keys54,tau)
    o=[f"  tau={tau:4.0f}d  R_now: nom={Rn[0]:.4f} rob18={R18[0]:.4f}"]
    for r0 in [0.5,0.8,0.9]:
        o.append(f" | r0={r0}: nom={fx(Rn,r0):6.0f} rob18={fx(R18,r0):6.0f} rob54={fx(R54,r0):6.0f}")
    log("".join(o))

log("\n=== nested credal sets at tau=60 (Table 5 replication + 54-set) ===")
tau=60.
Rn=CACHE[(NOM,tau)]; Rna=env(narrow,tau); R18=env(keys18,tau); R54=env(keys54,tau); Rw=env(wide,tau)
for r0 in [0.5,0.6,0.7,0.8,0.9]:
    log(f"  r0={r0}: nominal={fx(Rn,r0):6.0f} narrow(4)={fx(Rna,r0):6.0f} baseline18={fx(R18,r0):6.0f} "
        f"extended54={fx(R54,r0):6.0f} wide({len(wide)})={fx(Rw,r0):6.0f}")

log("\n=== extrapolation diagnostics (fraction of horizon beyond observed range) ===")
for x in [905.,1065.,1600.,1265.,1890.,1910.]:
    log(f"  x={x:5.0f}d -> T+x={T+x:5.0f}d = {(T+x)/T:.1f}x the 250-day observation window; "
        f"{100*x/(T+x):.0f}% of the horizon is extrapolation")
res.close(); print("N1c DONE")
