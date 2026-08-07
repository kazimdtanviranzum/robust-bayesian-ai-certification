"""S7(c): (c1) a structurally richer model-class member (two-mode change-point NHPP)
          (c2) the price of tempering when the model is correctly specified (a2 = 0)."""
import numpy as np, sys
from scipy.special import gammaln
OUT="/home/claude/work/ress"; res=open(f"{OUT}/N3.txt","w")
def log(s):
    print(s); res.write(str(s)+"\n"); res.flush(); sys.stdout.flush()

a1t,b1t,b2t,tct,T = 38.0,0.030,0.0035,120.0,300.0
def simulate(rg,a2):
    lam_max=a1t*b1t+a2*b2t+1e-12; out=[];s=0.0
    while True:
        s+=rg.exponential(1.0/lam_max)
        if s>T: break
        lam=a1t*b1t*np.exp(-b1t*s)+(a2*b2t*np.exp(-b2t*(s-tct)) if s>tct else 0.0)
        if rg.uniform()<lam/lam_max: out.append(s)
    return np.array(out)
def true_resid(a2): return a1t*np.exp(-b1t*T)+a2*np.exp(-b2t*(T-tct))
def gamma_logpdf(x,mean,cv):
    k=1.0/cv**2; r=k/mean
    return k*np.log(r)-gammaln(k)+(k-1)*np.log(x)-r*x
def trapw(g):
    w=np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2; w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w

# ---------- incumbent single-mode GO machinery (for the comparison) ----------
NA=NB=220
ag=np.linspace(1.,220.,NA); bg=np.linspace(5e-4,0.12,NB)
A,B=np.meshgrid(ag,bg,indexing="ij"); W2=np.outer(trapw(ag),trapw(bg))
residGO=A*np.exp(-B*T); mGO=1-np.exp(-B*T)
NOM=(45.,0.5,0.03)
priors=[(ma,ca,mb) for ma in [45.,70.,110.] for ca in [0.5,1.0] for mb in [0.003,0.01,0.03]]
PRG={pr:gamma_logpdf(A,pr[0],pr[1])+gamma_logpdf(B,pr[2],1.0) for pr in priors}
PRG[NOM]=gamma_logpdf(A,45.,0.5)+gamma_logpdf(B,0.03,1.0)
PRS=np.stack([PRG[p] for p in priors])
def ll_go(times):
    n=len(times); return n*np.log(A)+n*np.log(B)-B*times.sum()-A*mGO
def up_go(ll,etas):
    rw=residGO*W2; best=-np.inf
    for e in etas:
        LP=e*ll[None]+PRS; LP-=LP.max(axis=(1,2),keepdims=True); Pp=np.exp(LP)
        best=max(best,((Pp*rw).sum(axis=(1,2))/(Pp*W2).sum(axis=(1,2))).max())
    return best
def pm_go(ll,prior,eta):
    lp=eta*ll+PRG[prior]; lp-=lp.max(); p=np.exp(lp)
    return (p*residGO*W2).sum()/(p*W2).sum()

# ---------- two-mode change-point member M_cp ----------
A1=np.linspace(5.,90.,14); B1=np.linspace(0.004,0.09,12)
A2=np.linspace(0.5,70.,11); B2=np.linspace(5e-4,0.05,11); TC=np.linspace(30.,270.,7)
g1a,g1b=np.meshgrid(A1,B1,indexing="ij")                       # (14,12)
g2a,g2b,g2c=np.meshgrid(A2,B2,TC,indexing="ij")                # (11,11,7)
w1=np.outer(trapw(A1),trapw(B1))
w2=trapw(A2)[:,None,None]*trapw(B2)[None,:,None]*trapw(TC)[None,None,:]
Wcp=w1[:,:,None,None,None]*w2[None,None,:,:,:]
m1T=g1a*(1-np.exp(-g1b*T)); m2T=np.where(TC[None,None,:]<T, g2a*(1-np.exp(-g2b*(T-g2c))), 0.0)
mT_cp=m1T[:,:,None,None,None]+m2T[None,None,:,:,:]
resid_cp=(g1a*np.exp(-g1b*T))[:,:,None,None,None] + \
         np.where(TC[None,None,:]<T, g2a*np.exp(-g2b*(T-g2c)), g2a)[None,None,:,:,:]
def ll_cp(times):
    acc=np.zeros(mT_cp.shape)
    for ti in times:
        l1=g1a*g1b*np.exp(-g1b*ti)
        l2=np.where(g2c<ti, g2a*g2b*np.exp(-g2b*np.maximum(ti-g2c,0.0)), 0.0)
        acc+=np.log(l1[:,:,None,None,None]+l2[None,None,:,:,:]+1e-300)
    return acc-mT_cp
CPPRIORS=[]
for ma1 in [45.,110.]:
    for ma2 in [10.,40.]:
        for mb2 in [0.005,0.02]:
            lp=(gamma_logpdf(g1a,ma1,1.0)+gamma_logpdf(g1b,0.03,1.0))[:,:,None,None,None] \
               +(gamma_logpdf(g2a,ma2,1.0)+gamma_logpdf(g2b,mb2,1.0))[None,None,:,:,:]
            CPPRIORS.append(lp)
log(f"change-point member: grid {mT_cp.shape} = {mT_cp.size} cells, {len(CPPRIORS)} priors")
def up_cp(ll,etas):
    best=-np.inf
    for e in etas:
        for lp0 in CPPRIORS:
            lp=e*ll+lp0; lp-=lp.max(); p=np.exp(lp)
            best=max(best,(p*resid_cp*Wcp).sum()/(p*Wcp).sum())
    return best

# ---------- (c1) does a correctly specified member protect? ----------
N=100; a2m=22.0; truth=true_resid(a2m)
rng=np.random.default_rng(2026)
vGO=[];vS_free=[];vCP=[];vTEMP=[]
for s in range(N):
    tm=simulate(rng,a2m)
    lg=ll_go(tm); lc=ll_cp(tm)
    vGO.append(up_go(lg,[1.0])); vCP.append(up_cp(lc,[1.0]))
    vTEMP.append(up_go(lg,[0.2,0.5,1.0]))
vGO,vCP,vTEMP=map(np.array,(vGO,vCP,vTEMP))
def rep(nm,v):
    cr=np.mean(v>=truth)
    log(f"  {nm:44s} mean={v.mean():6.2f} (SE {v.std()/np.sqrt(len(v)):.2f})  CR={100*cr:5.1f}% "
        f"(SE {100*np.sqrt(cr*(1-cr)/len(v)):.1f}%)")
log(f"\n=== (c1) structurally richer model class (N={N}, truth={truth:.2f}) ===")
rep("prior-robust GO (eta=1)",vGO)
rep("change-point member M_cp alone (eta=1)",vCP)
rep("model-robust {GO, M_cp} (eta=1)",np.maximum(vGO,vCP))
rep("tempered GO (H={0.2,0.5,1.0})",vTEMP)
rep("full {GO, M_cp} x H",np.maximum(np.maximum(vGO,vCP),vTEMP))
log(f"  M_cp exceeds GO in {100*np.mean(vCP>vGO):.0f}% of campaigns "
    f"(the S-shaped member exceeded GO in 0% - see N2)")

# ---------- (c2) price of tempering when correctly specified ----------
log("\n=== (c2) correctly specified world (a2 = 0): cost of tempering ===")
tau=100.; xs=np.linspace(0.,2000.,401)
def R_curve_go(ll,prior,eta,chunk=40):
    lp=eta*ll+PRG[prior]; lp-=lp.max(); p=np.exp(lp); p/=(p*W2).sum(); pw=p*W2
    c=np.exp(-B*T)*(1-np.exp(-B*tau)); out=np.empty(len(xs))
    for s in range(0,len(xs),chunk):
        xx=xs[s:s+chunk]
        f=np.exp(-A[...,None]*c[...,None]*np.exp(-B[...,None]*xx[None,None,:]))
        out[s:s+chunk]=np.tensordot(pw,f,axes=([0,1],[0,1]))
    return out
def fx(c,th):
    i=np.where(c>=th)[0]; return xs[i[0]] if len(i) else np.inf
rng2=np.random.default_rng(7)
tm0=simulate(rng2,0.0); lg0=ll_go(tm0)
log(f"  representative correctly specified campaign: n={len(tm0)}")
def Rtrue0(x):
    return np.exp(-(a1t*np.exp(-b1t*(T+x))*(1-np.exp(-b1t*tau))))
Rn=R_curve_go(lg0,NOM,1.0)
bank={}
for e in [1.0,0.5,0.35,0.2,0.1]:
    bank[e]=np.min([R_curve_go(lg0,pr,e) for pr in priors],axis=0)
for r0 in [0.8,0.9]:
    xn=fx(Rn,r0); xo=fx(Rtrue0(xs),r0)
    row=[f"  r0={r0}: nominal x={xn:6.0f} (trueR={Rtrue0(xn):.3f}); oracle x={xo:6.0f}"]
    for f in [0.5,0.35,0.2,0.1]:
        env=np.min([bank[e] for e in sorted(set([f,0.5,1.0])) if e in bank],axis=0)
        xr=fx(env,r0)
        row.append(f" | floor {f}: x={xr:6.0f} ({xr/max(xn,1e-9):.1f}x nominal, {xr/max(xo,1e-9):.1f}x oracle)")
    log("".join(row))
res.close(); print("N3 DONE")
