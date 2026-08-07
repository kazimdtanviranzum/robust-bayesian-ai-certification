"""S7(b): learning-rate floor sensitivity, Monte Carlo standard errors,
and the price of tempering under correct specification."""
import numpy as np, sys
from scipy.special import gammaln
OUT="/home/claude/work/ress"; res=open(f"{OUT}/N2.txt","w")
def log(s):
    print(s); res.write(str(s)+"\n"); res.flush(); sys.stdout.flush()

a1,b1,b2,tc,T = 38.0,0.030,0.0035,120.0,300.0
def simulate(rg,a2,T=T,tc=tc,b2=b2,a1=a1,b1=b1):
    lam_max=a1*b1+a2*b2+1e-12; out=[];s=0.0
    while True:
        s+=rg.exponential(1.0/lam_max)
        if s>T: break
        lam=a1*b1*np.exp(-b1*s)+(a2*b2*np.exp(-b2*(s-tc)) if s>tc else 0.0)
        if rg.uniform()<lam/lam_max: out.append(s)
    return np.array(out)
def true_resid(a2,T=T,tc=tc,b2=b2,a1=a1,b1=b1):
    return a1*np.exp(-b1*T)+ (a2*np.exp(-b2*(T-tc)) if T>tc else a2)

NA=NB=220
a_grid=np.linspace(1.,220.,NA); b_grid=np.linspace(5e-4,0.12,NB)
A,B=np.meshgrid(a_grid,b_grid,indexing="ij")
def trapw(g):
    w=np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2; w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w
W2=np.outer(trapw(a_grid),trapw(b_grid))
logA,logB=np.log(A),np.log(B)
mGO=1-np.exp(-B*T); mS=1-(1+B*T)*np.exp(-B*T)
residGO=A*np.exp(-B*T); residS=A*(1+B*T)*np.exp(-B*T)
def gamma_logpdf(x,mean,cv):
    k=1.0/cv**2; r=k/mean
    return k*np.log(r)-gammaln(k)+(k-1)*np.log(x)-r*x
NOM=(45.,0.5,0.03)
priors=[(ma,ca,mb) for ma in [45.,70.,110.] for ca in [0.5,1.0] for mb in [0.003,0.01,0.03]]
PRG={pr:gamma_logpdf(A,pr[0],pr[1])+gamma_logpdf(B,pr[2],1.0) for pr in priors}
PRG[NOM]=gamma_logpdf(A,45.,0.5)+gamma_logpdf(B,0.03,1.0)
PRSTACK=np.stack([PRG[pr] for pr in priors])

def lls(times,Tc=T):
    nn=len(times); st=times.sum(); slt=np.log(times).sum()
    mg=1-np.exp(-B*Tc); ms=1-(1+B*Tc)*np.exp(-B*Tc)
    return (nn*logA+nn*logB-B*st-A*mg, nn*logA+2*nn*logB+slt-B*st-A*ms)
def means_stack(ll,eta,rw):
    LP=eta*ll[None]+PRSTACK; LP-=LP.max(axis=(1,2),keepdims=True)
    P=np.exp(LP); s=(P*W2).sum(axis=(1,2))
    return (P*rw).sum(axis=(1,2))/s
def postmean(ll,prior,eta,resid):
    lp=eta*ll+PRG[prior]; lp-=lp.max(); p=np.exp(lp)
    return (p*resid*W2).sum()/(p*W2).sum()
def resid_ci(ll,prior,eta,resid,qs=(0.05,0.95)):
    lp=eta*ll+PRG[prior]; lp-=lp.max(); p=np.exp(lp)
    w=(p*W2).ravel(); r=resid.ravel(); o=np.argsort(r)
    cw=np.cumsum(w[o]); cw/=cw[-1]
    return np.interp(qs, cw, r[o])

def se_prop(p,N): return np.sqrt(max(p*(1-p),1e-12)/N)

# ============ (b1) learning-rate floor sweep ============
FLOORS=[1.0,0.5,0.35,0.2,0.1,0.05]
ETASETS={f:( [1.0] if f==1.0 else sorted(set([f,(f+1)/2,1.0])) ) for f in FLOORS}
for f in FLOORS: ETASETS[f]=sorted(set([f]+([0.5] if f<0.5 else [])+[1.0]))
log("eta sets used per floor: "+str(ETASETS))

NMC=200; a2m=22.0; truth=true_resid(a2m)
rng=np.random.default_rng(2026)
camp=[simulate(rng,a2m) for _ in range(NMC)]
LLs=[lls(c) for c in camp]
log(f"\n=== (b1) learning-rate floor sweep (N={NMC}, truth={truth:.2f}) ===")
log(f"{'floor':>6} {'|H|':>4} {'mean up':>9} {'SE':>6} {'sd':>6} {'CR%':>6} {'SE%':>5} {'median':>8}")
floor_res={}
rw=residGO*W2
for f in FLOORS:
    es=ETASETS[f]
    v=np.array([max(means_stack(ll[0],e,rw).max() for e in es) for ll in LLs])
    cr=np.mean(v>=truth)
    floor_res[f]=(v.mean(),v.std(),cr)
    log(f"{f:6.2f} {len(es):4d} {v.mean():9.2f} {v.std()/np.sqrt(NMC):6.2f} {v.std():6.2f} "
        f"{100*cr:6.1f} {100*se_prop(cr,NMC):5.1f} {np.median(v):8.2f}")

# ============ (b2) five regimes with Monte Carlo standard errors ============
log(f"\n=== (b2) five inferential regimes with MC standard errors (N={NMC}) ===")
etas=[0.2,0.5,1.0]
rwS=residS*W2
reg={}
reg["nom"]=np.array([postmean(ll[0],NOM,1.0,residGO) for ll in LLs])
reg["prior"]=np.array([means_stack(ll[0],1.0,rw).max() for ll in LLs])
reg["model"]=np.array([max(means_stack(ll[0],1.0,rw).max(),means_stack(ll[1],1.0,rwS).max()) for ll in LLs])
reg["temper"]=np.array([max(means_stack(ll[0],e,rw).max() for e in etas) for ll in LLs])
reg["full"]=np.array([max(max(means_stack(ll[0],e,rw).max() for e in etas),
                          max(means_stack(ll[1],e,rwS).max() for e in etas)) for ll in LLs])
for k,v in reg.items():
    cr=np.mean(v>=truth)
    log(f"  {k:7s}: mean={v.mean():6.2f} (SE {v.std()/np.sqrt(NMC):.2f}) sd={v.std():5.2f} "
        f"CR={100*cr:5.1f}% (SE {100*se_prop(cr,NMC):.1f}%)")
# GO vs S comparison directly
gs=np.array([[means_stack(ll[0],1.0,rw).max(), means_stack(ll[1],1.0,rwS).max()] for ll in LLs])
log(f"  GO vs S at eta=1: mean upper GO={gs[:,0].mean():.3f}, S={gs[:,1].mean():.3f}; "
    f"S exceeds GO in {100*np.mean(gs[:,1]>gs[:,0]):.1f}% of campaigns")

# credible-interval coverage (distinct quantity)
ci=np.array([resid_ci(ll[0],NOM,1.0,residGO) for ll in LLs])
cic=np.mean((ci[:,0]<=truth)&(truth<=ci[:,1]))
log(f"  nominal 90% credible-interval coverage = {100*cic:.1f}% (SE {100*se_prop(cic,NMC):.1f}%)")
# tempered interval coverage: union of 90% intervals over the ambiguity set
lo=np.array([min(resid_ci(ll[0],pr,e,residGO)[0] for pr in priors for e in etas) for ll in LLs])
hi=np.array([max(resid_ci(ll[0],pr,e,residGO)[1] for pr in priors for e in etas) for ll in LLs])
cict=np.mean((lo<=truth)&(truth<=hi))
log(f"  tempered ambiguity-set 90% interval coverage = {100*cict:.1f}% (SE {100*se_prop(cict,NMC):.1f}%)")

np.save(f"{OUT}/_floors.npy",np.array([[f,floor_res[f][0],floor_res[f][1],floor_res[f][2]] for f in FLOORS]))
res.close(); print("N2 DONE")
