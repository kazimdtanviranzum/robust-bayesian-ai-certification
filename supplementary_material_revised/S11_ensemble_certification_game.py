"""S7(d): the certification game over the Monte Carlo ensemble;
belief-coherent incentive comparison; socially optimal benchmark;
extended threshold grid; participation constraint; audit design."""
import numpy as np, sys
from scipy.special import gammaln
OUT="/home/claude/work/ress"; res=open(f"{OUT}/N4.txt","w")
def log(s):
    print(s); res.write(str(s)+"\n"); res.flush(); sys.stdout.flush()

a1t,b1t,a2t,b2t,tct,T = 38.0,0.030,22.0,0.0035,120.0,300.0
tau=100.
def simulate(rg):
    lam_max=a1t*b1t+a2t*b2t; out=[];s=0.0
    while True:
        s+=rg.exponential(1.0/lam_max)
        if s>T: break
        lam=a1t*b1t*np.exp(-b1t*s)+(a2t*b2t*np.exp(-b2t*(s-tct)) if s>tct else 0.0)
        if rg.uniform()<lam/lam_max: out.append(s)
    return np.array(out)
def R_true_f(x):
    r=a1t*np.exp(-b1t*(T+x))*(1-np.exp(-b1t*tau))+a2t*np.exp(-b2t*(T+x-tct))*(1-np.exp(-b2t*tau))
    return np.exp(-r)
def gamma_logpdf(x,mean,cv):
    k=1.0/cv**2; r=k/mean
    return k*np.log(r)-gammaln(k)+(k-1)*np.log(x)-r*x
def trapw(g):
    w=np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2; w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w

NA=NB=180
ag=np.linspace(1.,220.,NA); bg=np.linspace(5e-4,0.12,NB)
A,B=np.meshgrid(ag,bg,indexing="ij"); W2=np.outer(trapw(ag),trapw(bg))
mGO=1-np.exp(-B*T)
NOM=(45.,0.5,0.03)
priors=[(ma,ca,mb) for ma in [45.,70.,110.] for ca in [0.5,1.0] for mb in [0.003,0.01,0.03]]
PRG={pr:gamma_logpdf(A,pr[0],pr[1])+gamma_logpdf(B,pr[2],1.0) for pr in priors}
PRG[NOM]=gamma_logpdf(A,45.,0.5)+gamma_logpdf(B,0.03,1.0)
etas=[0.2,0.5,1.0]

xs=np.linspace(0.,2000.,201)
c=np.exp(-B*T)*(1-np.exp(-B*tau))
F=np.exp(-A[...,None]*c[...,None]*np.exp(-B[...,None]*xs[None,None,:]))   # (NA,NB,NX)
log(f"reliability kernel precomputed: {F.shape}, {F.nbytes/1e6:.0f} MB")
Rtrue=R_true_f(xs)

def curve(ll,prior,eta):
    lp=eta*ll+PRG[prior]; lp-=lp.max(); p=np.exp(lp); p/=(p*W2).sum()
    return np.tensordot(p*W2,F,axes=([0,1],[0,1]))
def ll_go(tm):
    n=len(tm); return n*np.log(A)+n*np.log(B)-B*tm.sum()-A*mGO
def fx(cv,th):
    i=np.where(cv>=th)[0]; return xs[i[0]] if len(i) else np.inf

c_test,c_recall,C_soc,c_delay = 0.05,400.,2000.,0.04

# ---------- first best ----------
Lsoc=C_soc*(1-Rtrue)+c_delay*xs
xfb=xs[np.argmin(Lsoc)]
log(f"\n=== socially optimal (first-best) testing time: x={xfb:.0f} h, loss={Lsoc.min():.1f}, "
    f"true R={R_true_f(xfb):.3f} ===")

# ---------- ensemble ----------
NENS=60
rng=np.random.default_rng(2026)
r0grid_std=np.linspace(0.50,0.97,48)
r0grid_ext=np.concatenate([np.linspace(0.50,0.97,48),
                           np.array([0.98,0.99,0.995,0.999,0.9995,0.9999])])
rows=[]
for s in range(NENS):
    tm=simulate(rng); ll=ll_go(tm)
    Rn=curve(ll,NOM,1.0)
    Rl=np.min([curve(ll,pr,e) for pr in priors for e in etas],axis=0)
    out={}
    for nm,grid in [("std",r0grid_std),("ext",r0grid_ext)]:
        best={}
        for reg,Rc in [("rob",Rl),("nom",Rn)]:
            L=[];X=[]
            for r0 in grid:
                x=fx(Rc,r0)
                if not np.isfinite(x): continue
                L.append(C_soc*(1-R_true_f(x))+c_delay*x); X.append((r0,x))
            j=int(np.argmin(L)); best[reg]=(X[j][0],X[j][1],L[j])
        out[nm]=best
    b=out["std"]; be=out["ext"]
    xr,xn=b["rob"][1],b["nom"][1]
    # belief-coherent incentive comparison at the robust equilibrium threshold
    r0s=b["rob"][0]
    xr2,xn2=fx(Rl,r0s),fx(Rn,r0s)
    Rn_xr=np.interp(xr2,xs,Rn); Rn_xn=np.interp(xn2,xs,Rn)
    Rl_xr=np.interp(xr2,xs,Rl); Rl_xn=np.interp(xn2,xs,Rl)
    d_mixed=(c_test*xr2+c_recall*(1-Rl_xr))-(c_test*xn2+c_recall*(1-Rn_xn))
    d_nom  =(c_test*xr2+c_recall*(1-Rn_xr))-(c_test*xn2+c_recall*(1-Rn_xn))
    d_rob  =(c_test*xr2+c_recall*(1-Rl_xr))-(c_test*xn2+c_recall*(1-Rl_xn))
    d_true =(c_test*xr2+c_recall*(1-R_true_f(xr2)))-(c_test*xn2+c_recall*(1-R_true_f(xn2)))
    rows.append([b["rob"][0],xr,b["rob"][2],b["nom"][0],xn,b["nom"][2],
                 100*(b["nom"][2]-b["rob"][2])/b["nom"][2],
                 be["nom"][0],be["nom"][1],be["nom"][2],
                 100*(be["nom"][2]-be["rob"][2])/be["nom"][2],
                 d_mixed,d_nom,d_rob,d_true,R_true_f(xr),R_true_f(xn),
                 c_test*(xr2-xn2)])
R=np.array(rows)
def q(v,nm,fmt="{:.1f}"):
    log(f"  {nm:52s} median={fmt.format(np.median(v))}  "
        f"[{fmt.format(np.percentile(v,5))}, {fmt.format(np.percentile(v,95))}]  "
        f"mean={fmt.format(v.mean())} (SE {fmt.format(v.std()/np.sqrt(len(v)))})")
log(f"\n=== (d1) certification game over {NENS} simulated campaigns ===")
q(R[:,0],"robust equilibrium threshold r0*","{:.3f}")
q(R[:,1],"robust equilibrium testing x (h)","{:.0f}")
q(R[:,2],"societal loss, robust regime")
q(R[:,3],"nominal equilibrium threshold r0* (grid to 0.97)","{:.3f}")
q(R[:,4],"nominal equilibrium testing x (h)","{:.0f}")
q(R[:,5],"societal loss, nominal regime")
q(R[:,6],"welfare gain from mandating the robust rule (%)")
q(R[:,15],"true reliability at release, robust","{:.3f}")
q(R[:,16],"true reliability at release, nominal","{:.3f}")
log(f"  fraction of campaigns with welfare gain > 50%: {100*np.mean(R[:,6]>50):.0f}%; "
    f">90%: {100*np.mean(R[:,6]>90):.0f}%")
log(f"\n=== (d2) extended threshold grid (up to 0.9999) ===")
q(R[:,7],"nominal equilibrium threshold r0* (extended grid)","{:.4f}")
q(R[:,8],"nominal equilibrium testing x (h), extended grid","{:.0f}")
q(R[:,9],"societal loss, nominal regime, extended grid")
q(R[:,10],"welfare gain (%), extended grid")
log(f"  nominal equilibrium at the 0.97 grid boundary in "
    f"{100*np.mean(np.isclose(R[:,3],0.97)):.0f}% of campaigns (standard grid)")
log(f"\n=== (d3) belief-coherent incentive comparison (Delta) ===")
q(R[:,11],"Delta, mixed beliefs (as in the original submission)")
q(R[:,12],"Delta, evaluated entirely under the nominal belief")
q(R[:,13],"Delta, evaluated entirely under the robust lower envelope")
q(R[:,14],"Delta, evaluated ex post at the true reliability")
q(R[:,17],"pure testing-cost differential c_test*(x_rob - x_nom)")
log(f"  correlation(mixed Delta, testing-cost differential) = "
    f"{np.corrcoef(R[:,11],R[:,17])[0,1]:.4f}")
log(f"  mean |mixed Delta - testing-cost differential| = {np.mean(np.abs(R[:,11]-R[:,17])):.2f}")
log(f"  sign of Delta under nominal belief: positive in {100*np.mean(R[:,12]>0):.0f}% of campaigns")
log(f"  sign of Delta under robust belief:  positive in {100*np.mean(R[:,13]>0):.0f}% of campaigns")
log(f"  sign of Delta ex post (true):       positive in {100*np.mean(R[:,14]>0):.0f}% of campaigns")

# ---------- (d4) audit design with imperfect detection ----------
log("\n=== (d4) audit design: fine required for incentive compatibility ===")
dn=R[:,12]
for q_ in [0.10,0.30,0.50]:
    for d_ in [1.0,0.7,0.4]:
        need=np.maximum(dn,0)/ (q_*d_)
        log(f"  audit prob q={q_:.2f}, detection prob d={d_:.2f}: required fine F >= "
            f"median {np.median(need):.0f} [5-95%: {np.percentile(need,5):.0f}, {np.percentile(need,95):.0f}]")
# ---------- (d5) participation constraint ----------
log("\n=== (d5) individual rationality ===")
Cdev_rob=c_test*R[:,1]+c_recall*(1-R[:,15])
Cdev_nom=c_test*R[:,4]+c_recall*(1-R[:,16])
log(f"  true developer cost under compliance: median {np.median(Cdev_rob):.1f} "
    f"[{np.percentile(Cdev_rob,5):.1f}, {np.percentile(Cdev_rob,95):.1f}]")
log(f"  true developer cost under deviation:  median {np.median(Cdev_nom):.1f} "
    f"[{np.percentile(Cdev_nom,5):.1f}, {np.percentile(Cdev_nom,95):.1f}]")
log(f"  compliance is ex post cheaper in {100*np.mean(Cdev_rob<Cdev_nom):.0f}% of campaigns")
log(f"  IR satisfied (C_dev^rob <= outside option 400) in "
    f"{100*np.mean(Cdev_rob<=400):.0f}% of campaigns")
np.save(f"{OUT}/_game_ens.npy",R)
res.close(); print("N4 DONE")
