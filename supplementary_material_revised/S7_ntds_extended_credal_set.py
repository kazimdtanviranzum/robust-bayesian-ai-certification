"""S7(a) NTDS extensions - fast version."""
import numpy as np, sys
from scipy.special import gammaln

OUT = "/home/claude/work/ress"
res = open(f"{OUT}/N1.txt", "w")
def log(s):
    print(s); res.write(str(s) + "\n"); res.flush(); sys.stdout.flush()

intervals = np.array([9,12,11,4,7,2,5,8,5,7,1,6,1,9,4,1,3,3,6,1,11,33,7,91,2,1], float)
t = np.cumsum(intervals); n = len(t); T = t[-1]
log(f"NTDS n={n}, T={T:.0f}")

def gamma_logpdf(x, mean, cv):
    k = 1.0/cv**2; r = k/mean
    return k*np.log(r) - gammaln(k) + (k-1)*np.log(x) - r*x
def trapw(g):
    w = np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2
    w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w

NA = NB = 400
a_grid = np.linspace(26.01, 220.0, NA); b_grid = np.linspace(1e-4, 0.06, NB)
A, B = np.meshgrid(a_grid, b_grid, indexing="ij")
W2 = np.outer(trapw(a_grid), trapw(b_grid))
LL = n*np.log(A) + n*np.log(B) - B*t.sum() - A*(1-np.exp(-B*T))
i_mle = np.unravel_index(np.argmax(LL), LL.shape)
a_mle, b_mle = a_grid[i_mle[0]], b_grid[i_mle[1]]
log(f"grid MLE a={a_mle:.2f} b={b_mle:.5f} resid={a_mle*np.exp(-b_mle*T):.2f} "
    f"MTBF_end={1.0/(a_mle*b_mle*np.exp(-b_mle*T)):.1f} d")

mu_a=[30.,50.,90.]; cv_a=[0.5,1.0]; mu_b=[0.005,0.012,0.025]; cv_b=[0.5,1.0,2.0]
NOM=(50.,1.0,0.012,1.0)
keys54=[(ma,ca,mb,cb) for ma in mu_a for ca in cv_a for mb in mu_b for cb in cv_b]
keys18=[k for k in keys54 if k[3]==1.0]

P={}
for (ma,ca,mb,cb) in keys54:
    lp = LL + gamma_logpdf(A,ma,ca) + gamma_logpdf(B,mb,cb)
    lp -= lp.max(); p=np.exp(lp); p/=(p*W2).sum(); P[(ma,ca,mb,cb)]=p

residT = A*np.exp(-B*T)
Ev = {k: ((P[k]*residT*W2).sum(), (P[k]*A*W2).sum(), (P[k]*B*W2).sum()) for k in keys54}
v18=np.array([Ev[k][0] for k in keys18]); v54=np.array([Ev[k][0] for k in keys54])
log("\n=== (a1) c_b as a fourth ambiguity layer ===")
for cb in cv_b:
    k=(50.,1.0,0.012,cb); log(f"  nominal prior with c_b={cb:4.1f}: E[a]={Ev[k][1]:.2f} E[b]={Ev[k][2]:.5f} E[Nres]={Ev[k][0]:.2f}")
log(f"  18-member set: {v18.min():.2f} to {v18.max():.2f}  ({v18.max()/v18.min():.2f}x)")
log(f"  54-member set: {v54.min():.2f} to {v54.max():.2f}  ({v54.max()/v54.min():.2f}x)")
kmax=max(Ev,key=lambda k:Ev[k][0]); kmin=min(Ev,key=lambda k:Ev[k][0])
log(f"  most pessimistic {kmax} -> {Ev[kmax][0]:.2f};  most optimistic {kmin} -> {Ev[kmin][0]:.2f}")
for k in [(30.,0.5,0.025,1.0),(30.,1.0,0.012,1.0),(50.,1.0,0.012,1.0),(50.,0.5,0.005,1.0),
          (90.,1.0,0.005,1.0),(90.,0.5,0.005,1.0),(50.,1.0,0.012,0.5),(50.,1.0,0.012,2.0),
          (90.,0.5,0.005,2.0),(30.,0.5,0.025,0.5)]:
    log(f"    {str(k):24s} E[a]={Ev[k][1]:6.2f} E[b]={Ev[k][2]:.5f} E[Nres]={Ev[k][0]:6.2f}")

# ---- factorised residual curves: resid(x) = sum_b h(b) exp(-b x) ----
x5 = np.arange(0., 3000.+1e-9, 5.)
EXP = np.exp(-np.outer(b_grid, x5))          # (NB, X)
def resid_curve(p):
    h = ((p*residT*W2).sum(axis=0))          # over a  -> (NB,)
    return h @ EXP
RES = {k: resid_curve(P[k]) for k in keys54}
FIX = {k: RES[k][0]-RES[k] for k in keys54}
log("\nresidual/fix curves done")

def solve(keys, cT, cf, cF, xs=x5, RESd=None, FIXd=None):
    RESd = RESd or RES; FIXd = FIXd or FIX
    M = np.array([cT*xs + cf*FIXd[k] + cF*RESd[k] for k in keys])
    j_nom = keys.index(NOM)
    x_nom = xs[np.argmin(M[j_nom])]
    up = M.max(axis=0); j_g = np.argmin(up)
    reg = M - M.min(axis=1, keepdims=True); rup = reg.max(axis=0); j_r = np.argmin(rup)
    return dict(x_nom=x_nom, wc_nom=up[np.argmin(M[j_nom])], rg_nom=rup[np.argmin(M[j_nom])],
                x_gam=xs[j_g], wc_gam=up[j_g], rg_gam=rup[j_g],
                x_reg=xs[j_r], wc_reg=up[j_r], rg_reg=rup[j_r],
                W_know=M.min(axis=1).max(), PoA=up[j_g]-M.min(axis=1).max(),
                xrange=(xs[M.argmin(axis=1)].min(), xs[M.argmin(axis=1)].max()))

log("\n=== release timing, cT=0.2 cf=1 cF=60 ===")
for nm,kk in [("18",keys18),("54",keys54)]:
    r=solve(kk,0.2,1.0,60.)
    log(f"  {nm}-member: x_nom={r['x_nom']:.0f} (wc {r['wc_nom']:.1f}, reg {r['rg_nom']:.1f}) | "
        f"x_gam={r['x_gam']:.0f} (wc {r['wc_gam']:.1f}, reg {r['rg_gam']:.1f}) | "
        f"x_reg={r['x_reg']:.0f} (wc {r['wc_reg']:.1f}, reg {r['rg_reg']:.1f}) | "
        f"W_know={r['W_know']:.1f} PoA={r['PoA']:.3f} | per-member x {r['xrange'][0]:.0f}-{r['xrange'][1]:.0f}")

log("\n=== (a4) nine cost scenarios ===")
for cF in [20.,60.,120.]:
    for cT in [0.1,0.2,0.4]:
        r18=solve(keys18,cT,1.,cF); r54=solve(keys54,cT,1.,cF)
        log(f"  cF={cF:5.0f} cT={cT:4.1f} | 18: xn={r18['x_nom']:5.0f} xg={r18['x_gam']:5.0f} "
            f"ratio={r18['x_gam']/max(r18['x_nom'],1):.2f} PoA={r18['PoA']:8.4f} exc={100*(r18['wc_nom']/r18['wc_gam']-1):5.1f}% "
            f"| 54: xn={r54['x_nom']:5.0f} xg={r54['x_gam']:5.0f} ratio={r54['x_gam']/max(r54['x_nom'],1):.2f} "
            f"PoA={r54['PoA']:8.4f} exc={100*(r54['wc_nom']/r54['wc_gam']-1):5.1f}%")

# 1-day resolution PoA check
x1 = np.arange(0., 3000.+1e-9, 1.)
EXP1 = np.exp(-np.outer(b_grid, x1))
RES1 = {k: ((P[k]*residT*W2).sum(axis=0)) @ EXP1 for k in keys18}
FIX1 = {k: RES1[k][0]-RES1[k] for k in keys18}
r=solve(keys18,0.2,1.,60.,xs=x1,RESd=RES1,FIXd=FIX1)
log(f"\n=== (a4b) 1-day grid, 18-member: x_gam={r['x_gam']:.0f} W_gam={r['wc_gam']:.4f} "
    f"W_know={r['W_know']:.4f} PoA={r['PoA']:.5f} x_nom={r['x_nom']:.0f} x_reg={r['x_reg']:.0f}")

# ---- certification: reliability curves, chunked over x ----
def R_curve(p, tau, xs, chunk=120):
    c = np.exp(-B*T)*(1-np.exp(-B*tau))      # (NA,NB)
    pw = p*W2
    out=np.empty(len(xs))
    for s in range(0,len(xs),chunk):
        xx = xs[s:s+chunk]
        E3 = np.exp(-B[...,None]*xx[None,None,:])
        f = np.exp(-A[...,None]*c[...,None]*E3)
        out[s:s+chunk] = np.tensordot(pw, f, axes=([0,1],[0,1]))
    return out
def first_x(c, th, xs):
    i=np.where(c>=th)[0]; return xs[i[0]] if len(i) else np.inf

log("\n=== (a2) certification vs mission horizon tau ===")
xs_c = np.arange(0., 3000.+1e-9, 5.)
for tau in [5.,10.,20.,30.,60.]:
    Rn = R_curve(P[NOM], tau, xs_c)
    Rl18 = np.min([R_curve(P[k], tau, xs_c) for k in keys18], axis=0)
    Rl54 = np.min([R_curve(P[k], tau, xs_c) for k in keys54], axis=0)
    out=[f"  tau={tau:4.0f}d R_now(nom)={Rn[0]:.3f} R_now(rob18)={Rl18[0]:.3f}"]
    for r0 in [0.5,0.8,0.9]:
        out.append(f" | r0={r0}: nom={first_x(Rn,r0,xs_c):6.0f} rob18={first_x(Rl18,r0,xs_c):6.0f} rob54={first_x(Rl54,r0,xs_c):6.0f}")
    log("".join(out))

res.close(); print("N1 DONE")
