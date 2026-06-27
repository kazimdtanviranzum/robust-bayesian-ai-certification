"""
Part 3: NTDS extensions for the expanded manuscript.
  (a) Gamma-minimax REGRET criterion vs Gamma-minimax vs nominal Bayes
  (b) Price of ambiguity / value of resolving prior ambiguity
  (c) Sequential robust certification monitoring during the campaign
  (d) Nested credal sets: robustness-conservatism frontier
  (e) Sensitivity to cost ratios
"""
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/claude/ress"
res = open(f"{OUT}/results_part3.txt", "w")
def log(s):
    print(s); res.write(s + "\n")

# ---------- data ----------
intervals = np.array([9,12,11,4,7,2,5,8,5,7,1,6,1,9,4,1,3,3,6,1,11,33,7,91,2,1], float)
tfull = np.cumsum(intervals); nfull = len(tfull); Tfull = tfull[-1]

# ---------- grid machinery ----------
a_grid = np.linspace(26.01, 220.0, 600)
b_grid = np.linspace(1e-4, 0.06, 600)
A, B = np.meshgrid(a_grid, b_grid, indexing="ij")
def trapw(g):
    w = np.empty_like(g); w[1:-1] = (g[2:]-g[:-2])/2
    w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w
W2 = np.outer(trapw(a_grid), trapw(b_grid))
logA, logB = np.log(A), np.log(B)

def gamma_logpdf(x, mean, cv):
    k = 1.0/cv**2; r = k/mean
    return k*np.log(r) - gammaln(k) + (k-1)*np.log(x) - r*x

def make_priors(mu_a, cv_a, mu_b):
    return [(ma, ca, mb) for ma in mu_a for ca in cv_a for mb in mu_b]

def posterior(t, T, prior):
    n = len(t)
    ll = n*logA + n*logB - B*t.sum() - A*(1-np.exp(-B*T))
    lp = ll + gamma_logpdf(A, prior[0], prior[1]) + gamma_logpdf(B, prior[2], 1.0)
    lp -= lp.max(); p = np.exp(lp); p /= (p*W2).sum()
    return p

def post_E(p, f): return (p*f*W2).sum()

GAMMA0 = make_priors([30.,50.,90.], [0.5,1.0], [0.005,0.012,0.025])
NOM = (50.,1.0,0.012)

# ---------- (a)+(b) criteria comparison on full data ----------
c_test, c_fix, c_field = 0.20, 1.0, 60.0
x_grid = np.linspace(0., 3000., 601)
posts = [posterior(tfull, Tfull, pr) for pr in GAMMA0]
p_nom = posterior(tfull, Tfull, NOM)

# precompute E[found] and E[resid] per prior per x (cost-independent)
EF = np.empty((len(posts)+1, len(x_grid))); ER = np.empty_like(EF)
for j, x in enumerate(x_grid):
    found = A*(np.exp(-B*Tfull) - np.exp(-B*(Tfull+x)))
    resd  = A*np.exp(-B*(Tfull+x))
    for i, p in enumerate(posts + [p_nom]):
        EF[i, j] = post_E(p, found); ER[i, j] = post_E(p, resd)
CC = c_test*x_grid[None,:] + c_fix*EF[:-1] + c_field*ER[:-1]
cc_nom = c_test*x_grid + c_fix*EF[-1] + c_field*ER[-1]
xopt_each = x_grid[np.argmin(CC, axis=1)]
copt_each = CC.min(axis=1)
mm = CC.max(axis=0); j_mm = int(np.argmin(mm))
x_mm, W_mm = x_grid[j_mm], mm[j_mm]
# regret
REG = CC - copt_each[:, None]
mreg = REG.max(axis=0); j_mr = int(np.argmin(mreg))
x_mr, R_mr = x_grid[j_mr], mreg[j_mr]
j_nm = int(np.argmin(cc_nom)); x_nm = x_grid[j_nm]
log("=== Criteria comparison (NTDS, full data) ===")
log(f"Nominal Bayes:        x* = {x_nm:.0f} d; worst-case cost {CC[:,j_nm].max():.1f}; worst-case regret {REG[:,j_nm].max():.1f}")
log(f"Gamma-minimax:        x* = {x_mm:.0f} d; worst-case cost {W_mm:.1f}; worst-case regret {REG[:,j_mm].max():.1f}")
log(f"Gamma-minimax regret: x* = {x_mr:.0f} d; worst-case cost {CC[:,j_mr].max():.1f}; worst-case regret {R_mr:.1f}")
# price of ambiguity: worst-case cost with ambiguity (Gamma-minimax) vs
# worst case if the true prior were learned before deciding
W_known = copt_each.max()
log(f"Worst-case cost under perfect prior knowledge: {W_known:.1f}")
log(f"Price of prior ambiguity (W_mm - W_known): {W_mm - W_known:.1f} "
    f"({100*(W_mm-W_known)/W_known:.1f}%)")
log(f"Per-prior optimal x* range: {xopt_each.min():.0f} - {xopt_each.max():.0f} d")

# ---------- (e) cost sensitivity ----------
log("\n=== Cost-ratio sensitivity (NTDS) ===")
sens_rows = []
for cf2 in [20., 60., 120.]:
    for ct2 in [0.1, 0.2, 0.4]:
        CC2 = ct2*x_grid[None,:] + c_fix*EF[:-1] + cf2*ER[:-1]
        ccn = ct2*x_grid + c_fix*EF[-1] + cf2*ER[-1]
        jn = int(np.argmin(ccn)); jm = int(np.argmin(CC2.max(axis=0)))
        exc = 100*(CC2[:, jn].max() - CC2.max(axis=0)[jm])/CC2.max(axis=0)[jm]
        sens_rows.append((cf2, ct2, x_grid[jn], x_grid[jm], exc))
        log(f"c_F={cf2:5.0f}, c_T={ct2:.1f}: x*_nom={x_grid[jn]:5.0f}, "
            f"x*_mm={x_grid[jm]:5.0f}, excess worst-case regret of nominal = {exc:5.1f}%")
np.save(f"{OUT}/_sens.npy", np.array(sens_rows))

# ---------- (c) sequential robust monitoring ----------
tau, r0 = 60.0, 0.5
ks = list(range(6, nfull+1))
seq_nom, seq_low, seq_high, Ts = [], [], [], []
for k in ks:
    tk = tfull[:k]; Tk = tk[-1]
    f = np.exp(-A*np.exp(-B*Tk)*(1-np.exp(-B*tau)))
    vals = [post_E(posterior(tk, Tk, pr), f) for pr in GAMMA0]
    seq_nom.append(post_E(posterior(tk, Tk, NOM), f))
    seq_low.append(min(vals)); seq_high.append(max(vals)); Ts.append(Tk)
seq_nom, seq_low, seq_high, Ts = map(np.array, (seq_nom, seq_low, seq_high, Ts))
log("\n=== Sequential monitoring (tau=60 d, r0=0.5) ===")
log(f"Nominal 'certify-now' indicator first exceeds r0 at: "
    f"{'never within campaign' if (seq_nom<r0).all() else f'T={Ts[np.argmax(seq_nom>=r0)]:.0f} d'}")
log(f"Robust lower bound at campaign end: {seq_low[-1]:.3f} (nominal {seq_nom[-1]:.3f})")
log(f"Ambiguity ratio (upper/lower) at k=10: {seq_high[ks.index(10)]/seq_low[ks.index(10)]:.2f}; "
    f"at k=26: {seq_high[-1]/seq_low[-1]:.2f}")

# ---------- (d) nested credal sets ----------
G_narrow = make_priors([40.,60.],[0.5],[0.008,0.018])
G_wide   = make_priors([25.,50.,90.,140.],[0.5,1.0,1.5],[0.003,0.008,0.02,0.04])
log(f"\n=== Nested credal sets: |narrow|={len(G_narrow)}, |baseline|={len(GAMMA0)}, |wide|={len(G_wide)} ===")
r0_list = [0.5, 0.6, 0.7, 0.8, 0.9]
def cert_times(prior_set):
    ps = [posterior(tfull, Tfull, pr) for pr in prior_set]
    Rlow = np.empty(len(x_grid))
    for j, x in enumerate(x_grid):
        f = np.exp(-A*np.exp(-B*(Tfull+x))*(1-np.exp(-B*tau)))
        Rlow[j] = min(post_E(p, f) for p in ps)
    out = []
    for rr in r0_list:
        idx = np.where(Rlow >= rr)[0]
        out.append(x_grid[idx[0]] if len(idx) else np.inf)
    return out, Rlow
ct_nar, Rl_nar = cert_times(G_narrow)
ct_bas, Rl_bas = cert_times(GAMMA0)
ct_wid, Rl_wid = cert_times(G_wide)
Rn = np.empty(len(x_grid))
for j, x in enumerate(x_grid):
    f = np.exp(-A*np.exp(-B*(Tfull+x))*(1-np.exp(-B*tau)))
    Rn[j] = post_E(p_nom, f)
ct_nom = []
for rr in r0_list:
    idx = np.where(Rn >= rr)[0]
    ct_nom.append(x_grid[idx[0]] if len(idx) else np.inf)
for rr, a_, b_, c_, d_ in zip(r0_list, ct_nom, ct_nar, ct_bas, ct_wid):
    log(f"r0={rr}: nominal {a_:5.0f} | narrow {b_:5.0f} | baseline {c_:5.0f} | wide {d_:5.0f}")
np.save(f"{OUT}/_nested.npy", np.array([r0_list, ct_nom, ct_nar, ct_bas, ct_wid]))

# ---------- figures ----------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})

# Fig 9 (sequential)
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.fill_between(Ts, seq_low, seq_high, color="#fdd0a2", alpha=0.7,
                label="Predictive reliability band over $\\Gamma_0$")
ax.plot(Ts, seq_nom, color="#08519c", lw=1.6, marker="o", ms=3, label="Nominal prior")
ax.plot(Ts, seq_low, color="#cb181d", lw=1.6, marker="s", ms=3, label="Robust lower bound")
ax.axhline(r0, color="gray", ls=":", lw=1)
ax.text(8, r0+0.012, f"$r_0={r0}$", color="gray", fontsize=8)
ax.set_xlabel("Campaign time at evaluation, $T_k$ (days)")
ax.set_ylabel("Certify-now mission reliability ($\\tau$=60 d)")
ax.set_ylim(0, 0.6)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig9_sequential.png"); plt.close(fig)

# Fig 10 (regret)
fig, ax = plt.subplots(figsize=(5.0, 3.4))
for i in range(len(GAMMA0)):
    ax.plot(x_grid, REG[i], color="#bdbdbd", lw=0.7)
ax.plot(x_grid, REG.max(axis=0), color="#cb181d", lw=1.8,
        label="Worst-case regret $\\sup_\\Gamma r(\\pi,x)$")
ax.axvline(x_mr, color="#cb181d", ls="--", lw=1)
ax.axvline(x_mm, color="#6a51a3", ls="--", lw=1)
ax.axvline(x_nm, color="#08519c", ls="--", lw=1)
ax.annotate(f"$x^*_{{nom}}$={x_nm:.0f}", (x_nm, 240), fontsize=8, color="#08519c", rotation=90, va="bottom")
ax.annotate(f"$x^*_{{regret}}$={x_mr:.0f}", (x_mr, 240), fontsize=8, color="#cb181d", rotation=90, va="bottom")
ax.annotate(f"$x^*_{{\\Gamma mm}}$={x_mm:.0f}", (x_mm, 240), fontsize=8, color="#6a51a3", rotation=90, va="bottom")
ax.plot([], [], color="#bdbdbd", lw=0.7, label="Per-prior regret curves")
ax.set_xlabel("Additional testing time $x$ (days)")
ax.set_ylabel("Posterior expected regret")
ax.set_xlim(0, 2400); ax.set_ylim(0, 320)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig10_regret.png"); plt.close(fig)

# Fig 11 (nested credal sets)
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.plot(r0_list, ct_nom, "-o", color="#08519c", lw=1.5, ms=4, label="Nominal (single prior)")
ax.plot(r0_list, ct_nar, "-s", color="#74c476", lw=1.5, ms=4, label=f"Narrow $\\Gamma$ ({len(G_narrow)} priors)")
ax.plot(r0_list, ct_bas, "-^", color="#fd8d3c", lw=1.5, ms=4, label=f"Baseline $\\Gamma_0$ ({len(GAMMA0)} priors)")
ax.plot(r0_list, ct_wid, "-d", color="#cb181d", lw=1.5, ms=4, label=f"Wide $\\Gamma$ ({len(G_wide)} priors)")
ax.set_xlabel("Certification threshold $r_0$")
ax.set_ylabel("Required additional testing $x_{cert}$ (days)")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig11_nested.png"); plt.close(fig)

res.close()
print("PART 3 DONE")
