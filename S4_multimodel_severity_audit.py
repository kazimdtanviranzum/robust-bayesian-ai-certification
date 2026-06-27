"""
Part 4: AI case-study extensions.
  (a) Multi-model credal sets: GO + Yamada delayed S-shaped NHPP, with and
      without likelihood tempering -> five inferential regimes
  (b) Misspecification-severity sweep: dormant-mode size a2 in {0,...,36}
  (c) Audit / incentive-compatibility mechanism for the certification game
"""
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/claude/ress"
res = open(f"{OUT}/results_part4.txt", "w")
def log(s):
    print(s); res.write(s + "\n")

rng = np.random.default_rng(2026)

# ---------- truth & simulator ----------
a1, b1, b2, tc, T = 38.0, 0.030, 0.0035, 120.0, 300.0
def simulate(rg, a2):
    lam_max = a1*b1 + a2*b2 + 1e-12
    out, s = [], 0.0
    while True:
        s += rg.exponential(1.0/lam_max)
        if s > T: break
        lam = a1*b1*np.exp(-b1*s) + (a2*b2*np.exp(-b2*(s-tc)) if s > tc else 0.0)
        if rg.uniform() < lam/lam_max: out.append(s)
    return np.array(out)
def true_resid(a2): return a1*np.exp(-b1*T) + a2*np.exp(-b2*(T-tc))

# ---------- grids ----------
na = nb = 220
a_grid = np.linspace(1.0, 220.0, na)
b_grid = np.linspace(5e-4, 0.12, nb)
A, B = np.meshgrid(a_grid, b_grid, indexing="ij")
def trapw(g):
    w = np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2
    w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w
W2 = np.outer(trapw(a_grid), trapw(b_grid))
logA, logB = np.log(A), np.log(B)
mGO_T = 1 - np.exp(-B*T)
mS_T  = 1 - (1 + B*T)*np.exp(-B*T)
resid_GO = A*np.exp(-B*T)
resid_S  = A*(1 + B*T)*np.exp(-B*T)

def gamma_logpdf(x, mean, cv):
    k = 1.0/cv**2; r = k/mean
    return k*np.log(r) - gammaln(k) + (k-1)*np.log(x) - r*x

NOM = (45.0, 0.5, 0.03)
priors = [(ma, ca, mb) for ma in [45.,70.,110.] for ca in [0.5,1.0] for mb in [0.003,0.01,0.03]]
PRG = {pr: gamma_logpdf(A, pr[0], pr[1]) + gamma_logpdf(B, pr[2], 1.0) for pr in priors}
PRG[NOM] = gamma_logpdf(A, NOM[0], NOM[1]) + gamma_logpdf(B, NOM[2], 1.0)
etas = [0.2, 0.5, 1.0]

def lls(times):
    n = len(times); st = times.sum(); slt = np.log(times).sum()
    ll_go = n*logA + n*logB - B*st - A*mGO_T
    ll_s  = n*logA + 2*n*logB + slt - B*st - A*mS_T
    return ll_go, ll_s

PRSTACK = np.stack([PRG[pr] for pr in priors])      # (18, na, nb)

def means_stack(ll, eta, residW):
    """posterior means of resid for all 18 priors at learning rate eta.
    residW = resid*W2 precomputed."""
    LP = eta*ll[None] + PRSTACK
    LP -= LP.max(axis=(1, 2), keepdims=True)
    P = np.exp(LP)
    s = (P*W2).sum(axis=(1, 2))
    return (P*residW).sum(axis=(1, 2))/s

def upperE(ll, prior_list, eta_list, resid):
    rw = resid*W2
    return max(means_stack(ll, eta, rw).max() for eta in eta_list)

def postmean(ll, prior, eta, resid):
    lp = eta*ll + PRG[prior]; lp = lp - lp.max()
    p = np.exp(lp); s = (p*W2).sum()
    return (p*resid*W2).sum()/s

# ---------- (a) five regimes, main configuration a2=22 ----------
a2_main = 22.0; truth = true_resid(a2_main)
N1 = 200
reg = {k: [] for k in ["nom","prior","model","temper","full"]}
for s in range(N1):
    times = simulate(rng, a2_main)
    ll_go, ll_s = lls(times)
    reg["nom"].append(postmean(ll_go, NOM, 1.0, resid_GO))
    reg["prior"].append(upperE(ll_go, priors, [1.0], resid_GO))
    reg["model"].append(max(upperE(ll_go, priors, [1.0], resid_GO),
                            upperE(ll_s,  priors, [1.0], resid_S)))
    tgo = upperE(ll_go, priors, etas, resid_GO)
    reg["temper"].append(tgo)
    reg["full"].append(max(tgo, upperE(ll_s, priors, etas, resid_S)))
log(f"=== Five inferential regimes (a2={a2_main}, truth={truth:.2f}, N={N1}) ===")
names = {"nom":"(i) Nominal GO", "prior":"(ii) Prior-robust GO (eta=1)",
         "model":"(iii) Model-robust GO+S (eta=1)",
         "temper":"(iv) Tempered GO (18 priors x 3 eta)",
         "full":"(v) Full: {GO,S} x priors x eta"}
stats = {}
for k in reg:
    v = np.array(reg[k]); cov = 100*np.mean(v >= truth)
    stats[k] = (v.mean(), v.std(), cov)
    log(f"{names[k]:38s}: mean={v.mean():6.2f} sd={v.std():5.2f}  P(>=truth)={cov:5.1f}%")
np.save(f"{OUT}/_regimes.npy", np.array([[stats[k][0], stats[k][1], stats[k][2]]
        for k in ["nom","prior","model","temper","full"]]))

# ---------- (b) severity sweep ----------
a2_list = [0.0, 6.0, 12.0, 22.0, 36.0]
N2 = 120
sweep = np.zeros((len(a2_list), 4))   # coverage: nom, prior, temper, full
means = np.zeros((len(a2_list), 4))
log(f"\n=== Severity sweep (N={N2} per level) ===")
for ia, a2 in enumerate(a2_list):
    tr = true_resid(a2)
    cn = cp = ct_ = cf_ = 0; mn = mp = mt = mf = 0.0
    for s in range(N2):
        times = simulate(rng, a2)
        ll_go, ll_s = lls(times)
        v_n = postmean(ll_go, NOM, 1.0, resid_GO)
        v_p = upperE(ll_go, priors, [1.0], resid_GO)
        v_t = upperE(ll_go, priors, etas, resid_GO)
        v_f = max(v_t, upperE(ll_s, priors, etas, resid_S))
        cn += v_n >= tr; cp += v_p >= tr; ct_ += v_t >= tr; cf_ += v_f >= tr
        mn += v_n; mp += v_p; mt += v_t; mf += v_f
    sweep[ia] = [100*cn/N2, 100*cp/N2, 100*ct_/N2, 100*cf_/N2]
    means[ia] = [mn/N2, mp/N2, mt/N2, mf/N2]
    log(f"a2={a2:5.1f} (truth {tr:5.2f}): coverage nom={sweep[ia,0]:5.1f}% "
        f"prior={sweep[ia,1]:5.1f}% temper={sweep[ia,2]:5.1f}% full={sweep[ia,3]:5.1f}%")
np.save(f"{OUT}/_sweep.npy", np.vstack([a2_list, sweep.T, means.T]))

# ---------- (c) audit mechanism numbers (representative campaign) ----------
times0 = simulate(np.random.default_rng(7), a2_main)
ll_go0, ll_s0 = lls(times0)
tau = 100.0
x_grid = np.linspace(0., 2000., 401)
def R_curve(ll, prior, eta, model):
    lp = eta*ll + PRG[prior]; lp = lp - lp.max()
    p = np.exp(lp); p /= (p*W2).sum()
    out = np.empty(len(x_grid))
    for j, x in enumerate(x_grid):
        if model == "GO":
            f = np.exp(-A*np.exp(-B*(T+x))*(1-np.exp(-B*tau)))
        else:
            f = np.exp(-A*((1+B*(T+x))*np.exp(-B*(T+x)) - (1+B*(T+x+tau))*np.exp(-B*(T+x+tau))))
        out[j] = (p*f*W2).sum()
    return out
R_nom = R_curve(ll_go0, NOM, 1.0, "GO")
R_low = np.min([R_curve(ll_go0, pr, eta, "GO") for pr in priors for eta in etas], axis=0)
def R_true_f(x):
    r = a1*np.exp(-b1*(T+x))*(1-np.exp(-b1*tau)) \
      + a2_main*np.exp(-b2*(T+x-tc))*(1-np.exp(-b2*tau))
    return np.exp(-r)
def first_x(c, th):
    idx = np.where(c >= th)[0]
    return x_grid[idx[0]] if len(idx) else np.inf
c_test_h, c_recall = 0.05, 400.0
r0s = 0.96
xn, xr = first_x(R_nom, r0s), first_x(R_low, r0s)
Rn_at = R_nom[np.searchsorted(x_grid, xn)]
Rr_at = R_low[np.searchsorted(x_grid, xr)]
perc_n = c_test_h*xn + c_recall*(1-Rn_at)          # developer's PERCEIVED costs
perc_r = c_test_h*xr + c_recall*(1-Rr_at)
true_n = c_test_h*xn + c_recall*(1-R_true_f(xn))   # ex-post TRUE costs
true_r = c_test_h*xr + c_recall*(1-R_true_f(xr))
log(f"\n=== Audit mechanism (r0*={r0s}) ===")
log(f"Nominal rule: x={xn:.0f} h, perceived dev cost={perc_n:.1f}, true dev cost={true_n:.1f}, true R={R_true_f(xn):.3f}")
log(f"Robust rule:  x={xr:.0f} h, perceived dev cost={perc_r:.1f}, true dev cost={true_r:.1f}, true R={R_true_f(xr):.3f}")
log(f"Perceived saving from deviating to nominal: {perc_r - perc_n:.1f}")
log(f"Minimal expected audit penalty qF for incentive compatibility: {perc_r - perc_n:.1f}")
log(f"(e.g., audit prob q=0.10 -> fine F >= {(perc_r-perc_n)/0.10:.0f}; q=0.30 -> F >= {(perc_r-perc_n)/0.30:.0f})")

# ---------- figures ----------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})

# Fig 12: severity sweep coverage
fig, ax = plt.subplots(figsize=(5.0, 3.4))
lbl = ["Nominal GO", "Prior-robust GO ($\\eta$=1)", "Tempered GO ($\\Gamma$)", "Full {GO,S}$\\times\\Gamma$"]
col = ["#08519c", "#fd8d3c", "#cb181d", "#6a51a3"]
mk = ["o", "s", "^", "d"]
for i in range(4):
    ax.plot(a2_list, sweep[:, i], "-"+mk[i], color=col[i], lw=1.5, ms=4, label=lbl[i])
ax.set_xlabel("Dormant-mode fault content $a_2$ (misspecification severity)")
ax.set_ylabel("Coverage: P(upper estimate \u2265 truth) (%)")
ax.set_ylim(-3, 103)
ax.legend(frameon=False, fontsize=7.2, loc="center left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig12_severity.png"); plt.close(fig)

# Fig 13: regime bar chart, main config
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ks = ["nom","prior","model","temper","full"]
mns = [stats[k][0] for k in ks]; sds = [stats[k][1] for k in ks]
covs = [stats[k][2] for k in ks]
xs = np.arange(5)
cols = ["#08519c", "#fd8d3c", "#74c476", "#cb181d", "#6a51a3"]
ax.bar(xs, mns, yerr=sds, color=cols, alpha=0.85, capsize=3)
ax.axhline(truth, color="black", ls="--", lw=1.5)
ax.text(3.4, truth+0.6, f"true residual = {truth:.1f}", fontsize=8)
for i, c in enumerate(covs):
    ax.text(xs[i], mns[i]+sds[i]+0.8, f"{c:.0f}%", ha="center", fontsize=8)
ax.set_xticks(xs)
ax.set_xticklabels(["(i)\nNominal", "(ii)\nPrior-\nrobust", "(iii)\nModel-\nrobust",
                    "(iv)\nTempered", "(v)\nFull"], fontsize=7.5)
ax.set_ylabel("Mean upper estimate of $N_{res}$ ($\\pm$ SD)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig13_regimes.png"); plt.close(fig)

res.close()
print("PART 4 DONE")
