"""
Part 2 (v2): AI perception module under scenario-based testing, with
STRUCTURAL misspecification, and an extended prior-likelihood credal set
(fractional/tempered posteriors) for robust certification.

Three rules compared against ground truth via Monte Carlo:
  (i)   nominal Bayes (single prior, eta=1)
  (ii)  prior-robust Gamma-minimax (18 priors, eta=1)
  (iii) extended robust: 18 priors x learning rates eta in {0.2, 0.5, 1.0}
Then: representative-campaign certification curves and the
regulator-developer Stackelberg game.
"""
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/claude/ress"
res = open(f"{OUT}/results_part2.txt", "w")
def log(s):
    print(s); res.write(s + "\n")

rng = np.random.default_rng(42)

# ---------------- ground truth ----------------
a1, b1 = 38.0, 0.030
a2, b2 = 22.0, 0.0035
tc, T  = 120.0, 300.0

def m_true(t):
    t = np.asarray(t, dtype=float)
    return a1*(1-np.exp(-b1*t)) + np.where(t > tc, a2*(1-np.exp(-b2*(t-tc))), 0.0)

def simulate_campaign(rg):
    lam_max = a1*b1 + a2*b2
    out, s = [], 0.0
    while True:
        s += rg.exponential(1.0/lam_max)
        if s > T: break
        lam = a1*b1*np.exp(-b1*s) + (a2*b2*np.exp(-b2*(s-tc)) if s > tc else 0.0)
        if rg.uniform() < lam/lam_max: out.append(s)
    return np.array(out)

true_resid_T = a1*np.exp(-b1*T) + a2*np.exp(-b2*(T-tc))
log(f"True process: mode1 (a={a1}, b={b1}); mode2 (a={a2}, b={b2}, t_c={tc}); T={T}")
log(f"True E[N(T)] = {m_true(T):.2f}; true residual content = {true_resid_T:.2f}")

# ---------------- analyst grid & precomputations ----------------
na, nb = 320, 320
a_grid = np.linspace(1.0, 220.0, na)
b_grid = np.linspace(5e-4, 0.12, nb)
A, B = np.meshgrid(a_grid, b_grid, indexing="ij")
def trapw(g):
    w = np.empty_like(g); w[1:-1] = (g[2:]-g[:-2])/2
    w[0] = (g[1]-g[0])/2; w[-1] = (g[-1]-g[-2])/2; return w
W2 = np.outer(trapw(a_grid), trapw(b_grid))
logA, logB = np.log(A), np.log(B)
oneminus = 1 - np.exp(-B*T)
resid_fun = A*np.exp(-B*T)
# fixed sort order for quantiles of residual content
ord_r = np.argsort(resid_fun.ravel())
r_sorted = resid_fun.ravel()[ord_r]

def gamma_logpdf(x, mean, cv):
    k = 1.0/cv**2; r = k/mean
    return k*np.log(r) - gammaln(k) + (k-1)*np.log(x) - r*x

nominal_prior = (45.0, 0.5, 0.03)
mu_a_set = [45.0, 70.0, 110.0]; cv_a_set = [0.5, 1.0]; mu_b_set = [0.003, 0.01, 0.03]
priors = [(ma, ca, mb) for ma in mu_a_set for ca in cv_a_set for mb in mu_b_set]
prior_grids = {pr: gamma_logpdf(A, pr[0], pr[1]) + gamma_logpdf(B, pr[2], 1.0)
               for pr in priors}
prior_grids[nominal_prior] = (gamma_logpdf(A, *nominal_prior[:2])
                              + gamma_logpdf(B, nominal_prior[2], 1.0))
etas = [0.2, 0.5, 1.0]
log(f"Nominal prior: {nominal_prior}; |priors|={len(priors)}, etas={etas}, "
    f"|extended credal set|={len(priors)*len(etas)}")

def loglik(times):
    n = len(times)
    return n*logA + n*logB - B*times.sum() - A*oneminus

def make_post(ll, prior, eta):
    lp = eta*ll + prior_grids[prior]
    lp -= lp.max()
    p = np.exp(lp); p /= (p*W2).sum()
    return p

def post_E(p, f): return (p*f*W2).sum()

def resid_q(p, qs):
    w = (p*W2).ravel()[ord_r]
    cw = np.cumsum(w); cw /= cw[-1]
    return np.interp(qs, cw, r_sorted)

# ---------------- Monte Carlo ----------------
NSIM = 400
nomM, robP, robE, covN, nobs = [], [], [], [], []
for s in range(NSIM):
    times = simulate_campaign(rng); nobs.append(len(times))
    ll = loglik(times)
    p_nom = make_post(ll, nominal_prior, 1.0)
    nm = post_E(p_nom, resid_fun); nomM.append(nm)
    lo, hi = resid_q(p_nom, [0.05, 0.95]); covN.append(lo <= true_resid_T <= hi)
    up_p, up_e = 0.0, 0.0
    for pr in priors:
        for eta in etas:
            v = post_E(make_post(ll, pr, eta), resid_fun)
            if eta == 1.0: up_p = max(up_p, v)
            up_e = max(up_e, v)
    robP.append(up_p); robE.append(up_e)
nomM, robP, robE = map(np.array, (nomM, robP, robE))
log(f"\nMonte Carlo N={NSIM} (mean n = {np.mean(nobs):.1f}):")
log(f"True residual: {true_resid_T:.2f}")
log(f"(i)  Nominal posterior mean: {nomM.mean():.2f} (sd {nomM.std():.2f}); "
    f"underestimation factor {true_resid_T/nomM.mean():.1f}x; "
    f"90% CI coverage {100*np.mean(covN):.1f}%; "
    f"P(mean >= truth) = {100*np.mean(nomM>=true_resid_T):.1f}%")
log(f"(ii) Prior-robust upper expectation (eta=1): {robP.mean():.2f} "
    f"(sd {robP.std():.2f}); P(>= truth) = {100*np.mean(robP>=true_resid_T):.1f}%")
log(f"(iii) Extended robust upper expectation: {robE.mean():.2f} "
    f"(sd {robE.std():.2f}); P(>= truth) = {100*np.mean(robE>=true_resid_T):.1f}%")

# ---------------- representative campaign ----------------
times0 = simulate_campaign(np.random.default_rng(7))
ll0 = loglik(times0)
log(f"\nRepresentative campaign: n = {len(times0)}")
p_nom0 = make_post(ll0, nominal_prior, 1.0)
ext_posts = [make_post(ll0, pr, eta) for pr in priors for eta in etas]
pri_posts = [make_post(ll0, pr, 1.0) for pr in priors]

tau = 100.0
x_grid = np.linspace(0.0, 2000.0, 401)
EXPBTx = {}
def R_curve(p):
    out = np.empty(len(x_grid))
    for j, x in enumerate(x_grid):
        f = np.exp(-A*np.exp(-B*(T+x))*(1-np.exp(-B*tau)))
        out[j] = post_E(p, f)
    return out

R_nom0 = R_curve(p_nom0)
R_low_pri = np.min([R_curve(p) for p in pri_posts], axis=0)
R_low_ext = np.min([R_curve(p) for p in ext_posts], axis=0)

def R_true_f(x):
    r = a1*np.exp(-b1*(T+x))*(1-np.exp(-b1*tau)) \
      + a2*np.exp(-b2*(T+x-tc))*(1-np.exp(-b2*tau))
    return np.exp(-r)
R_truth = R_true_f(x_grid)

def first_x(c, th):
    idx = np.where(c >= th)[0]
    return x_grid[idx[0]] if len(idx) else np.inf

r0 = 0.80
xc = {k: first_x(c, r0) for k, c in
      [("nominal", R_nom0), ("prior-robust", R_low_pri),
       ("extended-robust", R_low_ext), ("oracle", R_truth)]}
log(f"\nMission tau={tau}, r0={r0}; certification times (extra h) "
    f"and TRUE reliability achieved:")
for k, v in xc.items():
    log(f"  {k:16s}: x={v:7.0f}, true R = {R_true_f(v) if np.isfinite(v) else float('nan'):.3f}")
for rr in [0.7, 0.9]:
    log(f"  r0={rr}: nominal x={first_x(R_nom0,rr):.0f} (trueR={R_true_f(first_x(R_nom0,rr)):.3f}); "
        f"extended x={first_x(R_low_ext,rr):.0f} (trueR={R_true_f(first_x(R_low_ext,rr)):.3f})")

# ---------------- Stackelberg game ----------------
c_test_h, c_recall = 0.05, 400.0
C_soc, c_delay = 2000.0, 0.04
r0_grid = np.linspace(0.50, 0.97, 48)
rows = []
for rr in r0_grid:
    xr, xn = first_x(R_low_ext, rr), first_x(R_nom0, rr)
    if np.isinf(xr) or np.isinf(xn): continue
    Rtr, Rtn = R_true_f(xr), R_true_f(xn)
    rows.append((rr, xr, Rtr, C_soc*(1-Rtr)+c_delay*xr,
                 xn, Rtn, C_soc*(1-Rtn)+c_delay*xn,
                 c_test_h*xr + c_recall*(1-Rtr)))
rows = np.array(rows)
ir, im = int(np.argmin(rows[:,3])), int(np.argmin(rows[:,6]))
log(f"\nStackelberg (regulator leader); c_test={c_test_h}/h, c_recall={c_recall}, "
    f"C_soc={C_soc}, c_delay={c_delay}")
log(f"Robust regime equilibrium:  r0*={rows[ir,0]:.3f}, x={rows[ir,1]:.0f} h, "
    f"true R={rows[ir,2]:.3f}, societal loss={rows[ir,3]:.1f}, "
    f"developer cost={rows[ir,7]:.1f}")
log(f"Nominal regime equilibrium: r0*={rows[im,0]:.3f}, x={rows[im,4]:.0f} h, "
    f"true R={rows[im,5]:.3f}, societal loss={rows[im,6]:.1f}")
log(f"Societal loss reduction from mandating robust rule: "
    f"{rows[im,6]-rows[ir,3]:+.1f} ({100*(rows[im,6]-rows[ir,3])/rows[im,6]:.1f}%)")

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})

fig, ax = plt.subplots(figsize=(5.0, 3.4))
tt = np.linspace(0, 450, 400)
ax.step(np.concatenate(([0], times0)), np.arange(0, len(times0)+1),
        where="post", color="black", lw=1.1, label="Simulated AI test campaign")
ax.plot(tt, m_true(tt), color="#6a51a3", lw=1.6, ls="-.",
        label="True mean function (two modes)")
m_nom = np.array([post_E(p_nom0, A*(1-np.exp(-B*s))) for s in tt])
ax.plot(tt, m_nom, color="#08519c", lw=1.6,
        label="Fitted single-GO posterior mean (nominal)")
ax.axvline(tc, color="gray", ls=":", lw=1)
ax.text(tc+5, 1.5, "$t_c$ (dormant mode activates)", color="gray", fontsize=7.5)
ax.axvline(T, color="gray", ls="--", lw=0.8)
ax.set_xlabel("Scenario test time (hours)"); ax.set_ylabel("Cumulative failures")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_misspec.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0, 3.4))
bins = np.linspace(0, 45, 50)
ax.hist(nomM, bins=bins, color="#08519c", alpha=0.7, label="(i) Nominal posterior mean")
ax.hist(robP, bins=bins, color="#fd8d3c", alpha=0.6, label="(ii) Prior-robust upper exp.")
ax.hist(robE, bins=bins, color="#cb181d", alpha=0.5, label="(iii) Extended robust upper exp.")
ax.axvline(true_resid_T, color="black", lw=1.8, ls="--",
           label=f"True residual content ({true_resid_T:.1f})")
ax.set_xlabel("Residual fault content at end of campaign")
ax.set_ylabel(f"Frequency ({NSIM} campaigns)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_mc.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.plot(x_grid, R_nom0, color="#08519c", lw=1.6, label="Nominal predictive $R(x)$")
ax.plot(x_grid, R_low_pri, color="#fd8d3c", lw=1.4, label="Prior-robust lower bound")
ax.plot(x_grid, R_low_ext, color="#cb181d", lw=1.6, label="Extended-robust lower bound")
ax.plot(x_grid, R_truth, color="#6a51a3", lw=1.6, ls="-.", label="True $R(x)$ (oracle)")
ax.axhline(r0, color="gray", ls=":", lw=1)
ax.text(1700, r0+0.015, f"$r_0={r0}$", color="gray", fontsize=8)
ax.set_xlabel("Additional testing time $x$ (scenario-hours)")
ax.set_ylabel(f"Mission reliability, $\\tau$={tau:.0f} h")
ax.set_ylim(0, 1.0); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_cert_truth.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.plot(rows[:,0], rows[:,3], color="#cb181d", lw=1.6, label="Societal loss, robust regime")
ax.plot(rows[:,0], rows[:,6], color="#08519c", lw=1.6, label="Societal loss, nominal regime")
ax.plot(rows[ir,0], rows[ir,3], "o", color="#cb181d", ms=6)
ax.plot(rows[im,0], rows[im,6], "o", color="#08519c", ms=6)
ax.set_xlabel("Certification threshold $r_0$ announced by regulator")
ax.set_ylabel("Regulator (societal) expected loss")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8_game.png"); plt.close(fig)

res.close()
print("PART 2 DONE")
