"""
Robust Bayesian (Gamma-minimax) certification of safety-critical systems
under prior/model ambiguity.

Part 1: Real-data case study -- Naval Tactical Data System (NTDS) software
failure data (Jelinski & Moranda, 1972; analysed by Goel & Okumoto, 1979).
26 failures during the production (testing) phase; cumulative times in days.

Model: Goel-Okumoto NHPP, m(t) = a(1 - exp(-b t)), intensity a*b*exp(-b t).
Priors: a ~ Gamma, b ~ Gamma, independent; credal set Gamma of 18 priors.
Inference: full numerical posterior on a 2-D grid (no conjugacy assumed).

Outputs: figures (PNG, 300 dpi) and a results text file with all numbers
quoted in the manuscript.
"""
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20260612)
OUT = "/home/claude/ress"
res = open(f"{OUT}/results_part1.txt", "w")

def log(s):
    print(s)
    res.write(s + "\n")

# ----------------------------------------------------------------------
# 1. DATA: NTDS production-phase inter-failure times (days), n = 26.
#    Source: Jelinski & Moranda (1972); reproduced in Goel & Okumoto (1979).
# ----------------------------------------------------------------------
intervals = np.array([9, 12, 11, 4, 7, 2, 5, 8, 5, 7, 1, 6, 1, 9, 4, 1,
                      3, 3, 6, 1, 11, 33, 7, 91, 2, 1], dtype=float)
t = np.cumsum(intervals)        # cumulative failure times
n = len(t)
T = t[-1]                       # observation horizon = 250 days
log(f"NTDS data: n = {n} failures, T = {T:.0f} days")
log(f"failure times: {t.astype(int).tolist()}")

# ----------------------------------------------------------------------
# 2. LIKELIHOOD on a 2-D grid (a, b)
# ----------------------------------------------------------------------
a_grid = np.linspace(26.01, 220.0, 600)
b_grid = np.linspace(1e-4, 0.06, 600)
A, B = np.meshgrid(a_grid, b_grid, indexing="ij")
sum_t = t.sum()

loglik = (n * np.log(A) + n * np.log(B) - B * sum_t - A * (1 - np.exp(-B * T)))

# MLE (grid)
i_mle = np.unravel_index(np.argmax(loglik), loglik.shape)
a_mle, b_mle = a_grid[i_mle[0]], b_grid[i_mle[1]]
log(f"Grid MLE: a_hat = {a_mle:.2f}, b_hat = {b_mle:.5f}")
log(f"MLE expected residual faults a*exp(-bT) = {a_mle*np.exp(-b_mle*T):.2f}")

# ----------------------------------------------------------------------
# 3. CREDAL SET Gamma of priors
#    a ~ Gamma(mean mu_a, cv ca); b ~ Gamma(mean mu_b, cv 1.0)
#    mu_a in {30, 50, 90}; ca in {0.5, 1.0}; mu_b in {0.005, 0.012, 0.025}
#    -> 18 priors spanning optimistic..pessimistic beliefs.
# ----------------------------------------------------------------------
def gamma_logpdf(x, mean, cv):
    k = 1.0 / cv**2          # shape
    r = k / mean             # rate
    return k * np.log(r) - gammaln(k) + (k - 1) * np.log(x) - r * x

mu_a_set = [30.0, 50.0, 90.0]
cv_a_set = [0.5, 1.0]
mu_b_set = [0.005, 0.012, 0.025]
priors = [(ma, ca, mb) for ma in mu_a_set for ca in cv_a_set for mb in mu_b_set]
log(f"Credal set size: {len(priors)} priors")

# trapezoid weights for normalisation / expectations
def trapw(g):
    w = np.empty_like(g)
    w[1:-1] = (g[2:] - g[:-2]) / 2
    w[0] = (g[1] - g[0]) / 2
    w[-1] = (g[-1] - g[-2]) / 2
    return w
wa, wb = trapw(a_grid), trapw(b_grid)
W2 = np.outer(wa, wb)

posteriors = []   # normalised posterior densities on the grid, one per prior
for (ma, ca, mb) in priors:
    lp = loglik + gamma_logpdf(A, ma, ca)[...] + gamma_logpdf(B, mb, 1.0)
    lp -= lp.max()
    p = np.exp(lp)
    p /= (p * W2).sum()
    posteriors.append(p)

def post_E(p, f):
    """posterior expectation of f(A,B) under grid density p"""
    return (p * f * W2).sum()

# posterior summaries per prior
log("\nPosterior summaries per prior (mu_a, cv_a, mu_b | E[a], E[b], E[residual at T]):")
resid_T = A * np.exp(-B * T)
summ = []
for (pr, p) in zip(priors, posteriors):
    Ea, Eb, Er = post_E(p, A), post_E(p, B), post_E(p, resid_T)
    summ.append((pr, Ea, Eb, Er))
    log(f"  {pr}: E[a]={Ea:7.2f}  E[b]={Eb:8.5f}  E[N_res(T)]={Er:6.2f}")
Er_all = [s[3] for s in summ]
log(f"Range of E[residual faults at T=250]: [{min(Er_all):.2f}, {max(Er_all):.2f}]")

# ----------------------------------------------------------------------
# 4. DECISION PROBLEM: choose additional testing time x >= 0
#    C(x) = c_test * x + c_fix * E[faults found in (T, T+x]]
#                      + c_field * E[residual faults at T+x]
# ----------------------------------------------------------------------
c_test  = 0.20    # testing cost per day (normalised units)
c_fix   = 1.0     # cost per fault fixed during testing
c_field = 60.0    # cost per fault escaping to the field
log(f"\nCost ratios: c_test={c_test}/day, c_fix={c_fix}, c_field={c_field}")

x_grid = np.linspace(0.0, 3000.0, 601)
cost_curves = np.empty((len(priors), len(x_grid)))
for j, x in enumerate(x_grid):
    found = A * (np.exp(-B * T) - np.exp(-B * (T + x)))
    resid = A * np.exp(-B * (T + x))
    base = c_test * x
    for i, p in enumerate(posteriors):
        cost_curves[i, j] = base + c_fix * post_E(p, found) + c_field * post_E(p, resid)

x_opt_each = x_grid[np.argmin(cost_curves, axis=1)]
cost_opt_each = cost_curves.min(axis=1)
minimax_curve = cost_curves.max(axis=0)
j_mm = int(np.argmin(minimax_curve))
x_mm, c_mm = x_grid[j_mm], minimax_curve[j_mm]

# nominal single prior = "middle" prior (50, 1.0, 0.012)
i_nom = priors.index((50.0, 1.0, 0.012))
x_nom = x_opt_each[i_nom]
log(f"\nPer-prior Bayes-optimal additional testing time x*: "
    f"min={x_opt_each.min():.0f}, max={x_opt_each.max():.0f} days")
log(f"Nominal prior {priors[i_nom]}: x*_nominal = {x_nom:.0f} days, "
    f"cost = {cost_curves[i_nom].min():.2f}")
log(f"Gamma-minimax: x*_mm = {x_mm:.0f} days, worst-case cost = {c_mm:.2f}")
# regret of nominal rule under worst prior
j_nom = int(np.argmin(cost_curves[i_nom]))
worst_at_nom = cost_curves[:, j_nom].max()
log(f"Worst-case cost if nominal rule used: {worst_at_nom:.2f} "
    f"(excess over minimax: {worst_at_nom - c_mm:.2f}, "
    f"{100*(worst_at_nom-c_mm)/c_mm:.1f}%)")

# ----------------------------------------------------------------------
# 5. CERTIFICATION RULE: predictive mission reliability
#    R(x) = E[ exp(-a e^{-b(T+x)} (1 - e^{-b tau})) ], mission tau = 60 days
#    Certify at smallest x with  inf_Gamma R(x) >= r0
# ----------------------------------------------------------------------
tau = 60.0
r0 = 0.50
R_curves = np.empty((len(priors), len(x_grid)))
for j, x in enumerate(x_grid):
    f = np.exp(-A * np.exp(-B * (T + x)) * (1 - np.exp(-B * tau)))
    for i, p in enumerate(posteriors):
        R_curves[i, j] = post_E(p, f)
R_low = R_curves.min(axis=0)
R_high = R_curves.max(axis=0)
R_nom = R_curves[i_nom]

def first_x(curve, thresh):
    idx = np.where(curve >= thresh)[0]
    return x_grid[idx[0]] if len(idx) else np.inf

log(f"\nMission tau = {tau:.0f} days, threshold r0 = {r0}")
log(f"R(0): nominal = {R_nom[0]:.3f}, lower envelope = {R_low[0]:.3f}, "
    f"upper envelope = {R_high[0]:.3f}")
x_cert_nom = first_x(R_nom, r0)
x_cert_rob = first_x(R_low, r0)
log(f"Certification time, nominal rule:  x = {x_cert_nom:.0f} days")
log(f"Certification time, robust rule:   x = {x_cert_rob:.0f} days")
for rr in [0.6, 0.7, 0.8, 0.9]:
    log(f"  r0={rr}: nominal x={first_x(R_nom, rr):.0f}, robust x={first_x(R_low, rr):.0f}")

# ----------------------------------------------------------------------
# 6. FIGURES
# ----------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})

# Fig 1: data + posterior mean m(t) with band (nominal prior),
#        plus envelope of posterior means across the credal set
fig, ax = plt.subplots(figsize=(5.0, 3.4))
tt = np.linspace(0, 600, 400)
m_means = []
for p in posteriors:
    m_curve = np.array([post_E(p, A * (1 - np.exp(-B * s))) for s in tt])
    m_means.append(m_curve)
m_means = np.array(m_means)
ax.fill_between(tt, m_means.min(axis=0), m_means.max(axis=0),
                color="#9ecae1", alpha=0.6,
                label="Envelope of posterior means over $\\Gamma$")
ax.plot(tt, m_means[i_nom], color="#08519c", lw=1.6,
        label="Posterior mean $m(t)$, nominal prior")
ax.step(np.concatenate(([0], t)), np.arange(0, n + 1), where="post",
        color="black", lw=1.2, label="Observed cumulative failures (NTDS)")
ax.axvline(T, color="gray", ls=":", lw=1)
ax.text(T + 8, 2, "$T=250$ d", color="gray", fontsize=8)
ax.set_xlabel("Test time $t$ (days)")
ax.set_ylabel("Cumulative number of failures")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_data_fit.png")
plt.close(fig)

# Fig 2: posterior contours for two extreme priors + nominal
fig, ax = plt.subplots(figsize=(5.0, 3.4))
i_opt = priors.index((30.0, 0.5, 0.025))   # optimistic: few faults, fast detection
i_pes = priors.index((90.0, 0.5, 0.005))   # pessimistic: many faults, slow detection
for i, col, lab in [(i_opt, "#2ca25f", "Optimistic prior"),
                    (i_nom, "#08519c", "Nominal prior"),
                    (i_pes, "#cb181d", "Pessimistic prior")]:
    p = posteriors[i]
    lev = p.max() * np.array([0.05, 0.5])
    ax.contour(A, B, p, levels=lev, colors=col, linewidths=1.2)
    ax.plot([], [], color=col, label=lab)
ax.plot(a_mle, b_mle, "k*", ms=9, label="MLE")
ax.set_xlabel("Total expected faults $a$")
ax.set_ylabel("Detection rate $b$ (day$^{-1}$)")
ax.set_xlim(26, 180); ax.set_ylim(0, 0.045)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_posteriors.png")
plt.close(fig)

# Fig 3: cost curves + minimax envelope
fig, ax = plt.subplots(figsize=(5.0, 3.4))
for i in range(len(priors)):
    ax.plot(x_grid, cost_curves[i], color="#bdbdbd", lw=0.7)
ax.plot(x_grid, cost_curves[i_nom], color="#08519c", lw=1.6,
        label="Nominal-prior expected cost")
ax.plot(x_grid, minimax_curve, color="#cb181d", lw=1.8,
        label="Upper envelope $\\sup_\\Gamma$ (worst case)")
ax.axvline(x_nom, color="#08519c", ls="--", lw=1)
ax.axvline(x_mm, color="#cb181d", ls="--", lw=1)
ax.annotate(f"$x^*_{{nom}}$={x_nom:.0f} d", (x_nom, ax.get_ylim()[1]*0.0 + cost_curves[i_nom].min()),
            xytext=(x_nom + 30, cost_curves[i_nom].min() - 8), fontsize=8, color="#08519c")
ax.annotate(f"$x^*_{{\\Gamma\\!-\\!mm}}$={x_mm:.0f} d", (x_mm, c_mm),
            xytext=(x_mm + 30, c_mm + 12), fontsize=8, color="#cb181d")
ax.plot([], [], color="#bdbdbd", lw=0.7, label="Individual priors in $\\Gamma$")
ax.set_xlabel("Additional testing time $x$ (days)")
ax.set_ylabel("Posterior expected cost $\\rho(\\pi, x)$")
ax.set_xlim(0, 2400)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_cost_minimax.png")
plt.close(fig)

# Fig 4: reliability envelopes and certification thresholds
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.fill_between(x_grid, R_low, R_high, color="#fdd0a2", alpha=0.7,
                label="Predictive reliability band over $\\Gamma$")
ax.plot(x_grid, R_nom, color="#08519c", lw=1.6, label="Nominal prior")
ax.plot(x_grid, R_low, color="#cb181d", lw=1.6, label="Robust lower bound $R_L(x) = \\inf_\\Gamma R(x)$")
ax.axhline(r0, color="gray", ls=":", lw=1)
ax.text(2040, r0 + 0.012, f"$r_0={r0}$", color="gray", fontsize=8)
ax.axvline(x_cert_nom, color="#08519c", ls="--", lw=1)
ax.axvline(x_cert_rob, color="#cb181d", ls="--", lw=1)
ax.set_xlabel("Additional testing time $x$ (days)")
ax.set_ylabel(f"Mission reliability $R(x)$, $\\tau$ = {tau:.0f} d")
ax.set_xlim(0, 2400); ax.set_ylim(0, 1.0)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_reliability.png")
plt.close(fig)

np.save(f"{OUT}/_xgrid.npy", x_grid)
res.close()
print("PART 1 DONE")
