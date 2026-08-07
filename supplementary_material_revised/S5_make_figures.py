"""Regenerate figures with no text overlap (legends placed below axes) and
build a research-methodology flowchart. Recomputes only what each figure needs,
using identical settings to analysis parts 1-4."""
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "/home/claude/ress"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 300})

def legend_below(ax, ncol=2, fs=7.6):
    ax.legend(frameon=False, fontsize=fs, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=ncol)

# ================= NTDS machinery (identical to parts 1 and 3) =============
intervals = np.array([9,12,11,4,7,2,5,8,5,7,1,6,1,9,4,1,3,3,6,1,11,33,7,91,2,1], float)
t = np.cumsum(intervals); n = len(t); T = t[-1]
a_grid = np.linspace(26.01, 220.0, 600)
b_grid = np.linspace(1e-4, 0.06, 600)
A, B = np.meshgrid(a_grid, b_grid, indexing="ij")
def trapw(g):
    w = np.empty_like(g); w[1:-1]=(g[2:]-g[:-2])/2
    w[0]=(g[1]-g[0])/2; w[-1]=(g[-1]-g[-2])/2; return w
W2 = np.outer(trapw(a_grid), trapw(b_grid))
logA, logB = np.log(A), np.log(B)
def gamma_logpdf(x, mean, cv):
    k = 1.0/cv**2; r = k/mean
    return k*np.log(r) - gammaln(k) + (k-1)*np.log(x) - r*x
priors = [(ma,ca,mb) for ma in [30.,50.,90.] for ca in [0.5,1.0] for mb in [0.005,0.012,0.025]]
NOM = (50.,1.0,0.012); i_nom = priors.index(NOM)
def posterior(tt, TT, pr):
    nn = len(tt)
    ll = nn*logA + nn*logB - B*tt.sum() - A*(1-np.exp(-B*TT))
    lp = ll + gamma_logpdf(A, pr[0], pr[1]) + gamma_logpdf(B, pr[2], 1.0)
    lp -= lp.max(); p = np.exp(lp); p /= (p*W2).sum(); return p
def post_E(p, f): return (p*f*W2).sum()
posts = [posterior(t, T, pr) for pr in priors]

# ---- Fig data fit (legend below) ----
fig, ax = plt.subplots(figsize=(5.4, 3.8))
tt = np.linspace(0, 600, 300)
m_means = np.array([[post_E(p, A*(1-np.exp(-B*s))) for s in tt] for p in posts])
ax.fill_between(tt, m_means.min(0), m_means.max(0), color="#9ecae1", alpha=0.6,
                label="Envelope of posterior means over $\\Gamma_0$")
ax.plot(tt, m_means[i_nom], color="#08519c", lw=1.6,
        label="Posterior mean $m(t)$, nominal prior")
ax.step(np.concatenate(([0], t)), np.arange(0, n+1), where="post",
        color="black", lw=1.2, label="Observed cumulative failures (NTDS)")
ax.axvline(T, color="gray", ls=":", lw=1)
ax.text(T+10, 1.5, "$T$ = 250 d", color="gray", fontsize=8)
ax.set_xlabel("Test time $t$ (days)")
ax.set_ylabel("Cumulative number of failures")
legend_below(ax, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_data_fit.png", bbox_inches="tight"); plt.close(fig)

# ---- cost and regret machinery ----
c_test, c_fix, c_field = 0.20, 1.0, 60.0
x_grid = np.linspace(0., 3000., 601)
EF = np.empty((19, len(x_grid))); ER = np.empty_like(EF)
p_all = posts + [posterior(t, T, NOM)]
for j, x in enumerate(x_grid):
    found = A*(np.exp(-B*T) - np.exp(-B*(T+x)))
    resd  = A*np.exp(-B*(T+x))
    for i, p in enumerate(p_all):
        EF[i, j] = post_E(p, found); ER[i, j] = post_E(p, resd)
CC = c_test*x_grid[None,:] + c_fix*EF[:18] + c_field*ER[:18]
copt = CC.min(1); REG = CC - copt[:, None]
mm = CC.max(0); j_mm = int(np.argmin(mm)); x_mm = x_grid[j_mm]
j_nm = int(np.argmin(CC[i_nom])); x_nm = x_grid[j_nm]
mreg = REG.max(0); j_mr = int(np.argmin(mreg)); x_mr = x_grid[j_mr]

# ---- Fig cost minimax (annotations clear of curves) ----
fig, ax = plt.subplots(figsize=(5.4, 3.8))
for i in range(18):
    ax.plot(x_grid, CC[i], color="#bdbdbd", lw=0.7)
ax.plot(x_grid, CC[i_nom], color="#08519c", lw=1.6, label="Nominal prior expected cost")
ax.plot(x_grid, mm, color="#cb181d", lw=1.8, label="Worst case envelope over $\\Gamma_0$")
ax.plot([], [], color="#bdbdbd", lw=0.7, label="Individual priors in $\\Gamma_0$")
ax.axvline(x_nm, color="#08519c", ls="--", lw=1)
ax.axvline(x_mm, color="#cb181d", ls="--", lw=1)
ymax = ax.get_ylim()[1]
ax.text(x_nm-40, ymax*0.93, f"$x^*_{{nom}}$ = {x_nm:.0f} d", color="#08519c",
        fontsize=8, ha="right")
ax.text(x_mm+40, ymax*0.93, f"$x^*_{{\\Gamma}}$ = {x_mm:.0f} d", color="#cb181d",
        fontsize=8, ha="left")
ax.set_xlabel("Additional testing time $x$ (days)")
ax.set_ylabel("Posterior expected cost $\\rho(\\pi, x)$")
ax.set_xlim(0, 2400)
legend_below(ax, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_cost_minimax.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig regret (annotations above, staggered, no rotation) ----
fig, ax = plt.subplots(figsize=(5.4, 3.8))
for i in range(18):
    ax.plot(x_grid, REG[i], color="#bdbdbd", lw=0.7)
ax.plot(x_grid, mreg, color="#cb181d", lw=1.8, label="Worst case regret envelope")
ax.plot([], [], color="#bdbdbd", lw=0.7, label="Per prior regret curves")
for xv, col, lab, yfrac in [(x_nm, "#08519c", "$x^*_{nom}$ = 905", 0.97),
                            (x_mr, "#cb181d", "$x^*_{reg}$ = 1065", 0.86),
                            (x_mm, "#6a51a3", "$x^*_{\\Gamma}$ = 1600", 0.97)]:
    ax.axvline(xv, color=col, ls="--", lw=1)
    ax.text(xv+25, 320*yfrac, lab, color=col, fontsize=8, ha="left")
ax.set_xlabel("Additional testing time $x$ (days)")
ax.set_ylabel("Posterior expected regret")
ax.set_xlim(0, 2400); ax.set_ylim(0, 320)
legend_below(ax, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig10_regret.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig sequential (legend below) ----
tau, r0 = 60.0, 0.5
ks = list(range(6, n+1))
seq_nom, seq_low, seq_high, Ts = [], [], [], []
for k in ks:
    tk = t[:k]; Tk = tk[-1]
    f = np.exp(-A*np.exp(-B*Tk)*(1-np.exp(-B*tau)))
    vals = [post_E(posterior(tk, Tk, pr), f) for pr in priors]
    seq_nom.append(post_E(posterior(tk, Tk, NOM), f))
    seq_low.append(min(vals)); seq_high.append(max(vals)); Ts.append(Tk)
fig, ax = plt.subplots(figsize=(5.4, 3.8))
ax.fill_between(Ts, seq_low, seq_high, color="#fdd0a2", alpha=0.7,
                label="Predictive reliability band over $\\Gamma_0$")
ax.plot(Ts, seq_nom, color="#08519c", lw=1.6, marker="o", ms=3, label="Nominal prior")
ax.plot(Ts, seq_low, color="#cb181d", lw=1.6, marker="s", ms=3, label="Robust lower bound")
ax.axhline(r0, color="gray", ls=":", lw=1)
ax.text(15, r0+0.012, "$r_0$ = 0.5", color="gray", fontsize=8)
ax.set_xlabel("Campaign time at evaluation, $T_k$ (days)")
ax.set_ylabel("Certify now mission reliability")
ax.set_ylim(0, 0.6)
legend_below(ax, ncol=3, fs=7.2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig9_sequential.png", bbox_inches="tight"); plt.close(fig)

# ================= AI misspec figure (legend below, label repositioned) ====
a1, b1, a2v, b2, tc, TA = 38.0, 0.030, 22.0, 0.0035, 120.0, 300.0
def m_true(s):
    s = np.asarray(s, float)
    return a1*(1-np.exp(-b1*s)) + np.where(s > tc, a2v*(1-np.exp(-b2*(s-tc))), 0.0)
def simulate(rg):
    lam_max = a1*b1 + a2v*b2
    out, s = [], 0.0
    while True:
        s += rg.exponential(1.0/lam_max)
        if s > TA: break
        lam = a1*b1*np.exp(-b1*s) + (a2v*b2*np.exp(-b2*(s-tc)) if s > tc else 0.0)
        if rg.uniform() < lam/lam_max: out.append(s)
    return np.array(out)
times0 = simulate(np.random.default_rng(7))
ag2 = np.linspace(1.0, 220.0, 320); bg2 = np.linspace(5e-4, 0.12, 320)
A2, B2 = np.meshgrid(ag2, bg2, indexing="ij")
W22 = np.outer(trapw(ag2), trapw(bg2))
def post_ai(tt, pr):
    nn = len(tt)
    ll = nn*np.log(A2) + nn*np.log(B2) - B2*tt.sum() - A2*(1-np.exp(-B2*TA))
    lp = ll + gamma_logpdf(A2, pr[0], pr[1]) + gamma_logpdf(B2, pr[2], 1.0)
    lp -= lp.max(); p = np.exp(lp); p /= (p*W22).sum(); return p
p_nom_ai = post_ai(times0, (45.0, 0.5, 0.03))
fig, ax = plt.subplots(figsize=(5.4, 3.8))
ttA = np.linspace(0, 450, 300)
ax.step(np.concatenate(([0], times0)), np.arange(0, len(times0)+1), where="post",
        color="black", lw=1.1, label="Simulated AI test campaign")
ax.plot(ttA, m_true(ttA), color="#6a51a3", lw=1.6, ls="-.",
        label="True mean function (two modes)")
m_nom = np.array([(p_nom_ai*(A2*(1-np.exp(-B2*s)))*W22).sum() for s in ttA])
ax.plot(ttA, m_nom, color="#08519c", lw=1.6, label="Fitted single GO posterior mean")
ax.axvline(tc, color="gray", ls=":", lw=1)
ax.text(tc+6, 56, "$t_c$ = 120 h\n(dormant mode\nactivates)", color="gray", fontsize=7.2, va="top")
ax.axvline(TA, color="gray", ls="--", lw=0.8)
ax.text(TA+6, 4, "$T$ = 300 h", color="gray", fontsize=7.2)
ax.set_xlabel("Scenario test time (hours)")
ax.set_ylabel("Cumulative failures")
ax.set_ylim(0, 58)
legend_below(ax, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_misspec.png", bbox_inches="tight"); plt.close(fig)

# ================= regimes bar (labels clear) =================
st = np.load(f"{OUT}/_regimes.npy")   # rows: nom, prior, model, temper, full
truth = 11.72
fig, ax = plt.subplots(figsize=(5.4, 3.8))
xs = np.arange(5)
cols = ["#08519c", "#fd8d3c", "#74c476", "#cb181d", "#6a51a3"]
ax.bar(xs, st[:,0], yerr=st[:,1], color=cols, alpha=0.85, capsize=3)
ax.axhline(truth, color="black", ls="--", lw=1.5)
ax.text(0.05, truth+0.7, f"true residual = {truth:.1f}", fontsize=8)
for i in range(5):
    ax.text(xs[i], st[i,0]+st[i,1]+1.0, f"{st[i,2]:.0f}%", ha="center", fontsize=8)
ax.set_ylim(0, 32)
ax.set_xticks(xs)
ax.set_xticklabels(["(i)\nNominal", "(ii)\nPrior\nrobust", "(iii)\nModel\nrobust",
                    "(iv)\nTempered", "(v)\nFull"], fontsize=7.5)
ax.set_ylabel("Mean upper estimate of $N_{res}$ ($\\pm$ SD)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig13_regimes.png", bbox_inches="tight"); plt.close(fig)

# ================= severity sweep (legend below) =================
sw = np.load(f"{OUT}/_sweep.npy")
a2_list = sw[0]; cov = sw[1:5]
fig, ax = plt.subplots(figsize=(5.4, 3.8))
lbl = ["Nominal GO", "Prior robust GO ($\\eta$ = 1)", "Tempered GO", "Full {GO, S} robust"]
col = ["#08519c", "#fd8d3c", "#cb181d", "#6a51a3"]
mk = ["o", "s", "^", "d"]
for i in range(4):
    ax.plot(a2_list, cov[i], "-"+mk[i], color=col[i], lw=1.5, ms=4, label=lbl[i])
ax.set_xlabel("Dormant mode fault content $a_2$ (misspecification severity)")
ax.set_ylabel("Coverage: P(upper estimate $\\geq$ truth) (%)")
ax.set_ylim(-3, 108)
legend_below(ax, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig12_severity.png", bbox_inches="tight"); plt.close(fig)

# ================= research methodology flowchart =================
fig, ax = plt.subplots(figsize=(6.6, 7.4), dpi=300)
ax.set_xlim(0, 10); ax.set_ylim(0, 14.4); ax.axis("off")
def box(x, y, w, h, text, fc, fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                 fc=fc, ec="black", lw=0.9))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=11, lw=1.0, color="black"))
# Stage 1: inputs
box(0.3, 12.9, 4.4, 1.1, "Real failure data\nNTDS record: n = 26, T = 250 days", "#deebf7")
box(5.3, 12.9, 4.4, 1.1, "Synthetic AI test campaign\ntwo mode NHPP, known ground truth", "#deebf7")
# Stage 2: models
box(2.4, 11.2, 5.2, 1.0, "Step 1. Failure process modeling\nNHPP families: Goel Okumoto and S shaped", "#e5f5e0")
arr(2.5, 12.85, 4.0, 12.25); arr(7.5, 12.85, 6.0, 12.25)
# Stage 3: credal set
box(1.6, 9.5, 6.8, 1.0, "Step 2. Ambiguity representation\nextended credal set: priors x learning rates x model classes", "#e5f5e0")
arr(5.0, 11.15, 5.0, 10.55)
# Stage 4: inference
box(1.6, 7.8, 6.8, 1.0, "Step 3. Robust inference\nfractional posteriors by grid quadrature; upper and lower envelopes", "#e5f5e0")
arr(5.0, 9.45, 5.0, 8.85)
# Stage 5: decisions
box(0.3, 5.9, 4.5, 1.2, "Step 4a. Release timing\nnominal Bayes, Gamma minimax,\nGamma minimax regret", "#fee6ce")
box(5.2, 5.9, 4.5, 1.2, "Step 4b. Certification\nlower envelope chance constraint;\nsequential in campaign monitor", "#fee6ce")
arr(3.6, 7.75, 2.6, 7.15); arr(6.4, 7.75, 7.4, 7.15)
# Stage 6: validation
box(1.6, 4.1, 6.8, 1.1, "Step 5. Validation against ground truth\nMonte Carlo coverage studies; misspecification severity sweep", "#fee6ce")
arr(2.6, 5.85, 4.0, 5.25); arr(7.4, 5.85, 6.0, 5.25)
# Stage 7: game
box(1.6, 2.3, 6.8, 1.1, "Step 6. Regulator developer Stackelberg game\nequilibrium thresholds; audit penalty for incentive compatibility", "#fcbba1")
arr(5.0, 4.05, 5.0, 3.45)
# Stage 8: outputs
box(1.6, 0.4, 6.8, 1.2, "Outputs\nrobust release and certification rules; coverage guarantees;\npolicy levers: credal set floor, threshold, audit intensity", "#d9d9d9")
arr(5.0, 2.25, 5.0, 1.65)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_method.png", bbox_inches="tight")
plt.close(fig)
print("FIGURES DONE")
