"""Step 3. Figures 3-7 of the manuscript (vector PDF and 300-dpi PNG). Figures 1 (location map) and 2 (observed and simulated
SDI-6 at gauge 12415) are not generated here."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / 'data' / 'spi6_sdi6_monthly_1970_2018.csv')
OUT = str(ROOT / 'results'); FIG = str(ROOT / 'figures')
Path(OUT).mkdir(exist_ok=True); Path(FIG).mkdir(exist_ok=True)
import json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, pyvinecopulib as pv
from matplotlib.patches import FancyBboxPatch
from scipy import stats
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5,
                     'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
W = 7.0  # inches, full text width
S = pd.read_csv(OUT + '/msdi_series.csv', parse_dates=['Date'])
A = json.load(open(OUT + '/partA.json')); BC = json.load(open(OUT + '/partBC.json'))
CL = ['#4a9a5b', '#f2d14b', '#f08c2c', '#d7301f', '#67000d']
labels = ['No drought', 'Abnormal', 'Moderate', 'Severe', 'Extreme']
cls = lambda v: np.select([np.asarray(v) > -0.5, np.asarray(v) > -1.0, np.asarray(v) > -1.5, np.asarray(v) > -2.0], [0, 1, 2, 3], 4)
def save(fig, name): fig.savefig(f'{FIG}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/{name}.png', bbox_inches='tight'); plt.close(fig)
import os; os.makedirs(FIG, exist_ok=True)

# ---------- Figure 3: workflow and network ----------
fig, ax = plt.subplots(figsize=(W, 3.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis('off')
def box(x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#333', lw=0.7))
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=7.2, linespacing=1.2)
def arr(x0, y0, x1, y1): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333'))
ax.text(0, 48.5, '(a) Index construction', fontsize=9, fontweight='bold')
top = [(0, 'Precipitation\n26 gauges\n(CLICOM)', '#dbe9f6'), (16.5, 'Runoff\nEvalHid\n(Témez)', '#dbe9f6'),
       (33, 'SPI-6, SDI-6\n1970–2018\nn = 583', '#e5f2e0'), (49.5, 'Marginals\nNormal (SPI)\nLogistic (SDI)', '#e5f2e0'),
       (66, 'Copula:\n9 families,\nMLE, AIC;\nGumbel', '#fdebd3'), (82.5, 'MSDI =\nΦ⁻¹[K(C(u, v))]\nK: Kendall\nfunction', '#fdebd3')]
for x0, t, c in top: box(x0+0.6, 31, 14.3, 13, t, c)
for i in range(5): arr(top[i][0]+15.3, 37.5, top[i+1][0]+0.4, 37.5)
ax.text(0, 23.5, '(b) Forecast network with Monte Carlo dropout', fontsize=9, fontweight='bold')
bot = [(0, '20 inputs:\nSPI, SDI, MSDI\nat lags 0–5;\nmonth sin, cos', '#e5f2e0'), (16.5, 'Dense 256\nReLU\nL2 = 10⁻⁴\nDropout 0.2', '#efe3f6'),
       (33, 'Dense 128\nReLU\nL2 = 10⁻⁴\nDropout 0.2', '#efe3f6'), (49.5, 'Dense 1\nlinear\nMSDI(t + h)', '#efe3f6'),
       (66, 'T = 100 passes,\ndropout active\nat prediction', '#fdebd3'), (82.5, 'Mean forecast\n+ calibrated\n90% interval', '#fdebd3')]
for x0, t, c in bot: box(x0+0.6, 3, 14.3, 15.5, t, c)
for i in range(5): arr(bot[i][0]+15.3, 10.7, bot[i+1][0]+0.4, 10.7)
arr(89.75, 30.4, 89.75, 27.5); ax.plot([89.75, 7.75], [27.5, 27.5], color='#333', lw=0.8); arr(7.75, 27.5, 7.75, 19.0)
ax.text(48.5, 28.4, 'MSDI recomputed with transformations fitted on each training block only', ha='center', fontsize=7.4, style='italic')
save(fig, 'Fig3_framework')

# ---------- Figure 5: SPI, SDI, MSDI series ----------
fig, ax = plt.subplots(3, 1, figsize=(W, 5.6), sharex=True)
for a_, col, nm in zip(ax, ['SPI', 'SDI', 'MSDI_new'], ['SPI-6', 'SDI-6', 'MSDI']):
    v = S[col].values; a_.bar(S.Date, v, width=31, color=np.array(CL)[cls(v)], lw=0)
    for t in [-0.5, -1, -1.5, -2]: a_.axhline(t, color='#999', lw=0.4, ls='--')
    a_.axhline(0, color='k', lw=0.5); a_.set_ylim(-3.6, 3.6); a_.set_ylabel(nm)
    a_.text(0.005, 0.95, f'({"abc"[list(ax).index(a_)]})', transform=a_.transAxes, va='top', fontsize=9)
line, = ax[2].plot(S.Date, S.MSDI_conventional, color='k', lw=0.6)
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
h_ = [Patch(color=c, label=l) for c, l in zip(CL, labels)]
ax[0].legend(handles=h_, ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
ax[2].legend([tuple(Patch(color=c, lw=0) for c in CL), line], ['MSDI (with Kendall function)', 'Conventional index (without Kendall function)'],
             handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.99),
             frameon=False, borderaxespad=0, columnspacing=1.2, handlelength=1.7)
ax[2].set_xlabel('Year')
save(fig, 'Fig5_series')

# ---------- Figure 4: dependence and standardization ----------
fig, ax = plt.subplots(1, 3, figsize=(W, 2.6), gridspec_kw=dict(wspace=0.5))
U = pv.to_pseudo_obs(S[['SPI', 'SDI']].values); Z = stats.norm.ppf(U)
ax[0].scatter(Z[:, 0], Z[:, 1], s=3, color='#555', alpha=0.6, lw=0)
g = np.linspace(-3, 3, 150); GX, GY = np.meshgrid(g, g); P2 = np.column_stack([stats.norm.cdf(GX.ravel()), stats.norm.cdf(GY.ravel())])
for fam, th, c in [(pv.BicopFamily.gumbel, A['theta_gumbel'], '#d7301f')]:
    cp = pv.Bicop(family=fam, parameters=np.array([[th]]))
    dens = (cp.pdf(P2)*stats.norm.pdf(GX.ravel())*stats.norm.pdf(GY.ravel())).reshape(GX.shape)
    ax[0].contour(GX, GY, dens, levels=[0.01, 0.04, 0.09], colors=c, linewidths=0.8)
ax[0].plot([], [], color='#d7301f', label='Gumbel, θ = 1.35');
ax[0].legend(loc='lower left', frameon=False, fontsize=7.2, bbox_to_anchor=(-0.05, 1.0)); ax[0].set_xlabel('Normal score of SPI rank'); ax[0].set_ylabel('Normal score of SDI rank')
ax[0].set_xlim(-3, 3); ax[0].set_ylim(-3, 3)
z = np.linspace(-4, 3.5, 200); bins = np.arange(-4, 3.6, 0.25)
ax[1].hist(S.MSDI_conventional, bins=bins, density=True, color='#bbb', label='Φ⁻¹(C)')
ax[1].hist(S.MSDI_new, bins=bins, density=True, histtype='step', color='#d7301f', lw=1.1, label='Φ⁻¹(K(C))')
ax[1].plot(z, stats.norm.pdf(z), 'k--', lw=0.8, label='N(0, 1)'); ax[1].set_xlabel('MSDI'); ax[1].set_ylabel('Density')
ax[1].legend(frameon=False, fontsize=7.2, loc='lower left', bbox_to_anchor=(-0.05, 1.0))
cc = np.array(A['ccf']); ax[2].bar(cc[:, 0], cc[:, 1], color='#777', width=0.7); ax[2].bar(cc[2, 0], cc[2, 1], color='#d7301f', width=0.7)
ax[2].axhline(1.96/np.sqrt(583), color='k', lw=0.5, ls=':'); ax[2].set_xlabel('Lag k (months)'); ax[2].set_ylabel('r[SPI(t), SDI(t + k)]')
ax[2].set_ylim(0, 0.45)
for k_, a_ in enumerate(ax): a_.text(-0.42, 1.0, f'({"abc"[k_]})', transform=a_.transAxes, fontsize=9)
save(fig, 'Fig4_dependence')

# ---------- Figure 6: forecasts on test blocks ----------
P = pd.read_csv(OUT + '/forecast_preds.csv', parse_dates=['date'])
fig, ax = plt.subplots(3, 1, figsize=(W, 5.6), sharex=True)
for a_, h in zip(ax, [1, 3, 6]):
    q = P[P.h == h].sort_values('date')
    for blk, qb in q.groupby('block'):
        a_.fill_between(qb.date, qb.lo, qb.hi, color='#9ecae1', alpha=0.55, lw=0)
        a_.fill_between(qb.date, qb.lo_raw, qb.hi_raw, color='#3182bd', alpha=0.45, lw=0)
        a_.plot(qb.date, qb.obs, color='k', lw=1.1); a_.plot(qb.date, qb.mlp, color='#d7301f', lw=0.9)
        a_.plot(qb.date, qb.ridge, color='#2ca02c', lw=0.8, ls='--'); a_.plot(qb.date, qb.pers, color='#777', lw=0.7, ls=':')
    for t in [-0.5, -1, -1.5, -2]: a_.axhline(t, color='#ccc', lw=0.4)
    a_.set_ylim(-3.5, 3); a_.set_ylabel(f'MSDI, lead {h} mo')
    a_.text(0.005, 0.95, f'({"abc"[[1, 3, 6].index(h)]})', transform=a_.transAxes, va='top')
from matplotlib.lines import Line2D
hd = [Line2D([], [], color='k', lw=1.1, label='MSDI (target)'), Line2D([], [], color='#d7301f', label='MLP mean'),
      Line2D([], [], color='#2ca02c', ls='--', label='Ridge'), Line2D([], [], color='#777', ls=':', label='Persistence'),
      Patch(color='#3182bd', alpha=0.45, label='90% MC dropout only'), Patch(color='#9ecae1', alpha=0.55, label='90% calibrated')]
ax[0].legend(handles=hd, ncol=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
ax[2].set_xlabel('Year'); save(fig, 'Fig6_forecast')

# ---------- Figure 7: confusion matrices (pooled test blocks, lead 1) ----------
fig, ax = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw=dict(wspace=0.35))
short = ['No', 'Abn', 'Mod', 'Sev', 'Ext']
for a_, key, t in zip(ax, ['mlp_h1', 'ridge_h1'], ['(a) MLP with MC dropout', '(b) Ridge regression']):
    M = np.array(BC['cm'][key]['M']); rs = M.sum(1, keepdims=True); Mn = np.divide(M, rs, where=rs > 0, out=np.zeros_like(M, float))
    a_.imshow(Mn, cmap='YlOrRd', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5): a_.text(j, i, f'{M[i, j]}', ha='center', va='center', fontsize=8, color='white' if Mn[i, j] > 0.6 else 'k')
    a_.set_xticks(range(5)); a_.set_yticks(range(5)); a_.set_xticklabels(short); a_.set_yticklabels(short)
    a_.set_xlabel('Predicted class'); a_.set_ylabel('Target class (copula MSDI)')
    c = BC['cm'][key]; a_.set_title(f'{t}\naccuracy = {c["acc"]*100:.1f}%, weighted κ = {c["kappa_w"]:.2f}', fontsize=8.5)
    for s in a_.spines.values(): s.set_visible(False)
save(fig, 'Fig7_confusion')
print('ok')
