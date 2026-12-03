"""Step 1. SPI-6/SDI-6 dependence, nine copula families (ML, AIC/BIC, Cramer-von Mises with 300 parametric bootstrap replicates),
marginal models, Kendall-standardized MSDI, class frequencies, drought episodes, SPI/SDI discordance and lagged correlation
with a block bootstrap. Runtime ~15 s."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / 'data' / 'spi6_sdi6_monthly_1970_2018.csv')
OUT = str(ROOT / 'results'); FIG = str(ROOT / 'figures')
Path(OUT).mkdir(exist_ok=True); Path(FIG).mkdir(exist_ok=True)
import json, numpy as np, pandas as pd, pyvinecopulib as pv
from scipy import stats
from scipy.integrate import quad

d = pd.read_csv(DATA).rename(columns={'SPI6': 'SPI', 'SDI6': 'SDI', 'MSDI_conventional': 'SPI-SDI'}); dates = pd.to_datetime(d.Date)
x, y, m_old = d.SPI.values, d.SDI.values, d['SPI-SDI'].values; n = len(d)
labels = ['No drought', 'Abnormal', 'Moderate', 'Severe', 'Extreme']
cls = lambda v: np.select([np.asarray(v) > -0.5, np.asarray(v) > -1.0, np.asarray(v) > -1.5, np.asarray(v) > -2.0], [0, 1, 2, 3], 4)
R = {}
R['n'] = n; R['start'] = f'{dates.min():%Y-%m}'; R['end'] = f'{dates.max():%Y-%m}'
R['pearson'] = stats.pearsonr(x, y)[0]; R['spearman'] = stats.spearmanr(x, y)[0]; R['kendall'] = stats.kendalltau(x, y)[0]
D1 = lambda t: quad(lambda s: s/(np.exp(s)-1), 0, t)[0]/t
R['tau_frank_366'] = 1-4/3.66*(1-D1(3.66)); R['tau_gumbel_157'] = 1-1/1.57
# theta obtained if Spearman is plugged in the Kendall relation
R['theta_gumbel_from_spearman'] = 1/(1-R['spearman'])

U = pv.to_pseudo_obs(np.column_stack([x, y]))
tails = []
for q in [0.10, 0.15, 0.20]:
    tails.append(dict(q=q, lamL=np.mean((U[:,0] <= q) & (U[:,1] <= q))/q, lamU=np.mean((U[:,0] > 1-q) & (U[:,1] > 1-q))/q))

fams = {'Gaussian': (pv.BicopFamily.gaussian, 0), 'Student t': (pv.BicopFamily.student, 0),
        'Frank': (pv.BicopFamily.frank, 0), 'Clayton': (pv.BicopFamily.clayton, 0),
        'Gumbel': (pv.BicopFamily.gumbel, 0), 'Joe': (pv.BicopFamily.joe, 0),
        'Survival Gumbel': (pv.BicopFamily.gumbel, 180), 'Survival Clayton': (pv.BicopFamily.clayton, 180),
        'Survival Joe': (pv.BicopFamily.joe, 180)}
ctrl = pv.FitControlsBicop(parametric_method='mle')
fitted, rows = {}, []
for name, (fam, rot) in fams.items():
    c = pv.Bicop(family=fam, rotation=rot); c.fit(U, controls=ctrl)
    ll, k = c.loglik(U), c.npars
    # model-implied finite-q tail ratios
    qq = np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.9], [0.8, 0.8]])
    cq = c.cdf(qq)
    rows.append(dict(copula=name, params=', '.join(f'{p:.3f}' for p in c.parameters.ravel()), loglik=ll,
                     AIC=-2*ll+2*k, BIC=-2*ll+k*np.log(n), tau=float(c.parameters_to_tau(c.parameters)),
                     L10=cq[0]/0.1, L20=cq[1]/0.2, U10=(1-2*0.9+cq[2])/0.1, U20=(1-2*0.8+cq[3])/0.2))
    fitted[name] = c
cop = pd.DataFrame(rows).sort_values('AIC').reset_index(drop=True)

def emp_cop(Uref, Ueval):
    return np.mean((Uref[None,:,0] <= Ueval[:,None,0]) & (Uref[None,:,1] <= Ueval[:,None,1]), axis=1)
def sn_stat(Uobs, c): return np.sum((emp_cop(Uobs, Uobs) - c.cdf(Uobs))**2)
def gof(c, B=300, seed=1):
    rng = np.random.default_rng(seed); s0 = sn_stat(U, c); sb = []
    for _ in range(B):
        Us = pv.to_pseudo_obs(c.sample(n, seeds=[int(rng.integers(1e9))]))
        cb = pv.Bicop(family=c.family, rotation=c.rotation); cb.fit(Us, controls=ctrl); sb.append(sn_stat(Us, cb))
    return s0, np.mean(np.array(sb) >= s0)
g = [gof(fitted[nm]) for nm in cop.copula]
cop['Sn'] = [a for a, _ in g]; cop['p_CvM'] = [b for _, b in g]
cop.to_csv(OUT + '/copulas.csv', index=False)

# marginals
mrows = []
for nm, v in [('SPI', x), ('SDI', y)]:
    for dn, dist in [('Normal', stats.norm), ('Logistic', stats.logistic)]:
        par = dist.fit(v); ll = dist.logpdf(v, *par).sum()
        mrows.append(dict(index=nm, dist=dn, loc=par[0], scale=par[1], AIC=2*2-2*ll, BIC=2*np.log(n)-2*ll,
                          KS=stats.kstest(v, dist(*par).cdf).statistic, KS_p=stats.kstest(v, dist(*par).cdf).pvalue))
pd.DataFrame(mrows).to_csv(OUT + '/marginals.csv', index=False)

# corrected MSDI (Gumbel + Kendall function)
ps, pl = stats.norm.fit(x), stats.logistic.fit(y)
gum = fitted['Gumbel']; th = gum.parameters[0, 0]
u, v = stats.norm(*ps).cdf(x), stats.logistic(*pl).cdf(y)
C = np.clip(gum.cdf(np.column_stack([u, v])), 1e-10, 1-1e-10)
K = np.clip(C - C*np.log(C)/th, 1e-10, 1-1e-10)
msdi = stats.norm.ppf(K); msdi_noK = stats.norm.ppf(C)
R['theta_gumbel'] = th; R['lambdaU_gumbel'] = 2-2**(1/th)
R['msdi_mean'] = msdi.mean(); R['msdi_sd'] = msdi.std(ddof=1); R['msdi_ks_p'] = stats.kstest(msdi, 'norm').pvalue
R['msdiold_mean'] = m_old.mean(); R['msdiold_sd'] = m_old.std(ddof=1)
R['msdinoK_mean'] = msdi_noK.mean(); R['msdinoK_ks_p'] = stats.kstest(msdi_noK, 'norm').pvalue
# check: conventional index equals Phi^-1(C_Frank(3.66))
fr = pv.Bicop(family=pv.BicopFamily.frank, parameters=np.array([[3.66]]))
R['orig_reproduced_maxabs'] = float(np.max(np.abs(stats.norm.ppf(fr.cdf(np.column_stack([u, v]))) - m_old)))
theo = np.diff(stats.norm.cdf([-np.inf, -2, -1.5, -1, -0.5, np.inf]))[::-1]*100
freq = pd.DataFrame({'N01': theo, 'SPI': np.bincount(cls(x), minlength=5)/n*100, 'SDI': np.bincount(cls(y), minlength=5)/n*100,
                     'MSDI_orig': np.bincount(cls(m_old), minlength=5)/n*100, 'MSDI_new': np.bincount(cls(msdi), minlength=5)/n*100,
                     'MSDI_new_count': np.bincount(cls(msdi), minlength=5)}, index=labels)
freq.to_csv(OUT + '/frequencies.csv')
R['extreme_years'] = {nm: sorted(set(int(a) for a in dates[vv <= -2].dt.year)) for nm, vv in
                      [('SPI', x), ('SDI', y), ('MSDI_orig', m_old), ('MSDI_new', msdi)]}
R['severe_or_worse_years_new'] = sorted(set(int(a) for a in dates[msdi <= -1.5].dt.year))
# drought episodes (MSDI_new <= -1) runs
runs = []; cur = None
for t, val in enumerate(msdi):
    if val <= -1:
        if cur is None: cur = [t, t]
        else: cur[1] = t
    elif cur is not None: runs.append(cur); cur = None
if cur: runs.append(cur)
R['episodes_moderate_plus'] = [dict(start=f'{dates[a]:%Y-%m}', end=f'{dates[b]:%Y-%m}', months=b-a+1, min=float(msdi[a:b+1].min())) for a, b in runs if b-a+1 >= 3]
# discordance between SPI and SDI (drought = <= -0.5)
dS, dQ, dM = x <= -0.5, y <= -0.5, msdi <= -0.5
R['discord'] = dict(both=int((dS & dQ).sum()), spi_only=int((dS & ~dQ).sum()), sdi_only=int((~dS & dQ).sum()), none=int((~dS & ~dQ).sum()),
                    msdi_drought_when_both=float(dM[dS & dQ].mean()), msdi_drought_when_spi_only=float(dM[dS & ~dQ].mean()),
                    msdi_drought_when_sdi_only=float(dM[~dS & dQ].mean()), msdi_drought_when_none=float(dM[~dS & ~dQ].mean()))
R['cls_agree_spi'] = float(np.mean(cls(msdi) == cls(x))); R['cls_agree_sdi'] = float(np.mean(cls(msdi) == cls(y)))
# MSDI never milder than min? check MSDI <= min(SPI,SDI) share
R['msdi_le_min'] = float(np.mean(msdi <= np.minimum(x, y)))
# lag analysis
cc = [(k, float(np.corrcoef(x[:n-k], y[k:])[0, 1])) for k in range(13)]
R['ccf'] = cc; R['lag_opt'] = max(cc, key=lambda a: a[1])
# block bootstrap of optimal lag
rng = np.random.default_rng(7); L = 24; lags = []
for _ in range(1000):
    starts = rng.integers(0, n-L, n//L+1); idx = np.concatenate([np.arange(s, s+L) for s in starts])[:n]
    xs, ys = x[idx], y[idx]
    lags.append(int(np.argmax([np.corrcoef(xs[:n-k], ys[k:])[0, 1] for k in range(13)])))
R['lag_boot_ci'] = [int(np.percentile(lags, 2.5)), int(np.percentile(lags, 97.5))]; R['lag_boot_mode'] = int(np.bincount(lags).argmax())
R['acf1'] = dict(SPI=float(pd.Series(x).autocorr(1)), SDI=float(pd.Series(y).autocorr(1)), MSDI=float(pd.Series(msdi).autocorr(1)))
R['tails'] = tails
pd.DataFrame({'Date': dates, 'SPI': x, 'SDI': y, 'MSDI_orig': m_old, 'MSDI_new': msdi, 'C': C, 'K': K}).to_csv(OUT + '/msdi_series.csv', index=False)
json.dump({'params_marg': dict(spi=ps, sdi=pl)} | R, open(OUT + '/partA.json', 'w'), indent=1, default=float)
print(cop.round(3).to_string()); print(pd.DataFrame(mrows).round(4).to_string()); print(freq.round(1).to_string())
print(json.dumps({k: R[k] for k in R if k not in ('ccf',)}, indent=1, default=float))
