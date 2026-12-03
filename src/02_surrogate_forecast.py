"""Step 2. (B) Surrogates of the closed-form MSDI and timing. (C) Blocked temporal forecast of MSDI at lead times of
1, 3 and 6 months with a 12-month gap: climatology, persistence, ridge regression and an MLP with Monte Carlo dropout
(T = 100, five seeds) and calibrated 90% intervals. Runtime ~10 min on 2 CPU cores."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / 'data' / 'spi6_sdi6_monthly_1970_2018.csv')
OUT = str(ROOT / 'results'); FIG = str(ROOT / 'figures')
Path(OUT).mkdir(exist_ok=True); Path(FIG).mkdir(exist_ok=True)
import os, json, time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, pandas as pd, pyvinecopulib as pv, tensorflow as tf
from scipy import stats
from scipy.interpolate import RegularGridInterpolator
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, cohen_kappa_score
tf.config.threading.set_inter_op_parallelism_threads(2); tf.config.threading.set_intra_op_parallelism_threads(2)

d = pd.read_csv(DATA).rename(columns={'SPI6': 'SPI', 'SDI6': 'SDI', 'MSDI_conventional': 'SPI-SDI'}); dates = pd.to_datetime(d.Date)
x, y = d.SPI.values, d.SDI.values; n = len(d)
cls = lambda v: np.select([np.asarray(v) > -0.5, np.asarray(v) > -1.0, np.asarray(v) > -1.5, np.asarray(v) > -2.0], [0, 1, 2, 3], 4)
ctrl = pv.FitControlsBicop(parametric_method='mle')

def fit_transform(x_fit, y_fit):
    ps, pl = stats.norm.fit(x_fit), stats.logistic.fit(y_fit)
    cop = pv.Bicop(family=pv.BicopFamily.gumbel); cop.fit(pv.to_pseudo_obs(np.column_stack([x_fit, y_fit])), controls=ctrl)
    th = cop.parameters[0, 0]
    def f(xa, ya):
        u, v = stats.norm(*ps).cdf(xa), stats.logistic(*pl).cdf(ya)
        C = np.clip(cop.cdf(np.column_stack([u, v])), 1e-12, 1-1e-12)
        return stats.norm.ppf(np.clip(C - C*np.log(C)/th, 1e-12, 1-1e-12))
    return f, th

def mets(yt, yp):
    return dict(R2=1-np.sum((yt-yp)**2)/np.sum((yt-yt.mean())**2), MAE=np.mean(np.abs(yt-yp)),
                RMSE=np.sqrt(np.mean((yt-yp)**2)), Acc=np.mean(cls(yt) == cls(yp)))

# ---------------- B. Emulation ----------------
f_full, th_full = fit_transform(x, y)
ms = f_full(x, y)
ntr = 524                                       # chronological split: test 2014-02..2018-12 (n = 59)
X2 = np.column_stack([x, y])
B = []
B.append(dict(model='Analytic (exact)', **mets(ms[ntr:], f_full(x[ntr:], y[ntr:]))))
g = np.linspace(-4, 4, 201); GX, GY = np.meshgrid(g, g, indexing='ij')
lut = RegularGridInterpolator((g, g), f_full(GX.ravel(), GY.ravel()).reshape(GX.shape))
B.append(dict(model='Look-up table 201x201', **mets(ms[ntr:], lut(X2[ntr:]))))
lin = LinearRegression().fit(X2[:ntr], ms[:ntr]); B.append(dict(model='Linear regression', **mets(ms[ntr:], lin.predict(X2[ntr:]))))
pol = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(X2[:ntr], ms[:ntr]); B.append(dict(model='Cubic polynomial', **mets(ms[ntr:], pol.predict(X2[ntr:]))))
def emu(seed):
    tf.keras.utils.set_random_seed(seed); reg = tf.keras.regularizers.l2(1e-4)
    i = tf.keras.Input((2,)); h = tf.keras.layers.Dense(256, 'relu', kernel_regularizer=reg)(i); h = tf.keras.layers.Dropout(0.2)(h)
    h = tf.keras.layers.Dense(128, 'relu', kernel_regularizer=reg)(h); m = tf.keras.Model(i, tf.keras.layers.Dense(1)(h))
    m.compile(tf.keras.optimizers.Adam(1e-3), 'mse'); nv = int(0.15*ntr)
    m.fit(X2[:ntr-nv], ms[:ntr-nv], validation_data=(X2[ntr-nv:ntr], ms[ntr-nv:ntr]), epochs=400, batch_size=32, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
    return m
em = []
for s in range(5):
    m = emu(s); em.append(dict(seed=s, **mets(ms[ntr:], m.predict(X2[ntr:], verbose=0).ravel())))
emd = pd.DataFrame(em); B.append(dict(model='MLP (mean of 5 seeds)', **emd.drop(columns='seed').mean().to_dict()))
B.append(dict(model='MLP (sd of 5 seeds)', **emd.drop(columns='seed').std().to_dict()))
# timing per 1e6 evaluations
rng = np.random.default_rng(0); Z = rng.normal(size=(1_000_000, 2))
tm = {}
t0 = time.perf_counter(); f_full(Z[:, 0], Z[:, 1]); tm['Analytic (exact)'] = time.perf_counter()-t0
t0 = time.perf_counter(); lut(np.clip(Z, -4, 4)); tm['Look-up table 201x201'] = time.perf_counter()-t0
t0 = time.perf_counter(); pol.predict(Z); tm['Cubic polynomial'] = time.perf_counter()-t0
t0 = time.perf_counter(); m.predict(Z, batch_size=8192, verbose=0); tm['MLP (mean of 5 seeds)'] = time.perf_counter()-t0
Bdf = pd.DataFrame(B); Bdf['time_1e6_s'] = Bdf.model.map(tm); Bdf.to_csv(OUT + '/emulation.csv', index=False)
print(Bdf.round(4).to_string())

# ---------------- C. Forecast ----------------
LAGS, GAP, HS, SEEDS, T_MC = 6, 12, [1, 3, 6], [0, 1, 2, 3, 4], 100
BLOCKS = [(1999, 2003), (2004, 2008), (2009, 2013), (2014, 2018)]
years, months = dates.dt.year.values, dates.dt.month.values
z90 = stats.norm.ppf(0.95)
def features(msr):
    cols = []
    for L in range(LAGS):
        for s in (x, y, msr): cols.append(np.r_[np.full(L, np.nan), s[:n-L]])
    cols += [np.sin(2*np.pi*months/12), np.cos(2*np.pi*months/12)]
    return np.column_stack(cols)
def build(nin, seed):
    tf.keras.utils.set_random_seed(seed); reg = tf.keras.regularizers.l2(1e-4)
    i = tf.keras.Input((nin,)); h = tf.keras.layers.Dense(256, 'relu', kernel_regularizer=reg)(i); h = tf.keras.layers.Dropout(0.2)(h)
    h = tf.keras.layers.Dense(128, 'relu', kernel_regularizer=reg)(h); h = tf.keras.layers.Dropout(0.2)(h)
    m = tf.keras.Model(i, tf.keras.layers.Dense(1)(h)); m.compile(tf.keras.optimizers.Adam(1e-3), 'mse'); return m
def crps_g(yt, mu, sd):
    zz = (yt-mu)/sd; return np.mean(sd*(zz*(2*stats.norm.cdf(zz)-1) + 2*stats.norm.pdf(zz) - 1/np.sqrt(np.pi)))
def sc(yt, yp, pers):
    obs, fc = yt <= -1, yp <= -1; r = mets(yt, yp); rm = r['RMSE']
    r.update(Skill=1-rm/np.sqrt(np.mean((yt-pers)**2)), POD=fc[obs].mean() if obs.any() else np.nan,
             FAR=(~obs[fc]).mean() if fc.any() else np.nan, n_obs_drought=int(obs.sum())); return r
rows, preds, split = [], [], []
for h in HS:
    for (y0, y1) in BLOCKS:
        te = np.where((years >= y0) & (years <= y1))[0]; te = te[te + h < n]; t0_ = te[0]
        tr = np.arange(LAGS-1, t0_ - GAP - h); fit_idx = np.arange(0, t0_ - GAP)
        f, th = fit_transform(x[fit_idx], y[fit_idx]); msr = f(x, y); X = features(msr)
        Xtr, Ytr, Xte, Yte = X[tr], msr[tr + h], X[te], msr[te + h]
        mu, sd = Xtr.mean(0), Xtr.std(0)+1e-9; Xtr, Xte = (Xtr-mu)/sd, (Xte-mu)/sd
        pers = msr[te]; nv = int(0.15*len(tr))
        base = dict(h=h, block=f'{y0}-{y1}', n_train=len(tr)-nv, n_val=nv, n_test=len(te), theta=th)
        split.append(dict(base, train_target=f'{dates[tr[0]+h]:%Y-%m} to {dates[tr[-nv-1]+h]:%Y-%m}',
                          val_target=f'{dates[tr[-nv]+h]:%Y-%m} to {dates[tr[-1]+h]:%Y-%m}', test_target=f'{dates[te[0]+h]:%Y-%m} to {dates[te[-1]+h]:%Y-%m}'))
        rows.append(dict(base, model='Climatology', **sc(Yte, np.zeros_like(Yte), pers)))
        rows.append(dict(base, model='Persistence', **sc(Yte, pers, pers)))
        rg0 = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr[:-nv], Ytr[:-nv]); s_r = np.std(Ytr[-nv:] - rg0.predict(Xtr[-nv:]))
        rg = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr, Ytr); pr = rg.predict(Xte)
        r = sc(Yte, pr, pers); r.update(Cov90=np.mean(np.abs(Yte-pr) <= z90*s_r), Width90=2*z90*s_r, CRPS=crps_g(Yte, pr, s_r))
        rows.append(dict(base, model='Ridge', **r))
        for s in SEEDS:
            m = build(X.shape[1], s)
            hist = m.fit(Xtr[:-nv], Ytr[:-nv], validation_data=(Xtr[-nv:], Ytr[-nv:]), epochs=300, batch_size=32, verbose=0,
                         callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
            mcv = np.stack([m(Xtr[-nv:], training=True).numpy().ravel() for _ in range(T_MC)])
            mct = np.stack([m(Xte, training=True).numpy().ravel() for _ in range(T_MC)])
            mean, lo, hi = mct.mean(0), np.quantile(mct, .05, 0), np.quantile(mct, .95, 0)
            s2 = max(np.mean((Ytr[-nv:] - mcv.mean(0))**2) - np.mean(mcv.var(0)), 0.0)   # aleatoric variance from internal validation
            sdt = np.sqrt(mct.var(0) + s2)
            r = sc(Yte, mean, pers)
            r.update(Cov90_raw=np.mean((Yte >= lo) & (Yte <= hi)), Width90_raw=np.mean(hi-lo), CRPS_raw=crps_g(Yte, mean, mct.std(0)+1e-9),
                     Cov90=np.mean(np.abs(Yte-mean) <= z90*sdt), Width90=np.mean(2*z90*sdt), CRPS=crps_g(Yte, mean, sdt),
                     epochs=len(hist.history['loss']), seed=s)
            rows.append(dict(base, model='MLP-MC dropout', **r))
            if s == 0:
                preds.append(pd.DataFrame(dict(h=h, block=base['block'], date=dates.values[te+h], obs=Yte, pers=pers, ridge=pr,
                                               mlp=mean, lo_raw=lo, hi_raw=hi, lo=mean-z90*sdt, hi=mean+z90*sdt)))
        print(f'h={h} {y0}-{y1} done', flush=True)
res = pd.DataFrame(rows); P = pd.concat(preds)
res.to_csv(OUT + '/forecast_detail.csv', index=False); P.to_csv(OUT + '/forecast_preds.csv', index=False); pd.DataFrame(split).to_csv(OUT + '/splits.csv', index=False)
cols = ['RMSE', 'MAE', 'R2', 'Skill', 'Acc', 'POD', 'FAR', 'Cov90_raw', 'Width90_raw', 'Cov90', 'Width90', 'CRPS_raw', 'CRPS']
summ = res.groupby(['h', 'model', 'block'])[cols].mean().groupby(['h', 'model']).mean()
summ.to_csv(OUT + '/forecast_summary.csv'); print(summ.round(3).to_string())
seedvar = res[res.model == 'MLP-MC dropout'].groupby(['h', 'seed'])[['RMSE', 'R2', 'Skill', 'Cov90']].mean().groupby('h').agg(['mean', 'std'])
seedvar.to_csv(OUT + '/forecast_seedvar.csv'); print(seedvar.round(3).to_string())
blockvar = res[res.model.isin(['MLP-MC dropout', 'Ridge'])].groupby(['h', 'model', 'block'])['Skill'].mean().unstack()
blockvar.to_csv(OUT + '/forecast_blockskill.csv'); print(blockvar.round(3).to_string())
# pooled test confusion matrices, h = 1 (seed 0)
labels = ['No drought', 'Abnormal', 'Moderate', 'Severe', 'Extreme']; cm = {}
for nm in ['mlp', 'ridge', 'pers']:
    for h in HS:
        q = P[P.h == h]; a, b = cls(q.obs), cls(q[nm])
        M = confusion_matrix(a, b, labels=range(5)); pr_, rc_, f1_, sup = precision_recall_fscore_support(a, b, labels=range(5), zero_division=0)
        cm[f'{nm}_h{h}'] = dict(M=M.tolist(), precision=pr_.tolist(), recall=rc_.tolist(), f1=f1_.tolist(), support=sup.tolist(),
                                acc=float(np.mean(a == b)), kappa_w=float(cohen_kappa_score(a, b, weights='linear')))
json.dump(dict(theta_full=th_full, emu_seeds=em, cm=cm), open(OUT + '/partBC.json', 'w'), indent=1, default=float)
print(json.dumps({k: (v['acc'], v['kappa_w']) for k, v in cm.items()}, indent=1))
