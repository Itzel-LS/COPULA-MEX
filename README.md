# Copula-based multivariate drought index (MSDI) and its probabilistic forecast

Code and data accompanying the manuscript by Itzel Luviano-Soto, Giovanni Flores-Fernandez, Bertha Olmos-Navarrete and Alfredo Raya

> **Forecasting a Copula-Based Multivariate Drought Index with Monte Carlo Dropout Neural Networks**
> *Water Resources Management* (under review, manuscript WARM-D-25-03741)

The workflow starts from the monthly six-month Standardized Precipitation Index (SPI-6) and Streamflow Drought Index (SDI-6) of the upper Angulo River basin (Michoacán, Mexico), June 1970 – December 2018 (583 months), and

1. selects the bivariate copula linking SPI-6 and SDI-6 among nine families by maximum likelihood, AIC/BIC and a Cramér–von Mises goodness-of-fit test with parametric bootstrap;
2. builds the MSDI by standardizing the joint probability with the Kendall distribution function, MSDI = Φ⁻¹[K_C(C(u, v))], and compares it with the conventional index Φ⁻¹[C(u, v)], computed with the same Gumbel copula and marginals;
3. benchmarks neural and simple surrogates of the closed-form index (accuracy and computing time);
4. forecasts the MSDI at lead times of 1, 3 and 6 months with a multilayer perceptron with Monte Carlo dropout, using blocked temporal validation, and compares it with climatology, persistence and ridge regression.

The R scripts used to compute SPI-6 and SDI-6 are in `R/`, but their input series (precipitation and runoff) and the hydrological model are **not** part of this repository (see [Scope](#scope)).

## Repository structure

```
.
├── data/
│   └── spi6_sdi6_monthly_1970_2018.csv   # input: monthly SPI-6 and SDI-6
├── R/
│   ├── spi_sdi_1970_2018.R              # SPI-6 and SDI-6, 1970–2018 (input series not included)
│   └── sdi_obs_sim.R                    # observed and simulated SDI-6 at gauge 12415 (input series not included)
├── src/
│   ├── 01_copulas_msdi.py               # copulas, marginals, Kendall-standardized MSDI, frequencies, lag
│   ├── 02_surrogate_forecast.py         # surrogates and timing; blocked forecast with MC dropout
│   └── 03_figures.py                    # Figures 3–7 of the manuscript
├── results/                             # outputs written by the scripts (reference copy included)
├── figures/                             # Figures 3–7 (PDF and PNG)
├── run_all.sh
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Data

`data/spi6_sdi6_monthly_1970_2018.csv`

| Column | Description |
|---|---|
| `Date` | Month (YYYY-MM), June 1970 – December 2018 |
| `SPI6` | Six-month Standardized Precipitation Index |
| `SDI6` | Six-month Streamflow Drought Index, from runoff simulated with a calibrated Témez model |

## Installation

Python 3.10 or later is recommended.

```bash
git clone https://github.com/Itzel-LS/COPULA-MEX.git
cd COPULA-MEX
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the analysis

```bash
bash run_all.sh
```

or step by step:

```bash
python src/01_copulas_msdi.py        # ~15 s
python src/02_surrogate_forecast.py  # ~10 min on 2 CPU cores
python src/03_figures.py             # ~10 s
```

Scripts can be run from any directory; paths are resolved relative to the repository root.

## Outputs and correspondence with the manuscript

| File in `results/` | Content | Manuscript |
|---|---|---|
| `marginals.csv` | Normal and logistic fits to SPI-6 and SDI-6 (AIC, BIC, KS) | Table 1 |
| `copulas.csv` | Nine copula families: parameters, log-likelihood, AIC, BIC, Kendall τ, tail ratios, Cramér–von Mises statistic and p-value | Table 2 |
| `frequencies.csv` | Frequency of drought classes for N(0, 1), SPI-6, SDI-6, conventional index and MSDI | Table 3 |
| `msdi_series.csv` | Monthly SPI-6, SDI-6, conventional index, MSDI, C(u, v) and K_C | Figs. 4–5 |
| `partA.json` | Dependence measures, marginal parameters, episodes, discordance, lagged correlation and bootstrap | Sect. 3 |
| `emulation.csv` | Surrogates of the closed-form MSDI: errors and time per 10⁶ evaluations | Sect. 3 |
| `forecast_summary.csv` | Forecast metrics by model and lead time (mean over blocks and seeds) | Table 4 |
| `forecast_detail.csv` | Metrics by model, lead time, block and seed | Online Resource 1 |
| `forecast_blockskill.csv`, `forecast_seedvar.csv` | Variability across blocks and seeds | Sect. 3, Online Resource 1 |
| `splits.csv` | Dates and sizes of training, early-stopping and test sets | Sect. 2.6, Online Resource 1 |
| `forecast_preds.csv` | Out-of-sample forecasts and 90% intervals | Fig. 6 |
| `partBC.json` | Confusion matrices, per-class precision/recall/F1, weighted κ | Fig. 7, Online Resource 1 |

In `msdi_series.csv` and `frequencies.csv`, `MSDI_new` is the MSDI (with the Kendall function) and `MSDI_conventional` is the conventional index (without it); both use the same Gumbel copula.

Figure 1 (location map) is prepared with GIS software, and Figure 2 (observed and simulated SDI-6 at gauge 12415) requires gauge and simulated flows; neither is generated by this code.

## Reproducibility

- All random procedures use fixed seeds: copula bootstrap (seed 1), lag bootstrap (seed 7) and neural networks (seeds 0–4).
- `results/` contains the reference outputs reported in the manuscript. Re-running the scripts with the package versions in `requirements.txt` reproduces all deterministic results (copulas, marginals, frequencies, climatology, persistence, ridge regression and data splits) up to the third decimal; for example, the Cramér–von Mises p-value of the Gumbel copula is 0.557 instead of 0.560.
- Neural-network results depend slightly on the TensorFlow version and hardware. With the versions listed, MLP metrics differ from the reference outputs by at most 0.003 in RMSE and 0.014 in any detection score, well below their variability across seeds (standard deviation of RMSE 0.02–0.03).
- TensorFlow runs on CPU with two threads; results on GPU or with different thread counts may differ slightly.

## Scope

The reproducible analysis starts from the drought indices. Not included:

- the Témez hydrological model, its calibration and the simulated runoff series;
- the precipitation, runoff and gauge-flow series read by the scripts in `R/`; with them, the scripts run in R 4.3.3 with SPEI 1.8.1;
- Figs. 1 and 2 of the manuscript.

## Citation

If you use this code or data, please cite the article (reference to be added upon publication) and this repository.

## License

Code: MIT License (see `LICENSE`). Data in `data/` and `results/`: Creative Commons Attribution 4.0 International (CC BY 4.0).
