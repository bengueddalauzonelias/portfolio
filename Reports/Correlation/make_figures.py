# Figures of the correlation report (correlation_report.tex), written to Reports/Correlation/figures :
# - rolling_rmse.png, dcc_rmse.png : extracted from the executed notebooks of Models/Correlation (run them first) ;
# - constant.png, ewma_vs_realised.png : realised correlation by horizon and EWMA forecast, on two example baskets ;
# - cible_poids.png, cible_rmse.png, cible_niveau.png, cible_exemple.png : (A)DCC with moving long-run targets, from the
#   caches of dcc_correlation.ipynb (dcc_results*.pkl) ;
# - cible_calibree.png : half-lives of Qbar and Nbar calibrated per basket (dcc_results_qbar_cal.pkl).
import base64, json, os, pickle, sys, warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "..", "Models", "Correlation")
OUT = os.path.join(HERE, "figures")
sys.path.insert(0, MODELS)
warnings.filterwarnings("ignore")
import constant_correlation as cc      # noqa: E402
import dcc_correlation as dc           # noqa: E402

os.makedirs(OUT, exist_ok=True)
HORIZONS = cc.HORIZONS
X = np.array(list(HORIZONS.values())) / 252
LABELS_FR = ["1 m", "2 m", "3 m", "6 m", "1 an", "2 ans", "3 ans", "5 ans"]
# categorical slots 1-3 of the reference palette (validated, all pairs) ; benchmarks in neutral greys
C_FIXED, C_ROLL, C_EW = "#2a78d6", "#eb6834", "#1baf7a"
C_CONST, C_HIST, C_EWMA = "#52514e", "#8d8c86", "#b5b4ad"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 10, "lines.linewidth": 2, "legend.frameon": False})


# ----------------------------------------------------------------------------------------------------------------------
# Figures of the notebooks
# ----------------------------------------------------------------------------------------------------------------------

def notebook_figure(notebook, source_start, name):
    nb = json.load(open(os.path.join(MODELS, notebook), encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "".join(c["source"]).startswith(source_start):
            png = next(o["data"]["image/png"] for o in c["outputs"] if "image/png" in o.get("data", {}))
            open(os.path.join(OUT, name), "wb").write(base64.b64decode(png))
            return
    raise ValueError(f"{notebook} : no cell starting with {source_start!r}")


notebook_figure("rolling_correlation.ipynb", "x = np.array(list(HORIZONS.values())) / 252\nfig, ax = plt.subplots(1, 2",
                "rolling_rmse.png")
notebook_figure("dcc_correlation.ipynb", "x = np.array(list(HORIZONS.values())) / 252\nfig, ax = plt.subplots(1, 2",
                "dcc_rmse.png")


# ----------------------------------------------------------------------------------------------------------------------
# Moving targets
# ----------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------
# Realised correlation by horizon, EWMA against the realised correlation
# ----------------------------------------------------------------------------------------------------------------------

px = pd.read_csv(os.path.join(HERE, "..", "..", "Data", "Equity", "Universe_Daily_AdjClose.csv"), index_col="Date",
                 parse_dates=True)
import ewma_correlation as ew          # noqa: E402

SHADES = {"1m": ("#b7d3f5", "réalisée sur le dernier mois"), "1y": ("#2a78d6", "réalisée sur la dernière année"),
          "5y": ("#0d3f80", "réalisée sur les 5 dernières années")}
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for k, name in enumerate(["Total / Air Liquide", "BNP / SocGen"]):
    r = cc.basket_returns(px, cc.BASKETS[name])
    for h, (c, lab) in SHADES.items():
        ax[k].plot(cc.realised_correlation(r, HORIZONS[h]).iloc[:, 0], color=c, lw=0.7 if h == "1m" else 1.8,
                   label=lab)
    ax[k].axhline(r.corr().iloc[0, 1], color="#52514e", ls="--", lw=1.2, label="constante sur tout l'historique")
    ax[k].set_title(name, fontsize=10); ax[k].set_ylim(-0.4, 1)
ax[0].set_ylabel("corrélation"); ax[0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "constant.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for k, name in enumerate(["Total / Air Liquide", "L'Oréal / Danone"]):
    r = cc.basket_returns(px, cc.BASKETS[name])
    E = cc.fit_garch(r)[1].values
    ll = [np.sum(ew.daily_correlation_loglik(E, ew.ewma_correlation_path(E, lam))[ew.BURN_IN:]) for lam in ew.GRID]
    lam = ew.GRID[int(np.argmax(ll))]
    a, b = r.columns
    ax[k].plot(cc.realised_correlation(r, 252).iloc[:, 0].shift(-251), color="#0b0b0b", lw=2,
               label="réalisée sur l'année suivante")
    ax[k].plot(ew.ewma_forecast(r, lam).iloc[ew.BURN_IN:, 0], color="#2a78d6", lw=1, label=f"EWMA, λ = {lam:.4f}")
    ax[k].plot(r[a].expanding(504).corr(r[b]), color="#eb6834", lw=1.8, label="constante, fenêtre croissante")
    ax[k].set_title(name, fontsize=10); ax[k].set_ylim(-0.2, 1)
ax[0].set_ylabel("corrélation"); ax[0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "ewma_vs_realised.png"), dpi=200); plt.close(fig)


def load(name):
    with open(os.path.join(MODELS, name), "rb") as f:
        return pickle.load(f)


V = {"fixed": load("dcc_results.pkl"), "3y": load("dcc_results_qbar756.pkl"), "hl1y": load("dcc_results_qbar_hl252.pkl")}
BEST = "ADCC-GJR, Gaussian copula"
for name in cc.BASKETS:                                   # historical 3-year correlation on the same windows
    sums = cc._Sums(cc.basket_returns(px, cc.BASKETS[name]).values)
    for res in V.values():
        for label, f in res[name]["forecasts"].items():
            s = np.arange(len(f["realised"])) * 21 + 504
            f["hist3y"] = sums.corr(np.maximum(s - 756, 0), s)


def rmse(v, model, label):
    return np.array([np.sqrt(np.mean((V[v][n]["forecasts"][label][model] - V[v][n]["forecasts"][label]["realised"]) ** 2))
                     for n in cc.BASKETS])


def log_axis(ax):
    ax.set_xscale("log"); ax.set_xticks(X); ax.set_xticklabels(LABELS_FR); ax.minorticks_off(); ax.set_xlabel("horizon")


# weights of the long-run level : expanding mean, flat 3-year window, exponential weights
age = np.arange(0, 252 * 6)
t_now = 252 * 15
fig, ax = plt.subplots(figsize=(10, 3.6))
for w, lab, c, ls in [(np.full_like(age, 1 / t_now, dtype=float), "toute l'histoire (15 ans)", C_FIXED, "-"),
                      (np.where(age < 756, 1 / 756, 0.0), "fenêtre plate 3 ans", C_ROLL, "-"),
                      ((1 - 0.5 ** (1 / 252)) * 0.5 ** (age / 252), "exponentiel, demi-vie 1 an", C_EW, "-")]:
    ax.plot(age / 252, 252 * w, ls, color=c, label=lab)
ax.set_xlabel("âge de l'observation (années)"); ax.set_ylabel("poids × 252")
ax.set_title("Poids d'une observation dans le niveau de long terme")
ax.legend(); plt.tight_layout(); fig.savefig(os.path.join(OUT, "cible_poids.png"), dpi=200); plt.close(fig)

# RMSE by horizon and ratio to the fixed targets
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for model, v, lab, c, ls in [("constant", "fixed", "constante", C_CONST, "-"), ("EWMA", "fixed", "EWMA", C_EWMA, ":"),
                             ("hist3y", "fixed", "historique 3 ans", C_HIST, "--"),
                             (BEST, "fixed", "ADCC copule, cible fixe", C_FIXED, "-"),
                             (BEST, "3y", "ADCC copule, 3 ans plats", C_ROLL, "-"),
                             (BEST, "hl1y", "ADCC copule, demi-vie 1 an", C_EW, "-")]:
    y = [np.median(rmse(v, model, l)) for l in HORIZONS]
    ax[0].plot(X, y, "o" + ls, color=c, ms=4, label=lab)
ax[0].set_ylabel("RMSE médiane"); ax[0].set_ylim(0.09, 0.26); ax[0].set_title("RMSE hors échantillon (médiane sur 20 paniers)")
ax[0].legend(fontsize=8.5)
names = {"DCC-GARCH": "DCC-GARCH", BEST: "ADCC copule gaussienne"}
for (model, lab), ls in zip(names.items(), ["--", "-"]):
    for v, c in [("3y", C_ROLL), ("hl1y", C_EW)]:
        y = [np.median(rmse(v, model, l) / rmse("fixed", model, l)) for l in HORIZONS]
        ax[1].plot(X, y, "o" + ls, color=c, ms=4, label=f"{lab}, {'3 ans plats' if v == '3y' else 'demi-vie 1 an'}")
ax[1].axhline(1, color=C_FIXED, lw=1.2)
ax[1].text(X[0], 1.004, "cible fixe", color="#52514e", fontsize=8.5, va="bottom")
ax[1].set_ylabel("RMSE / RMSE à cible fixe"); ax[1].set_title("Ratio médian à la cible fixe, par modèle")
ax[1].legend(fontsize=8)
for a in ax:
    log_axis(a)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "cible_rmse.png"), dpi=200); plt.close(fig)

# long-run level corr(Qbar_t) of the Gaussian-copula ADCC
show = ["Total / Air Liquide", "Orange / Sanofi", "L'Oréal / Pernod", "BNP / SocGen"]
fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), sharey=True)
for ax, name in zip(axes.flat, show):
    r = cc.basket_returns(px, cc.BASKETS[name])
    _, E, _, _ = dc.fit_marginals(r, "gjr")
    Z = stats.norm.ppf(dc.pit(E, len(E)))
    N = Z.shape[1]
    _, _, i, j = dc.ew._entries(N)
    for w, lab, c in [(10 ** 9, "moyenne de tout le passé", C_FIXED), (756, "fenêtre plate 3 ans", C_ROLL),
                      (("ewma", 252), "exponentiel, demi-vie 1 an", C_EW)]:
        Q = dc.target_path(Z, w)[0]
        rbar = (Q[:, N:] / np.sqrt(Q[:, i] * Q[:, j])).mean(1)[1:]
        ax.plot(r.index[dc.BURN_IN:], rbar[dc.BURN_IN:], color=c, lw=1.6, label=lab)
        print(f"{name:22s} {lab:28s} end {rbar[-1]:.3f}")
    ax.set_title(name, fontsize=10)
for a in axes[:, 0]:
    a.set_ylabel("niveau de long terme")
axes[0, 0].legend(fontsize=8.5)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "cible_niveau.png"), dpi=200); plt.close(fig)

# 1-year forecasts on two baskets
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, name in zip(axes, ["Total / Air Liquide", "L'Oréal / Pernod"]):
    f, fe = V["fixed"][name]["forecasts"]["1y"], V["hl1y"][name]["forecasts"]["1y"]
    d = V["fixed"][name]["starts"][:len(f["realised"])]
    ax.plot(d, f["realised"].mean(1), color=C_CONST, lw=1.4, label="réalisée sur l'année suivante")
    ax.plot(d, f["constant"].mean(1), ":", color=C_HIST, lw=1.4, label="constante")
    ax.plot(d, f[BEST].mean(1), color=C_FIXED, lw=1.6, label="ADCC copule, cible fixe")
    ax.plot(d, fe[BEST].mean(1), color=C_EW, lw=1.6, label="ADCC copule, demi-vie 1 an")
    ax.set_title(name, fontsize=10)
axes[0].set_ylabel("corrélation"); axes[0].legend(fontsize=8.5)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "cible_exemple.png"), dpi=200); plt.close(fig)
# separate half-lives of Qbar and Nbar calibrated per basket (section 11 of dcc_correlation.ipynb)
V["cal"] = load("dcc_results_qbar_cal.pkl")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for (model, lab), ls in zip(names.items(), ["--", "-"]):
    for col, c, smp in [("rmse is", C_FIXED, "dans l'échantillon"), ("rmse oos", C_ROLL, "hors échantillon")]:
        y = []
        for label in HORIZONS:
            t_cal = pd.concat({n: V["cal"][n]["table"] for n in cc.BASKETS}).set_index(["horizon", "model"], append=True)
            t_ref = pd.concat({n: V["hl1y"][n]["table"] for n in cc.BASKETS}).set_index(["horizon", "model"], append=True)
            q = (t_cal[col] / t_ref[col]).xs((label, model), level=["horizon", "model"])
            y.append(q.median())
        ax[0].plot(X, y, "o" + ls, color=c, ms=4, label=f"{lab}, {smp}")
ax[0].axhline(1, color=C_EW, lw=1.2)
ax[0].text(X[-1], 1.001, "demi-vie commune 1 an", ha="right", va="bottom", color="#52514e", fontsize=8.5)
ax[0].set_ylabel("RMSE calibrée / RMSE demi-vie 1 an"); log_axis(ax[0]); ax[0].legend(fontsize=8)
ax[0].set_title("Demi-vies calibrées par panier : ratio médian")
op = pd.concat({n: V["cal"][n]["oos_params"][BEST] for n in cc.BASKETS}, names=["basket", "date"]).reset_index()
for h, c, lab in [("hQ", C_FIXED, r"$h_Q$ (niveau $\bar Q$)"), ("hN", C_ROLL, r"$h_N$ (niveau $\bar N$)")]:
    q = op.groupby(op["date"].dt.year)[h].quantile([0.25, 0.5, 0.75]).unstack()   # re-estimation dates : one a year
    ax[1].fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.18, lw=0)
    ax[1].plot(q.index, q[0.5], "o-", color=c, ms=3.5, label=f"{lab}, médiane et écart interquartile")
ax[1].axhline(252, color=C_EW, lw=1.2, label="demi-vie commune 1 an")
ax[1].set_yscale("log"); ax[1].set_yticks(dc.HALF_LIVES); ax[1].set_yticklabels(dc.HALF_LIVES); ax[1].minorticks_off()
ax[1].set_ylabel("demi-vie (jours ouvrés)"); ax[1].set_xlabel("année de ré-estimation")
ax[1].set_xticks(range(2006, 2027, 4)); ax[1].legend(fontsize=8)
ax[1].set_title("ADCC copule gaussienne : demi-vies choisies à chaque ré-estimation")
plt.tight_layout(); fig.savefig(os.path.join(OUT, "cible_calibree.png"), dpi=200); plt.close(fig)
print("figures written to", OUT)
