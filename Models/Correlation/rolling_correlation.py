# Is the realised correlation of a basket of two or three stocks well approximated by a rolling historical correlation ?
# (Models/Correlation/rolling_correlation.ipynb ; same baskets, horizons and H0 as constant_correlation.py)
# Forecast of the correlation over the window [s, s + H) : the correlation of the last L business days [s - L, s),
# L = 252 (1 year), 504 (2 years) or 1260 (5 years). The windows start every 21 days once 5 years of history are
# available, so that the three rolling windows are always full and are compared on the same windows ; the benchmark is
# the expanding-window constant of constant_correlation.py (correlation of all the days [0, s)) on the same windows.
# A short window follows the level shifts of the correlation but is estimated with more noise.
# As in constant_correlation.py the statistics are compared with their distribution under H0 "the true conditional
# correlation is the rolling 1-year correlation" (cc.simulate_h0 : filtered bootstrap conditional on the observed
# volatilities and on the observed rolling 1-year correlation path). Tests :
# - Monte Carlo test on the RMSE of each forecast, two-sided ; noise floor (RMSE between the realised and the true
#   correlation of the window under H0) and excess RMSE sqrt(RMSE^2 - floor^2)
# - Monte Carlo test of the gain over the expanding window : D = RMSE^2(rolling) - RMSE^2(expanding), two-sided against
#   its distribution under H0
# - Diebold-Mariano test of equal squared error against the expanding window (Newey-West variance)
# - Mincer-Zarnowitz regression realised = a + b forecast, Wald test of (a, b) = (0, 1)
# - Benjamini-Hochberg correction for the 20 baskets, and a check of the size of the tests on simulated data where H0
#   is true
import numpy as np
import pandas as pd

import constant_correlation as cc
import ewma_correlation as ew

HORIZONS, BASKETS = cc.HORIZONS, cc.BASKETS
ROLLING = {"1y": 252, "2y": 504, "5y": 1260}
FORECASTS = ["expanding"] + [f"rolling {k}" for k in ROLLING]
MIN_HISTORY = max(ROLLING.values())


# ----------------------------------------------------------------------------------------------------------------------
# Realised and forecast correlations (vectorised over simulations)
# ----------------------------------------------------------------------------------------------------------------------

def window_starts(T, H, step=21, min_history=MIN_HISTORY):
    return np.arange(min_history, T - H + 1, step)


def forecasts(X, horizons, step=21, min_history=MIN_HISTORY, rolling=ROLLING):
    """ For returns X (..., T, N) and each horizon H : realised correlation of each pair over [s, s + H) and the
    forecasts known at s (expanding window [0, s), rolling windows [s - L, s)), arrays (..., K, P) with K windows. """
    T = X.shape[-2]
    sums = cc._Sums(X)
    out = {}
    for H in horizons:
        s = window_starts(T, H, step, min_history)
        f = {"starts": s, "realised": sums.corr(s, s + H), "expanding": sums.corr(np.zeros_like(s), s)}
        for k, L in rolling.items():
            f[f"rolling {k}"] = sums.corr(np.maximum(s - L, 0), s)
        out[H] = f
    return out


def rmse(f):
    """ RMSE of each forecast, pooled over the windows and the pairs of the basket, shape (...,). """
    return {k: np.sqrt(np.mean((f[k] - f["realised"]) ** 2, axis=(-2, -1))) for k in FORECASTS}


# ----------------------------------------------------------------------------------------------------------------------
# One basket
# ----------------------------------------------------------------------------------------------------------------------

def analyse_basket(r, horizons=HORIZONS, n_sims=1000, step=21, min_history=MIN_HISTORY, seed=0, chunk=100):
    """ Observed RMSE of each forecast, their distribution under H0 (n_sims CCC-GARCH bootstrap paths of the same
    length), Monte Carlo, Diebold-Mariano and Mincer-Zarnowitz tests. Returns "basket" (one row per horizon and
    forecast) and the GARCH parameters. """
    Hs = list(horizons.values())
    obs = forecasts(r.values, Hs, step, min_history)
    params, resid, vol = cc.fit_garch(r)
    setup = cc.h0_setup(resid, vol)
    rng = np.random.default_rng(seed)
    sims = {H: {k: [] for k in FORECASTS + ["noise"]} for H in Hs}
    for k in range(0, n_sims, chunk):
        X = cc.simulate_h0(params, resid, vol, min(chunk, n_sims - k), rng, setup)
        for H, f in forecasts(X, Hs, step, min_history).items():
            for name, v in rmse(f).items():
                sims[H][name].append(v)
            true = setup["true"].corr(f["starts"], f["starts"] + H)          # true correlation of the windows
            sims[H]["noise"].append(np.sqrt(np.mean((f["realised"] - true) ** 2, axis=(-2, -1))))
    sims = {H: {name: np.concatenate(v) for name, v in d.items()} for H, d in sims.items()}

    rows = []
    for label, H in horizons.items():
        f, s = obs[H], sims[H]
        o = rmse(f)
        lags = int(np.ceil(H / step)) - 1                                 # overlapping windows
        err2 = {k: np.mean((f[k] - f["realised"]) ** 2, axis=1) for k in FORECASTS}   # (K,), mean over the pairs
        floor2 = np.mean(s["noise"] ** 2)
        for name in FORECASTS:
            row = {"horizon": label, "H": H, "forecast": name, "n_windows": len(f["starts"]), "rmse": o[name],
                   "rmse H0 median": np.median(s[name]), "rmse H0 5%": np.quantile(s[name], 0.05),
                   "rmse H0 95%": np.quantile(s[name], 0.95), "rmse p MC": cc.mc_pvalue(s[name], o[name]),
                   "noise floor": np.sqrt(floor2), "excess": np.sqrt(max(o[name] ** 2 - floor2, 0.0))}
            if name != "expanding":
                d_obs = o[name] ** 2 - o["expanding"] ** 2
                d_sim = s[name] ** 2 - s["expanding"] ** 2
                row["ratio vs expanding"] = o[name] / o["expanding"]
                row["ratio vs expanding H0 median"] = np.median(s[name] / s["expanding"])
                row["gain p MC"] = cc.mc_pvalue(d_sim, d_obs)
                row["DM stat"], row["DM p-value"] = ew.diebold_mariano(err2[name] - err2["expanding"], lags)
            mz = ew.mincer_zarnowitz(f["realised"], f[name], lags)
            row.update({f"MZ {k}": v for k, v in mz.items()})
            rows.append(row)
    return {"basket": pd.DataFrame(rows), "garch": params, "start": r.index[0], "end": r.index[-1], "n_days": len(r)}


def analyse_all(px, baskets=BASKETS, horizons=HORIZONS, n_sims=1000, verbose=True, **kw):
    out = {}
    for k, (name, basket) in enumerate(baskets.items()):
        out[name] = analyse_basket(cc.basket_returns(px, basket), horizons, n_sims, seed=k, **kw)
        if verbose:
            print(f"{k + 1:2d}/{len(baskets)} {name}")
    return out


def stack(results):
    """ Concatenate the "basket" tables of all the baskets. """
    return pd.concat({name: res["basket"] for name, res in results.items()}, names=["basket"]).reset_index(level=0)


def rolling_correlation(r, L):
    """ Correlation of each pair over the last L days ending at t (pandas, for the plots). """
    return cc.realised_correlation(r, L)
