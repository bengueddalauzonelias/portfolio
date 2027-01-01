# Preliminary tests on the 20 baskets of the correlation study (Models/Correlation/preliminary_tests.ipynb), run before
# the forecasting studies (constant, rolling, EWMA, DCC) :
# - marginals of the 23 stocks : fat tails, autocorrelation, volatility clustering, GARCH(1,1)-t persistence
# - synchronisation (Epps effect) : correlation of non-overlapping h-day returns against the daily one, every pair
# - constancy : Fisher homogeneity across calendar years (raw returns and GARCH residuals, every pair) ; multivariate
#   Engle-Sheppard test (every basket)
# - constant (CCC), integrated (EWMA) and mean-reverting (DCC) conditional correlation : likelihood ratio tests on the
#   GARCH residuals of every basket ; ADF test on the Fisher transform of the rolling 3-month correlation, every pair
# - asymmetry and tails, every pair : exceedance correlations (Longin-Solnik 2001), empirical tail dependence and a
#   static Student-t copula on the ranks of the GARCH residuals, each against the Gaussian dependence
# - size of the Monte Carlo tests of constant_correlation.py and rolling_correlation.py : artificial histories of every
#   basket simulated under H0 (true correlation = rolling 1 year) put through the whole procedure
# Pairs are the distinct pairs of the 20 baskets (a pair belonging to two baskets is tested once).
import numpy as np
import pandas as pd
from scipy import optimize, stats

import constant_correlation as cc
import correlation_models as cm
import correlation_tests as ct
import dcc_correlation as dc
import rolling_correlation as rc

BASKETS = cc.BASKETS
SIZE_TESTS = {"RMSE in-sample": "rmse_is p MC", "RMSE expanding": "rmse_oos p MC", "RMSE rolling 1y": "rmse_roll1y p MC",
              "RMSE rolling 5y": "rmse_roll5y p MC", "Fisher Q": "Q p MC"}


def stocks(baskets=BASKETS):
    return list(dict.fromkeys(s for b in baskets.values() for s in b))


def pairs(baskets=BASKETS):
    """ Distinct pairs (a, b) of the baskets, in order of first appearance, with the baskets they belong to. """
    out = {}
    for name, b in baskets.items():
        for i, j in zip(*np.triu_indices(len(b), 1)):
            out.setdefault((b[i], b[j]), []).append(name)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Marginals
# ----------------------------------------------------------------------------------------------------------------------

def marginal_table(px, names=None):
    """ One row per stock : moments, Jarque-Bera, Ljung-Box (returns and squared returns), ARCH-LM, GARCH(1,1)-t. """
    rows = []
    for c in names or stocks():
        r = np.log(px[[c]].dropna()).diff().dropna()
        row = ct.marginal_tests(r).iloc[0]
        g = cc.fit_garch(r)[0].iloc[0]
        rows.append(row.rename(c).to_dict() | {"alpha+beta": g["alpha"] + g["beta"], "nu": g["nu"], "stock": c})
    return pd.DataFrame(rows).set_index("stock")


# ----------------------------------------------------------------------------------------------------------------------
# Pair tests
# ----------------------------------------------------------------------------------------------------------------------

def _yearly(x):
    table, res = ct.subperiod_equality_test(x)
    return res | {"min": table.rho.min(), "max": table.rho.max(), "year min": table.rho.idxmin().year,
                  "year max": table.rho.idxmax().year}


def static_t_copula(eps):
    """ Student-t copula on the ranks of the residuals, correlation from Kendall's tau, nu by profile likelihood ;
    likelihood ratio against the Gaussian copula with the same correlation and the t tail dependence. """
    U = eps.rank().values / (len(eps) + 1)
    rho = np.sin(np.pi / 2 * stats.kendalltau(eps.iloc[:, 0], eps.iloc[:, 1])[0])
    R = np.array([[1, rho], [rho, 1]])
    res = optimize.minimize_scalar(lambda nu: -cm.t_copula_loglik(U, R, nu), bounds=(2.1, 100), method="bounded")
    lr = 2 * (-res.fun - cm.gaussian_copula_loglik(U, R))
    return {"rho (tau)": rho, "nu": res.x, "LR t vs Gaussian": lr, "tail dependence": cm.t_tail_dependence(rho, res.x)}


def pair_tests(px, a, b, horizons=(1, 2, 5, 10, 20, 60), n_sim=500_000):
    """ All the pair-level tests of one pair ; returns a flat dict. """
    r = cc.basket_returns(px, [a, b])
    prices = np.exp(pd.concat([pd.DataFrame(0.0, index=[px[[a, b]].dropna().index[0]], columns=r.columns),
                               r]).cumsum())
    out = {"pair": f"{a}/{b}", "n": len(r)}
    hc = ct.horizon_correlation(prices, horizons)
    rho1 = hc.loc[1, "rho"]
    for h in horizons:
        out[f"rho {h}d"] = hc.loc[h, "rho"]
        out[f"daily in CI {h}d"] = hc.loc[h, "95% low"] <= rho1 <= hc.loc[h, "95% high"]
    eps = ct.garch_standardise(r)[0]
    for label, x in [("raw", r), ("resid", eps)]:
        out |= {f"Fisher {label} {k}": v for k, v in _yearly(x).items()}
    es = cc.engle_sheppard_test(eps.values)
    out |= {f"ES p {s}": es.loc[s, "p-value"] for s in es.index}
    _, lr, _, params = ct.compare_conditional_models(eps)
    out |= {f"LR {h0} vs {h1}": v for h0, h1, v in zip(["CCC", "EWMA", "CCC"], ["DCC", "DCC", "EWMA"], lr.LR)}
    out |= {f"LR p {h0} vs {h1}": v for h0, h1, v in zip(["CCC", "EWMA", "CCC"], ["DCC", "DCC", "EWMA"], lr["p-value"])}
    out |= {"DCC a+b": params["DCC"]["a+b"], "DCC half-life": params["DCC"]["half-life (days)"]}
    out["ADF p (63d)"] = ct.mean_reversion_table(r, windows=(63,)).loc[63, "ADF p"]
    ex = ct.exceedance_correlation(r, thresholds=(0.5, 1.0), n_sim=n_sim)
    for q in (0.5, 1.0):
        for side in ("down", "up"):
            out[f"exceedance {side} {q}"] = ex.loc[(q, side), "rho data"]
            out[f"exceedance {side} {q} gaussian"] = ex.loc[(q, side), "rho gaussian"]
    td = ct.tail_dependence(eps, quantiles=(0.10, 0.05))
    for q in (0.10, 0.05):
        out |= {f"tail lower {q:.0%}": td.loc[q, "lower data"], f"tail upper {q:.0%}": td.loc[q, "upper data"],
                f"tail gaussian {q:.0%}": td.loc[q, "gaussian"]}
    out |= {f"t copula {k}": v for k, v in static_t_copula(eps).items()}
    return out


def all_pair_tests(px, baskets=BASKETS, verbose=True, **kw):
    rows = []
    for k, ((a, b), names) in enumerate(pairs(baskets).items()):
        rows.append(pair_tests(px, a, b, **kw) | {"baskets": "; ".join(names)})
        if verbose:
            print(f"{k + 1:2d} {a}/{b}")
    return pd.DataFrame(rows).set_index("pair")


# ----------------------------------------------------------------------------------------------------------------------
# Basket tests
# ----------------------------------------------------------------------------------------------------------------------

def conditional_models(E):
    """ CCC, EWMA (integrated, a + b = 1) and DCC on the GARCH residuals E (T, N) of a basket, same initialisation
    Q_0 = Qbar : log-likelihoods (correlation part) and likelihood ratio tests. CCC is nested in DCC with b
    unidentified (chi2(2) conservative) ; EWMA is DCC on the boundary a + b = 1 (chi2(1) approximate). """
    N = E.shape[1]
    Qbar, Nbar = dc.targets(E)
    _, _, i, j = dc.ew._entries(N)
    rbar = Qbar[N:] / np.sqrt(Qbar[i] * Qbar[j])
    ll_ccc = float(np.sum(dc.gaussian_logdensity(E, np.broadcast_to(rbar, (len(E), len(rbar))))))

    def nll_ewma(lam):
        return -float(np.sum(dc.gaussian_logdensity(E, dc.adcc_path(E, 1 - lam, 0.0, lam, Qbar, Nbar)[:-1])))

    ew_fit = optimize.minimize_scalar(nll_ewma, bounds=(0.80, 0.9999), method="bounded")
    dcc = dc.fit_adcc(E)
    ll = {"CCC": ll_ccc, "EWMA": -ew_fit.fun, "DCC": dcc["loglik"]}
    out = {"lambda EWMA": ew_fit.x, "DCC a": dcc["a"], "DCC b": dcc["b"], "DCC phi": dcc["phi"],
           "DCC half-life": np.log(0.5) / np.log(dcc["phi"])}
    for h0, h1, df in [("CCC", "DCC", 2), ("EWMA", "DCC", 1), ("CCC", "EWMA", 1)]:
        lr = 2 * (ll[h1] - ll[h0])
        out[f"LR {h0} vs {h1}"], out[f"LR p {h0} vs {h1}"] = lr, stats.chi2.sf(lr, df)
    return out


def basket_tests(px, baskets=BASKETS, verbose=True):
    """ Multivariate Engle-Sheppard test and CCC / EWMA / DCC likelihood ratio tests, one row per basket. """
    rows = []
    for k, (name, b) in enumerate(baskets.items()):
        E = cc.fit_garch(cc.basket_returns(px, b))[1]
        es = cc.engle_sheppard_test(E.values)
        rows.append({"basket": name, "N": len(b)} | {f"ES stat {s}": es.loc[s, "statistic"] for s in es.index}
                    | {f"ES p {s}": es.loc[s, "p-value"] for s in es.index} | conditional_models(E.values))
        if verbose:
            print(f"{k + 1:2d}/{len(baskets)} {name}")
    return pd.DataFrame(rows).set_index("basket")


# ----------------------------------------------------------------------------------------------------------------------
# Size of the Monte Carlo tests
# ----------------------------------------------------------------------------------------------------------------------

def size_check(px, baskets=BASKETS, n_hist=5, n_sims=200, seed=1, verbose=True):
    """ n_hist artificial histories of every basket simulated under H0 (filtered bootstrap of constant_correlation.py),
    each put through the whole procedure (GARCH fit, n_sims simulations, tests) of constant_correlation.py and
    rolling_correlation.py. Returns the 5 % rejection rates of both studies (rows = tests, columns = horizons) and the
    rates basket by basket. """
    rng, const, roll = np.random.default_rng(seed), [], []
    for k, (name, b) in enumerate(baskets.items()):
        r = cc.basket_returns(px, b)
        params, resid, vol = cc.fit_garch(r)
        for h in range(n_hist):
            fake = pd.DataFrame(cc.simulate_h0(params, resid, vol, 1, rng)[0] / 100, index=r.index, columns=r.columns)
            s = 1000 * k + h
            p = cc.analyse_basket(fake, n_sims=n_sims, seed=s)["basket"].set_index("horizon")[list(SIZE_TESTS.values())]
            const.append(p.set_axis(list(SIZE_TESTS), axis=1).assign(basket=name))
            d = rc.analyse_basket(fake, n_sims=n_sims, seed=s)["basket"]
            d = d[d.forecast != "expanding"]
            roll.append(pd.DataFrame({
                "horizon": d.horizon, "forecast": d.forecast, "basket": name,
                "RMSE (MC)": d["rmse p MC"] < 0.05, "gain (MC)": d["gain p MC"] < 0.05,
                "DM, rolling better": (d["DM p-value"] < 0.05) & (d["DM stat"] < 0),
                "DM, rolling worse": (d["DM p-value"] < 0.05) & (d["DM stat"] > 0)}))
        if verbose:
            print(f"{k + 1:2d}/{len(baskets)} {name}")
    C, Rl = pd.concat(const), pd.concat(roll)
    hz = list(cc.HORIZONS)
    size_const = (C[list(SIZE_TESTS)] < 0.05).groupby(level=0).mean().reindex(hz).T
    size_roll = {t: Rl.pivot_table(index="forecast", columns="horizon", values=t, aggfunc="mean")[hz]
                 for t in ["RMSE (MC)", "gain (MC)", "DM, rolling better", "DM, rolling worse"]}
    by_basket = (C[list(SIZE_TESTS)] < 0.05).groupby(C.basket).mean().mean(axis=1)
    return {"constant": size_const, "rolling": pd.concat(size_roll), "constant by basket": by_basket,
            "raw constant": C, "raw rolling": Rl}
