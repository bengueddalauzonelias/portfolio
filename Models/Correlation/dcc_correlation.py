# Is the realised correlation of a basket of two or three stocks well approximated by a DCC-type model ?
# (Models/Correlation/dcc_correlation.ipynb ; same baskets, horizons and windows as constant_correlation.py and
# ewma_correlation.py)
# Models, two-step (marginals, then dependence) :
# - DCC-GARCH                 : GARCH(1,1)-t marginals, DCC(1,1) (Engle 2002) on the standardised residuals
# - DCC-GJR                   : GJR-GARCH(1,1,1)-t marginals (leverage effect), DCC(1,1)
# - ADCC-GJR                  : GJR marginals, asymmetric DCC (Cappiello, Engle and Sheppard 2006) : the correlation
#                               also reacts to joint negative shocks
# - ADCC-GJR, Gaussian copula : GJR marginals, empirical distribution of the residuals (probability integral transform),
#                               ADCC on the normal scores, Gaussian copula likelihood
# - ADCC-GJR, t copula        : same with a Student-t copula (nu estimated jointly with the ADCC parameters)
# Scalar (A)DCC : Q_t = (1 - a - b) Qbar - g Nbar + a z_{t-1} z_{t-1}' + g n_{t-1} n_{t-1}' + b Q_{t-1}, R_t = corr(Q_t),
# with n = min(z, 0), Qbar = E[z z'], Nbar = E[n n'] (correlation targeting) ; DCC is g = 0.
# Targets : qbar_window=None -> Qbar, Nbar are the means over the estimation sample (the whole history in-sample) ;
# qbar_window=L -> rolling targets Qbar_t, Nbar_t = means of z z', n n' over the previous L days [t - L, t) (no look-ahead ;
# expanding while fewer than L days are available, the first BURN_IN days use the mean over [0, BURN_IN)) ;
# qbar_window=("ewma", h) -> exponentially weighted means of z z', n n' over all the past days u < t, weights
# lambda^(t - 1 - u) normalised to 1, lambda = 2^(-1/h) (half-life h days ; the first BURN_IN days as above) ;
# qbar_window=("ewma", hQ, hN) -> the same with a half-life hQ for Qbar_t and hN for Nbar_t ;
# qbar_window="calibrated" -> half-lives (hQ, hN) calibrated per basket and per model (calibrate_half_lives) :
# (a, g, b) estimated with a common half-life of 1 year, then the pair (hQ, hN) of a grid minimising the RMSE of the
# forecasts against the realised correlation over the estimation sample (pooled over the horizons), then (a, g, b)
# re-estimated by maximum likelihood with these half-lives. In-sample on the whole history ; out-of-sample the
# calibration is redone at every re-estimation on the past only (backtest).
# Forecast of the correlation over [t, t + H) (Engle-Sheppard 2001) :
#     E_t[R_{t+h}] = Rbar + phi^(h-1) (R_t - Rbar),  phi = a + b + g / 2,  Rbar = corr(Qbar) (corr(Qbar_t) if rolling),
# averaged over h = 1..H : Rbar + w(H) (R_t - Rbar), w(H) = (1 - phi^H) / (H (1 - phi)).
# In-sample : every parameter estimated on the whole history. Out-of-sample : marginals, empirical distributions and
# (A)DCC re-estimated every year on the past only, the filter running on until the next re-estimation.
# Evaluation, as for the EWMA (ewma_correlation.py) : RMSE against the realised correlation, noise floor, excess RMSE,
# Diebold-Mariano and Mincer-Zarnowitz tests ; plus likelihood ratio tests between nested models, and, since the
# (A)DCC is stationary, the Monte Carlo test of the constant study : statistics compared with their distribution when
# the fitted model is the data-generating process.
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import optimize, stats
from scipy.signal import lfilter
from scipy.special import gammaln

import constant_correlation as cc
import ewma_correlation as ew

HORIZONS, BASKETS = cc.HORIZONS, cc.BASKETS
MODELS = {
    "DCC-GARCH": {"vol": "garch", "asym": False, "copula": None},
    "DCC-GJR": {"vol": "gjr", "asym": False, "copula": None},
    "ADCC-GJR": {"vol": "gjr", "asym": True, "copula": None},
    "ADCC-GJR, Gaussian copula": {"vol": "gjr", "asym": True, "copula": "gaussian"},
    "ADCC-GJR, t copula": {"vol": "gjr", "asym": True, "copula": "t"},
}
REFIT = 252                                                                # out-of-sample re-estimation, in days
BURN_IN = ew.BURN_IN                                                       # first days of the rolling targets


# ----------------------------------------------------------------------------------------------------------------------
# Marginals
# ----------------------------------------------------------------------------------------------------------------------

def fit_marginals(r, vol="garch", last_obs=None):
    """ GARCH(1,1)-t (vol="garch") or GJR-GARCH(1,1,1)-t (vol="gjr") per stock on returns in %, estimated on the first
    `last_obs` days (all if None) and filtered over the whole sample with these parameters. Returns the parameters,
    the standardised residuals (T, N), the conditional volatilities (T, N) and the log-likelihood per stock. """
    params, resid, sigma, ll = {}, {}, {}, {}
    for c in r:
        am = arch_model(100 * r[c], mean="Constant", vol="GARCH", p=1, o=int(vol == "gjr"), q=1, dist="t")
        res = am.fit(disp="off", last_obs=last_obs)
        fx = am.fix(res.params)
        params[c], ll[c] = res.params, res.loglikelihood
        sigma[c] = fx.conditional_volatility
        resid[c] = fx.resid / fx.conditional_volatility
    return pd.DataFrame(params).T, pd.DataFrame(resid).values, pd.DataFrame(sigma).values, pd.Series(ll)


def pit(E, n_ref):
    """ Probability integral transform with the empirical distribution of the first n_ref residuals of each stock,
    in (0, 1) (Genest-Ghoudi-Rivest scaling n / (n + 1)). """
    U = np.empty_like(E)
    for k in range(E.shape[1]):
        ref = np.sort(E[:n_ref, k])
        U[:, k] = np.searchsorted(ref, E[:, k], side="right") / (n_ref + 1)
    return np.clip(U, 0.5 / (n_ref + 1), 1 - 0.5 / (n_ref + 1))


def copula_shocks(U, copula, nu=None):
    """ Shocks driving the (A)DCC : normal scores, or Student-t quantiles rescaled to unit variance. Also returns the
    unscaled t quantiles needed by the t copula density. """
    if copula == "gaussian":
        Z = stats.norm.ppf(U)
        return Z, Z
    X = stats.t.ppf(U, nu)
    return X * np.sqrt((nu - 2) / nu), X


# ----------------------------------------------------------------------------------------------------------------------
# (A)DCC filter and likelihoods
# ----------------------------------------------------------------------------------------------------------------------

def _det_quad(rho, X):
    """ det R_t and X_t' R_t^-1 X_t from the off-diagonal correlations rho (..., P), closed form for N = 2, 3. """
    N = X.shape[-1]
    if N == 2:
        a, x, y = rho[..., 0], X[..., 0], X[..., 1]
        det = 1 - a ** 2
        return det, (x * x + y * y - 2 * a * x * y) / det
    if N == 3:
        a, b, c = rho[..., 0], rho[..., 1], rho[..., 2]
        x, y, z = X[..., 0], X[..., 1], X[..., 2]
        det = 1 - a ** 2 - b ** 2 - c ** 2 + 2 * a * b * c
        q = ((1 - c ** 2) * x * x + (1 - b ** 2) * y * y + (1 - a ** 2) * z * z + 2 * (b * c - a) * x * y
             + 2 * (a * c - b) * x * z + 2 * (a * b - c) * y * z) / det
        return det, q
    R = ew.correlation_matrix(rho, N)
    return np.linalg.det(R), np.einsum("...i,...i->...", X, np.linalg.solve(R, X[..., None])[..., 0])


def targets(Z):
    """ Qbar = E[z z'] and Nbar = E[n n'] as vectors of the N variances then the P covariances. """
    a, b, _, _ = ew._entries(Z.shape[-1])
    Nn = np.minimum(Z, 0)
    return (Z[..., a] * Z[..., b]).mean(axis=-2), (Nn[..., a] * Nn[..., b]).mean(axis=-2)


CALIBRATED = "calibrated"                                                  # qbar_window : half-lives calibrated
HALF_LIVES = (21, 42, 63, 126, 189, 252, 378, 504, 756, 1008, 1512, 2520)  # grid of calibrate_half_lives (days)
H0_CALIBRATION = 252                                                       # common half-life of the first fit


def half_lives(window):
    """ (hQ, hN) of exponentially weighted targets ("ewma", h) or ("ewma", hQ, hN), None for a flat window. """
    if not isinstance(window, tuple):
        return None
    return (window[1], window[1]) if len(window) == 2 else (window[1], window[2])


def ewma_lambdas(window):
    """ Decays (lambda_Q, lambda_N) of exponentially weighted targets, None for a flat window. """
    h = half_lives(window)
    return None if h is None else (0.5 ** (1 / h[0]), 0.5 ** (1 / h[1]))


def target_label(window):
    """ Short name of the targets : "fixed", "rolling <L>d", "EWMA hl <h>d", "EWMA hl Q <hQ>d N <hN>d" or
    "calibrated half-lives". """
    if window is None:
        return "fixed"
    if window == CALIBRATED:
        return "calibrated half-lives"
    h = half_lives(window)
    if h is None:
        return f"rolling {window}d"
    return f"EWMA hl {h[0]}d" if h[0] == h[1] else f"EWMA hl Q {h[0]}d N {h[1]}d"


def target_path(Z, window, burn_in=BURN_IN):
    """ Moving targets Qbar_t, Nbar_t (..., T + 1, K), the targets used by Q_t (built on z up to t - 1) :
    window = L : means of z z' and n n' over [max(0, t - L), t) ;
    window = ("ewma", h) : means over [0, t) with weights lambda^(t - 1 - u) normalised to 1, lambda = 2^(-1/h) ;
    window = ("ewma", hQ, hN) : the same with half-life hQ for Qbar_t and hN for Nbar_t ;
    for t < burn_in the mean over [0, burn_in). """
    a, b, _, _ = ew._entries(Z.shape[-1])
    Nn = np.minimum(Z, 0)
    T = Z.shape[-2]
    t = np.arange(T + 1)
    lams = ewma_lambdas(window) or (None, None)
    early = t < burn_in
    out = []
    for prods, lam in zip((Z[..., a] * Z[..., b], Nn[..., a] * Nn[..., b]), lams):
        c = cc._cumsum0(prods)
        burn = c[..., burn_in, :] / burn_in
        if lam is None:
            lo = np.where(early, 0, np.maximum(t - window, 0))
            hi = np.where(early, burn_in, t)
            out.append((c[..., hi, :] - c[..., lo, :]) / (hi - lo)[:, None])
            continue
        S = np.zeros(prods.shape[:-2] + (T + 1, prods.shape[-1]))       # S_t = lam S_{t-1} + p_{t-1}
        S[..., 1:, :] = lfilter([1.0], [1.0, -lam], prods, axis=-2)
        W = (1 - lam ** t) / (1 - lam)
        W[0] = 1.0
        m = S / W[:, None]
        m[..., early, :] = burn[..., None, :]
        out.append(m)
    return out[0], out[1]


def fit_targets(Z, fit):
    """ Targets of a fitted model for the shocks Z : the constants of the fit, or the rolling targets. """
    if fit.get("window") is None:
        return fit["Qbar"], fit["Nbar"]
    return target_path(Z, fit["window"])


def adcc_path(Z, a, g, b, Qbar, Nbar):
    """ Off-diagonal correlations rho_t (..., T + 1, P) of the (A)DCC filter, Q_0 = Qbar_0 ; rho_t uses z up to t - 1
    (the last row is the forecast after the last day). Qbar, Nbar : vectors of entries (see targets), constant (K,) or
    rolling (..., T + 1, K) (see target_path). """
    N = Z.shape[-1]
    ia, ib, i, j = ew._entries(N)
    Nn = np.minimum(Z, 0)
    shape = Z.shape[:-2] + (Z.shape[-2] + 1, len(ia))
    Qbar = np.broadcast_to(Qbar, shape)
    Nbar = np.broadcast_to(Nbar, shape)
    u = np.empty(shape)
    u[..., 0, :] = Qbar[..., 0, :]
    u[..., 1:, :] = ((1 - a - b) * Qbar[..., 1:, :] - g * Nbar[..., 1:, :] + a * Z[..., ia] * Z[..., ib]
                     + g * Nn[..., ia] * Nn[..., ib])
    Q = lfilter([1.0], [1.0, -b], u, axis=-2)
    return Q[..., N:] / np.sqrt(Q[..., i] * Q[..., j])


def _stationary(a, g, b, Qbar, Nbar, N):
    """ a + b + delta g < 1, delta = largest eigenvalue of Qbar^-1/2 Nbar Qbar^-1/2 (Cappiello et al. 2006). """
    if g == 0:
        return a + b < 1
    Qm, Nm = _matrix(Qbar, N), _matrix(Nbar, N)
    w, v = np.linalg.eigh(Qm)
    S = (v / np.sqrt(w)) @ v.T
    return a + b + g * np.linalg.eigvalsh(S @ Nm @ S).max() < 1


def _stationary_path(a, g, b, Qp, Np, N, step=21):
    """ ADCC stationarity condition with rolling targets, checked every `step` days after the burn-in. """
    if g == 0:
        return a + b < 1
    Qm = np.stack([_matrix(q, N) for q in Qp[BURN_IN::step]])
    Nm = np.stack([_matrix(n, N) for n in Np[BURN_IN::step]])
    w, v = np.linalg.eigh(Qm)
    S = (v / np.sqrt(w)[:, None, :]) @ np.swapaxes(v, -1, -2)
    return a + b + g * np.linalg.eigvalsh(S @ Nm @ S)[:, -1].max() < 1


def _pd_floor(M, eps=1e-6):
    """ Symmetric matrices (..., N, N) with their eigenvalues floored at eps * mean eigenvalue. """
    w, v = np.linalg.eigh(M)
    w = np.maximum(w, eps * w.mean(axis=-1, keepdims=True))
    return (v * w[..., None, :]) @ np.swapaxes(v, -1, -2)


def _matrix(entries, N):
    """ Vector of the N variances then the P covariances -> symmetric N x N matrix. """
    ia, ib, _, _ = ew._entries(N)
    M = np.zeros((N, N))
    M[ia, ib] = entries
    M[ib, ia] = entries
    return M


def t_copula_logdensity(X, rho, nu):
    """ Log-density of the N-dimensional t copula with correlations rho_t at the t quantiles X (unscaled). """
    N = X.shape[-1]
    det, q = _det_quad(rho, X)
    return (gammaln((nu + N) / 2) + (N - 1) * gammaln(nu / 2) - N * gammaln((nu + 1) / 2) - 0.5 * np.log(det)
            - (nu + N) / 2 * np.log1p(q / nu) + (nu + 1) / 2 * np.log1p(X ** 2 / nu).sum(axis=-1))


def gaussian_logdensity(Z, rho):
    """ Correlation part of the Gaussian log-likelihood (= Gaussian copula density at the normal scores). """
    det, q = _det_quad(rho, Z)
    return -0.5 * (np.log(det) + q - (Z ** 2).sum(axis=-1))


def fit_adcc(E, asym=False, copula=None, n_obs=None, x0=None, window=None):
    """ (A)DCC on the residuals E[:n_obs] : Gaussian (quasi-)likelihood on the residuals (copula=None) or copula
    likelihood on the empirical PIT (copula="gaussian" or "t", nu estimated jointly). Targets : sample means
    (window=None) or moving means, flat over `window` days or exponentially weighted (see target_path) ; the ADCC stationarity condition is checked
    with the sample means and, for rolling targets, along the rolling path. Returns a dict of parameters (a, g, b, nu, phi, Qbar, Nbar = sample means, window), the
    log-likelihood and the number of observations. """
    n_obs = len(E) if n_obs is None else n_obs
    N = E.shape[1]
    U = pit(E, n_obs) if copula else None

    def shocks(nu):
        if copula is None:
            return E[:n_obs], None
        Z, X = copula_shocks(U[:n_obs], copula, nu)
        return Z, X

    def nll(p):
        a, g, b = p[0], (p[1] if asym else 0.0), p[-1 if copula != "t" else -2]
        nu = p[-1] if copula == "t" else None
        if min(a, g, b) < 0 or a + b >= 1 or (nu is not None and not 2.1 < nu < 200):
            return 1e10
        Z, X = shocks(nu)
        Qbar, Nbar = targets(Z)
        if asym and not _stationary(a, g, b, Qbar, Nbar, N):
            return 1e10
        targets_t = (Qbar, Nbar) if window is None else target_path(Z, window)
        if asym and window is not None and not _stationary_path(a, g, b, *targets_t, N):
            return 1e10
        rho = adcc_path(Z, a, g, b, *targets_t)[:-1]
        ll = t_copula_logdensity(X, rho, nu) if copula == "t" else gaussian_logdensity(Z, rho)
        return -float(np.sum(ll)) if np.all(np.isfinite(ll)) else 1e10

    if x0 is None:
        x0 = [0.02] + ([0.01] if asym else []) + [0.95] + ([8.0] if copula == "t" else [])
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 3000})
    p = res.x
    a, g, b = p[0], (p[1] if asym else 0.0), p[-1 if copula != "t" else -2]
    nu = float(p[-1]) if copula == "t" else None
    Z, _ = shocks(nu)
    Qbar, Nbar = targets(Z)
    return {"a": a, "g": g, "b": b, "nu": nu, "phi": a + b + g / 2, "Qbar": Qbar, "Nbar": Nbar, "window": window,
            "x": p, "loglik": -res.fun, "n_obs": n_obs}


def model_shocks(E, fit, copula, n_ref):
    """ Shocks of the whole sample with the PIT of the estimation sample (copula models) or the residuals. """
    if copula is None:
        return E
    return copula_shocks(pit(E, n_ref), copula, fit["nu"])[0]


def forecast_correlation(rho_s, fit, H, Qbar=None):
    """ Average forecast correlation over [s, s + H) given R_s (rows of rho_s) : Rbar + w(H) (R_s - Rbar), with
    Rbar = corr(Qbar) ; Qbar : the constant target of the fit (default) or the rolling targets at s (rows). """
    N = int(round((1 + np.sqrt(1 + 8 * rho_s.shape[-1])) / 2))
    _, _, i, j = ew._entries(N)
    Qbar = fit["Qbar"] if Qbar is None else Qbar
    rbar = Qbar[..., N:] / np.sqrt(Qbar[..., i] * Qbar[..., j])
    phi = min(fit["phi"], 0.999999)
    w = (1 - phi ** H) / (H * (1 - phi))
    return rbar + w * (rho_s - rbar)


# ----------------------------------------------------------------------------------------------------------------------
# Separate half-lives of Qbar_t and Nbar_t : calibration
# ----------------------------------------------------------------------------------------------------------------------

def calibrate_half_lives(Z, fit, sums, horizons, n_obs=None, grid=HALF_LIVES, step=21, start=252, min_windows=3):
    """ Half-lives (hQ, hN) of the exponentially weighted targets minimising the RMSE of the forecasts against the
    realised correlation over the first n_obs days, (a, g, b) of `fit` held fixed. Windows [s, s + H) with
    s = start, start + step, ... and s + H <= n_obs (no look-ahead beyond n_obs) ; horizons with fewer than
    min_windows windows are dropped ; loss = mean over the horizons of the mean squared error over the windows and
    the pairs. hN is only calibrated when g > 0 (otherwise hN = hQ). Pairs violating the ADCC stationarity
    condition along the target path are excluded. Returns ((hQ, hN), loss grid as a DataFrame hQ x hN). """
    n_obs = len(Z) if n_obs is None else n_obs
    Zc = Z[:n_obs]
    a, g, b = fit["a"], fit["g"], fit["b"]
    N = Z.shape[-1]
    win = {}
    for H in horizons:
        st = np.arange(start, n_obs - H + 1, step)
        if len(st) >= min_windows:
            win[H] = (st, sums.corr(st, st + H))
    if not win:
        raise ValueError("no calibration window : n_obs too small")
    asym = g > 1e-8
    Qp = {h: target_path(Zc, ("ewma", h))[0] for h in grid}
    Np = {h: target_path(Zc, ("ewma", h))[1] for h in grid} if asym else None
    loss = pd.DataFrame(np.nan, index=pd.Index(grid, name="hQ"), columns=pd.Index(grid if asym else ["= hQ"],
                                                                                   name="hN"))
    for hq in grid:
        for hn in (grid if asym else [hq]):
            Nb = Np[hn] if asym else Qp[hq]
            if asym and not _stationary_path(a, g, b, Qp[hq], Nb, N):
                continue
            rho = adcc_path(Zc, a, g, b, Qp[hq], Nb)
            mse = [np.mean((forecast_correlation(rho[st], fit, H, Qp[hq][st]) - real) ** 2)
                   for H, (st, real) in win.items()]
            loss.loc[hq, hn if asym else "= hQ"] = np.mean(mse)
    if loss.isna().all().all():
        return (H0_CALIBRATION, H0_CALIBRATION), loss
    hq, hn = loss.stack().idxmin()
    return (int(hq), int(hn) if asym else int(hq)), loss


def fit_dependence(E, spec, sums, horizons, n_obs=None, x0=None, window=None):
    """ (A)DCC fit of a model (fit_adcc) ; with window = CALIBRATED : first fit with a common half-life
    H0_CALIBRATION, calibration of (hQ, hN) on the first n_obs days (calibrate_half_lives), then maximum likelihood
    of (a, g, b[, nu]) with these half-lives ; the loss grid is kept in fit["calibration"]. """
    asym, copula = spec["asym"], spec["copula"]
    if window != CALIBRATED:
        return fit_adcc(E, asym, copula, n_obs, x0, window)
    n_ref = len(E) if n_obs is None else n_obs
    f0 = fit_adcc(E, asym, copula, n_obs, x0, ("ewma", H0_CALIBRATION))
    (hq, hn), loss = calibrate_half_lives(model_shocks(E, f0, copula, n_ref), f0, sums, horizons, n_ref)
    f = fit_adcc(E, asym, copula, n_obs, f0["x"], ("ewma", hq, hn))
    f["calibration"] = loss
    return f


# ----------------------------------------------------------------------------------------------------------------------
# Forecasts of one model on one basket
# ----------------------------------------------------------------------------------------------------------------------

def model_forecasts(r, spec, horizons, step=21, min_history=504, refit=REFIT, qbar_window=None):
    """ In- and out-of-sample forecasts of one model at the window starts s = min_history, + step, ... (targets :
    see fit_adcc ; qbar_window = CALIBRATED : half-lives calibrated in-sample on the whole history and, out-of-sample,
    at every re-estimation on the past only, see fit_dependence) :
    {"is": {H: (K, P)}, "oos": {H: (K, P)}, "fit": in-sample fit, "marginals": in-sample marginal parameters and
    log-likelihoods, "oos_params": parameters at each re-estimation date}. """
    T = len(r)
    starts = np.arange(min_history, T, step)
    copula = spec["copula"]
    sums = cc._Sums(100 * r.values)                                        # realised correlations (calibration)
    # in-sample
    mp, E, _, mll = fit_marginals(r, spec["vol"])
    fit = fit_dependence(E, spec, sums, horizons, window=qbar_window)
    Z = model_shocks(E, fit, copula, T)
    Qp, Np = fit_targets(Z, fit)
    rho = adcc_path(Z, fit["a"], fit["g"], fit["b"], Qp, Np)
    out = {"is": {}, "oos": {}, "fit": fit, "marginals": mp, "marginal_loglik": mll, "residuals": E}
    for H in horizons:
        s = starts[starts + H <= T]
        out["is"][H] = forecast_correlation(rho[s], fit, H, None if qbar_window is None else Qp[s])
    # out-of-sample : re-estimation every `refit` days, forecasts at the starts until the next one
    rho_oos, fits, x0 = {}, [], None
    for tau in range(min_history, T, refit):
        _, E_t, _, _ = fit_marginals(r, spec["vol"], last_obs=tau)
        f = fit_dependence(E_t, spec, sums, horizons, n_obs=tau, x0=x0, window=qbar_window)
        x0 = f["x"]
        Z_t = model_shocks(E_t, f, copula, tau)
        Qp_t, Np_t = fit_targets(Z_t, f)
        rho_t = adcc_path(Z_t, f["a"], f["g"], f["b"], Qp_t, Np_t)
        block = starts[(starts >= tau) & (starts < tau + refit)]
        for s in block:
            rho_oos[s] = (rho_t[s], f, None if qbar_window is None else Qp_t[s])
        hl = half_lives(f["window"]) or (None, None)
        fits.append({"date": r.index[tau], "a": f["a"], "g": f["g"], "b": f["b"], "nu": f["nu"], "phi": f["phi"],
                     "hQ": hl[0], "hN": hl[1]})
    for H in horizons:
        s = starts[starts + H <= T]
        out["oos"][H] = np.array([forecast_correlation(rho_oos[k][0], rho_oos[k][1], H, rho_oos[k][2]) for k in s])
    out["oos_params"] = pd.DataFrame(fits).set_index("date")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Monte Carlo test : the fitted model as data-generating process
# ----------------------------------------------------------------------------------------------------------------------

def simulate_model(fit, spec, E, sigma, mu, n_sims, rng):
    """ n_sims return paths (in %) generated by the fitted model : shocks z_t = L_t w_t with L_t the Cholesky factor of
    R_t from the (A)DCC recursion of the simulated shocks ; w_t = whitened observed innovations resampled i.i.d.
    (copula=None), N(0, I) (Gaussian copula) or multivariate t (t copula), the copula shocks being mapped to the
    empirical distribution of the residuals. Returns are mu + sigma_t e_t with the observed conditional volatilities.
    With moving targets (fit["window"]) Qbar_t, Nbar_t are the flat or exponentially weighted means of the previous
    simulated shocks
    (the first BURN_IN days use the targets of the observed shocks). Returns (returns, rho, Qbar) with rho
    (n_sims, T, P) the true conditional correlations and Qbar (n_sims, T, K) the targets (None if constant). """
    T, N = E.shape
    ia, ib, i, j = ew._entries(N)
    copula, a, g, b = spec["copula"], fit["a"], fit["g"], fit["b"]
    Qbar, Nbar = fit["Qbar"], fit["Nbar"]
    window = fit.get("window")
    lams = ewma_lambdas(window)
    Z_obs = model_shocks(E, fit, copula, T)
    Qp_obs, Np_obs = fit_targets(Z_obs, fit)
    if copula is None:                                                     # whitened innovations
        rho_obs = adcc_path(E, a, g, b, Qp_obs, Np_obs)[:-1]
        L = np.linalg.cholesky(ew.correlation_matrix(rho_obs, N))
        u = np.linalg.solve(L, E[:, :, None])[..., 0]
        u = u @ np.linalg.inv(np.linalg.cholesky(np.cov(u.T, bias=True))).T
        W = u[rng.integers(0, T, (n_sims, T))]
    else:
        W = rng.standard_normal((n_sims, T, N))
        if copula == "t":
            W = W / np.sqrt(rng.chisquare(fit["nu"], (n_sims, T, 1)) / fit["nu"])
    Qm, Nm = _matrix(Qbar, N), _matrix(Nbar, N)
    if window is not None:                                                 # targets of the first BURN_IN days
        Qm, Nm = _matrix(Qp_obs[0], N), _matrix(Np_obs[0], N)
        Zs, Qp_sim = np.empty((n_sims, T, N)), np.empty((n_sims, T, len(ia)))
        Sq, Sn = np.zeros((n_sims, N, N)), np.zeros((n_sims, N, N))   # (weighted) rolling sums of z z', n n'
        Wq = Wn = 0.0                                                      # sums of the weights (EWMA)
    const = (1 - a - b) * Qm - g * Nm
    Q = np.broadcast_to(Qm, (n_sims, N, N)).copy()
    X, rho = np.empty((n_sims, T, N)), np.empty((n_sims, T, len(i)))
    for t in range(T):
        d = np.sqrt(np.einsum("bii->bi", Q))
        R = Q / d[:, :, None] / d[:, None, :]
        rho[:, t] = R[:, i, j]
        x = np.einsum("bij,bj->bi", np.linalg.cholesky(R), W[:, t])
        X[:, t] = x
        z = x * np.sqrt((fit["nu"] - 2) / fit["nu"]) if copula == "t" else x
        n = np.minimum(z, 0)
        if window is not None:
            Qp_sim[:, t] = Qm[..., ia, ib]                                 # target used by Q_t
            if lams is not None:                                           # EWMA : decay, then add day t
                Sq *= lams[0]
                Sn *= lams[1]
                Wq, Wn = lams[0] * Wq + 1.0, lams[1] * Wn + 1.0
            Zs[:, t] = z
            Sq += z[:, :, None] * z[:, None, :]
            Sn += n[:, :, None] * n[:, None, :]
            if lams is None and t >= window:
                zo = Zs[:, t - window]
                no = np.minimum(zo, 0)
                Sq -= zo[:, :, None] * zo[:, None, :]
                Sn -= no[:, :, None] * no[:, None, :]
            if t + 1 >= BURN_IN:                                           # target of Q_{t+1}, days up to t
                mq, mn = (Wq, Wn) if lams is not None else (min(t + 1, window),) * 2
                Qm, Nm = Sq / mq, Sn / mn
            const = (1 - a - b) * Qm - g * Nm
            if g > 0:                                                      # keep the intercept positive definite
                const = _pd_floor(const)
        Q = const + a * z[:, :, None] * z[:, None, :] + g * n[:, :, None] * n[:, None, :] + b * Q
    if copula is None:
        e = X
    else:
        U = stats.norm.cdf(X) if copula == "gaussian" else stats.t.cdf(X, fit["nu"])
        e = np.stack([np.quantile(E[:, k], U[..., k]) for k in range(N)], axis=-1)
    return mu + sigma * e, rho, (Qp_sim if window is not None else None)


def mc_test(r, spec, fc, horizons, n_sims=200, step=21, min_history=504, seed=0):
    """ Two-sided Monte Carlo p-values of the in-sample RMSE (pooled over the pairs) and of the Fisher statistic
    sum_k (H - 3) (z_realised - z_forecast)^2 on non-overlapping windows, against simulations of the fitted model
    (forecasts from the true conditional correlations and the fitted parameters : estimation error is ignored, a
    slightly anti-conservative approximation). """
    T = len(r)
    fit = fc["fit"]
    mp, E, sigma, _ = fit_marginals(r, spec["vol"])
    X, rho, Qp_sim = simulate_model(fit, spec, E, sigma, mp["mu"].values, n_sims, np.random.default_rng(seed))
    sums_o, sums_s = cc._Sums(100 * r.values), cc._Sums(X)
    starts = np.arange(min_history, T, step)
    Z_obs = model_shocks(E, fit, spec["copula"], T)
    Qp_obs, Np_obs = fit_targets(Z_obs, fit)
    rho_obs = adcc_path(Z_obs, fit["a"], fit["g"], fit["b"], Qp_obs, Np_obs)
    rolling = fit.get("window") is not None
    rows = []
    for label, H in horizons.items():
        s = starts[starts + H <= T]
        a = T - H * np.arange((T - min_history) // H, 0, -1)
        stat = {}
        for name, sums, rh, qb in [("obs", sums_o, rho_obs, Qp_obs), ("sim", sums_s, rho, Qp_sim)]:
            fs = forecast_correlation(rh[..., s, :], fit, H, qb[..., s, :] if rolling else None)
            fa = forecast_correlation(rh[..., a, :], fit, H, qb[..., a, :] if rolling else None)
            rmse = np.sqrt(np.mean((sums.corr(s, s + H) - fs) ** 2, axis=(-2, -1)))
            zr = np.arctanh(np.clip(sums.corr(a, a + H), -0.999999, 0.999999))
            zf = np.arctanh(np.clip(fa, -0.999999, 0.999999))
            stat[name] = (rmse, (H - 3) * np.sum((zr - zf) ** 2, axis=(-2, -1)))
        rows.append({"horizon": label, "H": H,
                     "rmse": float(stat["obs"][0]), "rmse H0 median": float(np.median(stat["sim"][0])),
                     "rmse p MC": _p_two_sided(stat["sim"][0], stat["obs"][0]),
                     "Q": float(stat["obs"][1]), "Q H0 median": float(np.median(stat["sim"][1])),
                     "Q p MC": _p_two_sided(stat["sim"][1], stat["obs"][1])})
    return pd.DataFrame(rows)


def _p_two_sided(sim, obs):
    hi = (1 + np.sum(sim >= obs)) / (len(sim) + 1)
    lo = (1 + np.sum(sim <= obs)) / (len(sim) + 1)
    return float(min(1.0, 2 * min(hi, lo)))


# ----------------------------------------------------------------------------------------------------------------------
# One basket
# ----------------------------------------------------------------------------------------------------------------------

def analyse_basket(r, models=MODELS, horizons=HORIZONS, step=21, min_history=504, n_sims=200, n_floor=300, seed=0,
                   qbar_window=None):
    """ For one basket : forecasts of every model, of the EWMA and of the constants on the same windows ; RMSE, noise
    floor, excess RMSE, Diebold-Mariano (against the constant and against the previous model of the list),
    Mincer-Zarnowitz ; likelihood ratio tests between nested models ; Monte Carlo test of each fitted model.
    qbar_window : None (targets = means over the estimation sample), rolling window of the targets in days, or
    ("ewma", half-life in days) for exponentially weighted targets (see target_path).
    Also returns the out-of-sample forecasts and realised correlations per horizon ("forecasts", rows = window starts
    "starts"), to compare variants window by window. """
    Hs = list(horizons.values())
    X = 100 * r.values
    bench = ew.ewma_forecasts(X, cc.fit_garch(r)[1].values, Hs, step, min_history)
    floor = ew.noise_floor(r, Hs, n_floor, step, min_history, seed)
    fcs = {name: model_forecasts(r, spec, Hs, step, min_history, qbar_window=qbar_window) for name, spec in models.items()}
    names = list(models)

    rows, saved = [], {}
    for label, H in horizons.items():
        lags = int(np.ceil(H / step)) - 1
        real = bench[H]["realised"]
        fl2 = np.mean(floor[H] ** 2)
        forecasts = {"constant": bench[H]["const_oos"], "EWMA": bench[H]["ewma_oos"]}
        forecasts.update({n: fcs[n]["oos"][H] for n in names})
        saved[label] = {"realised": real, **forecasts}
        forecasts_is = {n: fcs[n]["is"][H] for n in names}
        for k, (name, f) in enumerate(forecasts.items()):
            err = f - real
            row = {"horizon": label, "H": H, "model": name, "rmse oos": np.sqrt(np.mean(err ** 2)),
                   "noise floor": np.sqrt(fl2)}
            row["excess oos"] = np.sqrt(max(row["rmse oos"] ** 2 - fl2, 0.0))
            if name in forecasts_is:
                row["rmse is"] = np.sqrt(np.mean((forecasts_is[name] - real) ** 2))
            if name != "constant":
                d = np.mean(err ** 2 - (forecasts["constant"] - real) ** 2, axis=1)
                row["DM vs constant"], row["DM vs constant p"] = ew.diebold_mariano(d, lags)
                prev = list(forecasts)[k - 1]
                if prev != "constant":
                    d = np.mean(err ** 2 - (forecasts[prev] - real) ** 2, axis=1)
                    row["DM vs previous"], row["DM vs previous p"] = ew.diebold_mariano(d, lags)
                    row["previous"] = prev
                mz = ew.mincer_zarnowitz(real, f, lags)
                row.update({f"MZ {k2}": v for k2, v in mz.items()})
            rows.append(row)

    # likelihood ratio tests (in-sample)
    lr = {}
    stat = 2 * (fcs["DCC-GJR"]["marginal_loglik"] - fcs["DCC-GARCH"]["marginal_loglik"])
    lr["GJR vs GARCH (marginals, sum)"] = (float(stat.sum()), len(stat), stats.chi2.sf(stat.sum(), len(stat)))
    stat = 2 * (fcs["ADCC-GJR"]["fit"]["loglik"] - fcs["DCC-GJR"]["fit"]["loglik"])
    lr["ADCC vs DCC (g = 0)"] = (stat, 1, 0.5 * stats.chi2.sf(max(stat, 0), 1))
    stat = 2 * (fcs["ADCC-GJR, t copula"]["fit"]["loglik"] - fcs["ADCC-GJR, Gaussian copula"]["fit"]["loglik"])
    lr["t vs Gaussian copula (1/nu = 0)"] = (stat, 1, 0.5 * stats.chi2.sf(max(stat, 0), 1))
    lr = pd.DataFrame(lr, index=["LR", "df", "p-value"]).T

    params = pd.DataFrame({n: {k: fcs[n]["fit"][k] for k in ("a", "g", "b", "nu", "phi", "loglik")} for n in names}).T
    hl = {n: half_lives(fcs[n]["fit"]["window"]) or (np.nan, np.nan) for n in names}
    params["hQ"], params["hN"] = [hl[n][0] for n in names], [hl[n][1] for n in names]
    params["half-life (days)"] = np.log(0.5) / np.log(params["phi"].astype(float))
    gjr = fcs["DCC-GJR"]["marginals"]
    mc = pd.concat({n: mc_test(r, models[n], fcs[n], horizons, n_sims, step, min_history, seed) for n in names},
                   names=["model"]).reset_index(level=0)
    return {"table": pd.DataFrame(rows), "lr": lr, "params": params, "gjr": gjr, "mc": mc,
            "oos_params": {n: fcs[n]["oos_params"] for n in names},
            "calibration": {n: fcs[n]["fit"].get("calibration") for n in names},
            "forecasts": saved, "starts": r.index[np.arange(min_history, len(r), step)]}


def analyse_named(args):
    """ Wrapper for a process pool : (name, px, kwargs) -> (name, result). """
    name, px, kw = args
    return name, analyse_basket(cc.basket_returns(px, BASKETS[name]), seed=list(BASKETS).index(name), **kw)
