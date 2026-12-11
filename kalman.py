"""
Kalman filter and RTS smoother for the 36-region LDS.

    x_1 ~ N(0, Sigma0)
    x_{t+1} = A x_t + w_t,   w_t ~ N(0, Q)
    y_t     = C_t x_t + v_t, v_t ~ N(0, diag(r))

C_t just selects the regions visible at frame t, so a hidden region is a missing column of Y.
Y is (T, n), one segment; obs is an (n,) or (T, n) visibility mask (NaNs count as missing).

Once the prediction covariance stops changing, the steady-state option freezes the gain and the
covariances and only propagates the means (compiled with numba). Test U9 checks it against
the exact recursion.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve, solve_triangular

LOG2PI = np.log(2.0 * np.pi)


@njit(cache=True)
def _ss_filter_means(A, Kg, Yv, v, xf0, x_pred, x_filt, E, t0):
    xf = xf0.copy()
    for s in range(t0, x_pred.shape[0]):
        xp = A @ xf
        e = Yv[s] - xp[v]
        xf = xp + Kg @ e
        x_pred[s] = xp; x_filt[s] = xf; E[s - t0] = e


@njit(cache=True)
def _ss_smoother_means(J, x_filt, x_pred, xs, t_hi, t_lo):
    for t in range(t_hi, t_lo - 1, -1):
        xs[t] = x_filt[t] + J @ (xs[t + 1] - x_pred[t + 1])


def _sym(P):
    return 0.5 * (P + P.T)


def _rel_change(P_new, P_old):
    return float(np.max(np.abs(P_new - P_old)) / max(np.max(np.abs(P_new)), 1e-300))


@dataclass
class FilterResult:
    x_pred: np.ndarray    # x_{t|t-1}
    P_pred: np.ndarray
    x_filt: np.ndarray    # x_{t|t}
    P_filt: np.ndarray
    loglik: float
    n_obs: int
    steady_from: int = None   # first frame with frozen covariances


@dataclass
class SmootherResult:
    x_smooth: np.ndarray
    P_smooth: np.ndarray
    P_lag: np.ndarray         # Cov(x_{t+1}, x_t | y_{1:T})
    steady_range: tuple = None


def kalman_filter(Y, obs, A, Q, r, Sigma0, steady_state=False, ss_tol=1e-12, ss_min_burn=10):
    Y = np.asarray(Y, np.float64)
    T, n = Y.shape
    obs = np.ones(n, bool) if obs is None else np.asarray(obs, bool)
    mask = np.broadcast_to(obs, (T, n)) & np.isfinite(Y)
    use_ss = steady_state and bool(np.all(mask == mask[0])) and mask[0].any()
    Sigma0 = _sym(np.asarray(Sigma0, np.float64))

    I = np.eye(n)
    x_pred = np.empty((T, n)); P_pred = np.empty((T, n, n))
    x_filt = np.empty((T, n)); P_filt = np.empty((T, n, n))
    ll = 0.0
    steady_from = None
    xp, Pp = np.zeros(n), Sigma0.copy()

    t = 0
    while t < T:
        if t > 0:
            xp = A @ x_filt[t - 1]
            Pp = _sym(A @ P_filt[t - 1] @ A.T + Q)
        x_pred[t] = xp; P_pred[t] = Pp
        v = np.flatnonzero(mask[t])
        if v.size == 0:
            x_filt[t] = xp; P_filt[t] = Pp
            t += 1
            continue
        S = _sym(Pp[np.ix_(v, v)] + np.diag(r[v]))
        L = np.linalg.cholesky(S)
        K = cho_solve((L, True), Pp[:, v].T).T
        e = Y[t, v] - xp[v]
        x_filt[t] = xp + K @ e
        IKC = I.copy(); IKC[:, v] -= K
        P_filt[t] = _sym(IKC @ Pp @ IKC.T + (K * r[v]) @ K.T)   # Joseph form
        alpha = solve_triangular(L, e, lower=True)
        ll -= 0.5 * (v.size * LOG2PI + 2.0 * np.sum(np.log(np.diag(L))) + alpha @ alpha)

        if use_ss and t >= ss_min_burn and _rel_change(Pp, P_pred[t - 1]) < ss_tol:
            # freeze the covariances and gain from frame t+1 on; only the means move
            steady_from = t + 1
            if t + 1 < T:
                Pp = _sym(A @ P_filt[t] @ A.T + Q)
                S = _sym(Pp[np.ix_(v, v)] + np.diag(r[v]))
                L = np.linalg.cholesky(S)
                K = cho_solve((L, True), Pp[:, v].T).T
                IKC = I.copy(); IKC[:, v] -= K
                P_pred[t + 1:] = Pp
                P_filt[t + 1:] = _sym(IKC @ Pp @ IKC.T + (K * r[v]) @ K.T)
                E = np.empty((T - t - 1, v.size))
                _ss_filter_means(A, np.ascontiguousarray(K), np.ascontiguousarray(Y[:, v]), v,
                                 x_filt[t], x_pred, x_filt, E, t + 1)
                Al = solve_triangular(L, E.T, lower=True)
                logdetS = 2.0 * np.sum(np.log(np.diag(L)))
                ll -= 0.5 * (E.shape[0] * (v.size * LOG2PI + logdetS) + np.sum(Al * Al))
            break
        t += 1

    return FilterResult(x_pred, P_pred, x_filt, P_filt, float(ll), int(mask.sum()), steady_from)


def rts_smoother(fr, A, steady_state=False, ss_tol=1e-12, ss_min_burn=10):
    """J_t = P_{t|t} A^T P_{t+1|t}^-1. In steady state J is constant after fr.steady_from, so the
    covariances are run backwards until they converge and then frozen."""
    T, n = fr.x_filt.shape
    xs = np.empty((T, n)); Ps = np.empty((T, n, n)); Plag = np.empty((max(T - 1, 0), n, n))
    xs[-1] = fr.x_filt[-1]; Ps[-1] = fr.P_filt[-1]
    f0 = fr.steady_from if steady_state else None

    def gain(t):
        return cho_solve(cho_factor(fr.P_pred[t + 1]), A @ fr.P_filt[t]).T

    def step(t, J):
        xs[t] = fr.x_filt[t] + J @ (xs[t + 1] - fr.x_pred[t + 1])
        Ps[t] = _sym(fr.P_filt[t] + J @ (Ps[t + 1] - fr.P_pred[t + 1]) @ J.T)
        Plag[t] = Ps[t + 1] @ J.T

    t = T - 2
    steady_range = None
    if f0 is not None and f0 <= T - 2:
        J = gain(T - 2)
        while t >= f0:
            step(t, J)
            if (T - 2 - t) >= ss_min_burn and t < T - 2 and _rel_change(Ps[t], Ps[t + 1]) < ss_tol:
                break
            t -= 1
        if t > f0:
            Ps[f0:t] = Ps[t]; Plag[f0:t] = Plag[t]
            _ss_smoother_means(J, fr.x_filt, fr.x_pred, xs, t - 1, f0)
            steady_range = (f0, t)
        t = f0 - 1
    while t >= 0:
        step(t, gain(t))
        t -= 1
    return SmootherResult(xs, Ps, Plag, steady_range)


def filter_smooth(Y, obs, A, Q, r, Sigma0, steady_state=False, smooth=True):
    fr = kalman_filter(Y, obs, A, Q, r, Sigma0, steady_state=steady_state)
    sr = rts_smoother(fr, A, steady_state=steady_state) if smooth else None
    return fr, sr


def standardise_fly(segs):
    """z-score each region over all of a fly's frames. segs are (n, T_k) as stored in the npz."""
    X = [np.asarray(s, np.float64).T for s in segs]
    allX = np.concatenate(X, axis=0)
    mu, sd = allX.mean(0), allX.std(0)
    return [(x - mu) / sd for x in X], mu, sd


def load_standardised(npz_path):
    """{fly: [(T_k, 36) standardised segments]}, region names, structural matrices, meta."""
    from build_dataset import load
    flies, names, S, meta = load(npz_path)
    return {fid: standardise_fly(segs)[0] for fid, segs in flies.items()}, names, S, meta
