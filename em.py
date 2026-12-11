"""
EM for the LDS with a matrix-normal prior on A and an inverse-Wishart prior on Q.

E-step: filter and smooth every segment, then sum over transitions t -> t+1 (N in total)
    S00 = sum E[x_t x_t^T],  S11 = sum E[x_{t+1} x_{t+1}^T],  S10 = sum E[x_{t+1} x_t^T]
M-step, with lambda = kappa N and nu = kappa_Q N:
    A   = (S10 + lambda A0)(S00 + lambda I)^-1
    Q   = [S11 - A S10^T - S10 A^T + A S00 A^T + lambda (A - A0)(A - A0)^T + nu Q_target] / (N + n + nu)
    r_i = mean over visible frames of (y_ti - x_ti|T)^2 + P_ii
Sigma0 stays fixed. EM stops once the log-posterior gain per observed entry stays below tol for
`patience` iterations. Hidden regions have no r_i; their rows of A and Q come only from the prior
and from their coupling to visible regions.
"""
from dataclasses import dataclass, field

import numpy as np

import kalman as K

Q_FLOOR, R_FLOOR = 1e-6, 1e-3


@dataclass
class Params:
    A: np.ndarray
    Q: np.ndarray
    r: np.ndarray
    Sigma0: np.ndarray

    def copy(self):
        return Params(self.A.copy(), self.Q.copy(), self.r.copy(), self.Sigma0.copy())


@dataclass
class Stats:
    S00: np.ndarray
    S11: np.ndarray
    S10: np.ndarray
    N: int
    r_num: np.ndarray
    N_i: np.ndarray
    loglik: float
    n_obs: int


@dataclass
class FitResult:
    params: Params
    A0: np.ndarray
    kappa: float
    logpost: float
    history: list
    n_iter: int
    converged: bool
    flags: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def _sym(M):
    return 0.5 * (M + M.T)


def _floor_eig(M, floor):
    w, V = np.linalg.eigh(_sym(M))
    return _sym((V * np.maximum(w, floor)) @ V.T)


def _masks(segments, obs):
    if isinstance(obs, (list, tuple)):
        return [np.asarray(m, bool) for m in obs]
    return [np.ones(Y.shape[1], bool) if obs is None else np.asarray(obs, bool) for Y in segments]


def e_step(segments, obs, p, steady_state=True, keep=False):
    n = p.A.shape[0]
    S00 = np.zeros((n, n)); S11 = np.zeros((n, n)); S10 = np.zeros((n, n))
    r_num = np.zeros(n); N_i = np.zeros(n, dtype=np.int64)
    N = 0; ll = 0.0; n_obs = 0
    kept = []
    for Y, m in zip(segments, _masks(segments, obs)):
        Y = np.asarray(Y, np.float64)
        fr, sr = K.filter_smooth(Y, m, p.A, p.Q, p.r, p.Sigma0, steady_state=steady_state)
        xs, Ps = sr.x_smooth, sr.P_smooth
        S00 += xs[:-1].T @ xs[:-1] + Ps[:-1].sum(0)
        S11 += xs[1:].T @ xs[1:] + Ps[1:].sum(0)
        S10 += xs[1:].T @ xs[:-1] + sr.P_lag.sum(0)
        N += Y.shape[0] - 1
        M = (np.broadcast_to(m, Y.shape) if m.ndim == 1 else m) & np.isfinite(Y)
        res = np.where(M, (np.where(M, Y, 0.0) - xs) ** 2 + np.einsum('tii->ti', Ps), 0.0)
        r_num += res.sum(0); N_i += M.sum(0)
        ll += fr.loglik; n_obs += fr.n_obs
        if keep:
            kept.append((fr, sr))
    st = Stats(S00, S11, S10, N, r_num, N_i, ll, n_obs)
    return (st, kept) if keep else st


def m_step(st, p, A0, kappa, Q_target=None, kappa_Q=0.0):
    n = A0.shape[0]
    lam = kappa * st.N
    nu = kappa_Q * st.N if Q_target is not None else 0.0
    A = np.linalg.solve((st.S00 + lam * np.eye(n)).T, (st.S10 + lam * A0).T).T
    D = A - A0
    R = st.S11 - A @ st.S10.T - st.S10 @ A.T + A @ st.S00 @ A.T + lam * D @ D.T
    Q = (R + nu * Q_target) / (st.N + n + nu) if nu > 0 else R / (st.N + n)
    Q = _floor_eig(Q, Q_FLOOR)
    r = p.r.copy()
    vis = st.N_i > 0
    r[vis] = np.maximum(st.r_num[vis] / st.N_i[vis], R_FLOOR)
    return Params(A, Q, r, p.Sigma0)


def log_posterior(st, p, A0, kappa, Q_target=None, kappa_Q=0.0):
    n = A0.shape[0]
    lam = kappa * st.N
    nu = kappa_Q * st.N if Q_target is not None else 0.0
    _, logdet = np.linalg.slogdet(p.Q)
    L = st.loglik - 0.5 * n * logdet
    if lam > 0:
        D = p.A - A0
        L -= 0.5 * lam * np.trace(np.linalg.solve(p.Q, D @ D.T))
    if nu > 0:
        L -= 0.5 * nu * logdet + 0.5 * nu * np.trace(np.linalg.solve(p.Q, Q_target))
    return float(L)


def visible_regions(segments, obs):
    vis = np.zeros(segments[0].shape[1], bool)
    for Y, m in zip(segments, _masks(segments, obs)):
        M = (np.broadcast_to(m, Y.shape) if m.ndim == 1 else m) & np.isfinite(Y)
        vis |= M.any(0)
    return vis


def hf_floor(segments, vis, fs=1.2, band=(0.45, 0.59), nperseg=128):
    """High-frequency (0.45-0.59 Hz) power as a fraction of variance, per visible region:
    a rough estimate of the observation-noise share."""
    from scipy.signal import welch
    num = np.zeros(int(vis.sum())); den = 0.0
    for Y in segments:
        X = Y[:, vis]
        if len(X) < 8:
            continue
        f, P = welch(X, fs=fs, nperseg=min(nperseg, len(X)), axis=0)
        b = (f >= band[0]) & (f <= band[1])
        if not b.any():
            continue
        num += len(X) * P[b].mean(0) * (fs / 2) / X.var(0)
        den += len(X)
    return num / den


def init_params(segments, obs, A0, ridge_lambda=100.0, jitter_rng=None):
    """A from a ridge VAR(1) on the visible regions (A0 elsewhere), r from the high-frequency
    floor, Sigma0 = Cov(y) - diag(r), Q = Sigma0 - A Sigma0 A^T."""
    segs = [np.asarray(Y, np.float64) for Y in segments]
    n = segs[0].shape[1]
    vis = visible_regions(segs, obs)
    v, h = np.flatnonzero(vis), np.flatnonzero(~vis)
    Xv = [Y[:, v] for Y in segs]
    S00 = sum(X[:-1].T @ X[:-1] for X in Xv)
    S10 = sum(X[1:].T @ X[:-1] for X in Xv)
    A = np.array(A0, np.float64, copy=True)
    A[np.ix_(v, v)] = np.linalg.solve((S00 + ridge_lambda * np.eye(len(v))).T, S10.T).T
    if jitter_rng is not None:
        A = A * (1.0 + 0.1 * jitter_rng.standard_normal(A.shape))
    r = np.full(n, np.nan)
    r[v] = np.maximum(hf_floor(segs, vis), 0.05)
    r[h] = np.mean(r[v])
    Sx = np.zeros((n, n))
    Sx[np.ix_(v, v)] = np.cov(np.concatenate(Xv).T) - np.diag(r[v])
    Sx[h, h] = np.mean(np.diag(Sx)[v])
    Sx = _floor_eig(Sx, 1e-4)
    Q = _floor_eig(Sx - A @ Sx @ A.T, 1e-4)
    return Params(A, Q, r, Sx)


def warm_start(p, A0, vis):
    """Start from another fit, with A's entries that touch hidden regions reset to A0."""
    q = p.copy()
    h = ~np.asarray(vis, bool)
    q.A[h, :] = A0[h, :]; q.A[:, h] = A0[:, h]
    return q


def fit(segments, obs, A0, kappa, init=None, max_iter=300, tol=1e-6, patience=5,
        steady_state=True, Q_target=None, kappa_Q=0.0):
    A0 = np.asarray(A0, np.float64)
    p = init.copy() if init is not None else init_params(segments, obs, A0)
    qp = dict(Q_target=Q_target, kappa_Q=kappa_Q)
    st = e_step(segments, obs, p, steady_state)
    L = log_posterior(st, p, A0, kappa, **qp)
    hist = [L]; small = 0; converged = False; it = 0
    for it in range(1, max_iter + 1):
        p = m_step(st, p, A0, kappa, **qp)
        st = e_step(segments, obs, p, steady_state)
        Lnew = log_posterior(st, p, A0, kappa, **qp)
        if Lnew < L - 1e-8 * abs(L):
            raise RuntimeError(f"log posterior decreased at iteration {it}: {L:.10g} -> {Lnew:.10g}")
        gain = (Lnew - L) / st.n_obs
        hist.append(Lnew); L = Lnew
        small = small + 1 if gain < tol else 0
        if small >= patience:
            converged = True
            break

    flags = [] if converged else ['max_iter']
    rho = float(np.max(np.abs(np.linalg.eigvals(p.A))))
    if rho >= 0.98:
        flags.append('rho>=0.98')
    if rho >= 1.0:
        p.A = p.A * (0.99 / rho)
        flags.append('rho_shrunk')
    n = len(A0)
    diag = {'n_iter': it, 'logpost': L, 'rho_A': rho,
            'cond_S00_lam': float(np.linalg.cond(st.S00 + kappa * st.N * np.eye(n))),
            'min_eig_Q': float(np.linalg.eigvalsh(p.Q).min()),
            'r_max': float(np.nanmax(p.r[st.N_i > 0])), 'r_min': float(np.nanmin(p.r[st.N_i > 0])),
            'frac_neg_A0_offdiag': float(np.mean(A0[~np.eye(n, dtype=bool)] < 0)),
            'N': st.N, 'n_obs': st.n_obs, 'kappa': kappa,
            'kappa_Q': kappa_Q if Q_target is not None else 0.0, 'flags': flags}
    return FitResult(p, A0, kappa, L, hist, it, converged, flags, diag)


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    da, db = np.sqrt(a @ a), np.sqrt(b @ b)
    if da < 1e-12 * max(1.0, db) or db == 0:
        return 0.0      # a constant estimate (hidden region decoupled from everything) scores 0
    return float(a @ b / (da * db))


def fisher_mean(rs):
    rs = np.clip(np.asarray(rs, float), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(rs))))


def hidden_r(segments_truth, results, hidden, which='smooth'):
    """Pearson r between estimated and true hidden series, per region (segments pooled), then
    Fisher-z averaged over regions."""
    h = np.flatnonzero(hidden)
    est = np.concatenate([(sr.x_smooth if which == 'smooth' else fr.x_filt)[:, h] for fr, sr in results])
    tru = np.concatenate([Y[:, h] for Y in segments_truth])
    per = [pearson(est[:, j], tru[:, j]) for j in range(len(h))]
    return fisher_mean(per), per


def one_step_r2(Y, fr, vis, t_from=0):
    """1 - SSE/SS of the one-step predictions x_{t+1|t} on the visible regions, from frame t_from."""
    v = np.flatnonzero(vis)
    idx = np.arange(max(1, t_from), Y.shape[0])
    e = Y[np.ix_(idx, v)] - fr.x_pred[np.ix_(idx, v)]
    return float(1.0 - np.sum(e * e) / np.sum(Y[np.ix_(idx, v)] ** 2))
