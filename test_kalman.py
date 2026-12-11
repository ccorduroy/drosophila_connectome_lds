"""
Tests for kalman.py: the filter and smoother against brute-force Gaussian conditioning (U1-U4),
covariances staying symmetric and PSD over a long run (U6), and the steady-state shortcut against
the exact recursion on synthetic data and on three real flies (U9).

    python test_kalman.py     (or pytest -q test_kalman.py)
"""
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import em
import kalman as K
from integrity import load_seeds, unit_seed

TOL_U1 = 1e-9; TOL_U2 = 1e-8; TOL_U4 = 1e-9; TOL_U6 = -1e-10; TOL_U9 = 1e-4


def random_system(n, rng, rho=0.9):
    A = rng.standard_normal((n, n))
    A *= rho / max(abs(np.linalg.eigvals(A)))
    B = rng.standard_normal((n, n)); Q = B @ B.T / n + 0.1 * np.eye(n)
    r = rng.uniform(0.1, 1.0, n)
    B = rng.standard_normal((n, n)); S0 = B @ B.T / n + 0.5 * np.eye(n)
    return A, Q, r, S0


def simulate(A, Q, r, S0, T, rng):
    n = A.shape[0]
    Lq = np.linalg.cholesky(Q); x = np.linalg.cholesky(S0) @ rng.standard_normal(n)
    X = np.empty((T, n))
    for t in range(T):
        if t > 0:
            x = A @ x + Lq @ rng.standard_normal(n)
        X[t] = x
    return X, X + np.sqrt(r) * rng.standard_normal((T, n))


def joint_state_cov(A, Q, S0, T):
    """Covariance of the stacked states x_1..x_T."""
    n = A.shape[0]
    Sig = [S0]
    for _ in range(1, T):
        Sig.append(A @ Sig[-1] @ A.T + Q)
    Apow = [np.eye(n)]
    for _ in range(1, T):
        Apow.append(A @ Apow[-1])
    Kxx = np.empty((T * n, T * n))
    for t in range(T):
        for s in range(t + 1):
            B = Apow[t - s] @ Sig[s]
            Kxx[t*n:(t+1)*n, s*n:(s+1)*n] = B
            Kxx[s*n:(s+1)*n, t*n:(t+1)*n] = B.T
    return Kxx


def brute_condition(Kxx, Y, mask, r, upto):
    """Mean and covariance of all states given the observed entries of frames 1..upto."""
    T, n = Y.shape
    m = mask.copy(); m[upto:] = False
    idx = np.flatnonzero(m.ravel())
    if idx.size == 0:
        return np.zeros(T * n), Kxx.copy()
    Kyy = Kxx[np.ix_(idx, idx)] + np.diag(np.tile(r, T)[idx])
    Kxy = Kxx[:, idx]
    c = cho_factor(Kyy)
    return Kxy @ cho_solve(c, Y.ravel()[idx]), Kxx - Kxy @ cho_solve(c, Kxy.T)


def brute_loglik(Kxx, Y, mask, r):
    T, n = Y.shape
    idx = np.flatnonzero(mask.ravel())
    if idx.size == 0:
        return 0.0
    Kyy = Kxx[np.ix_(idx, idx)] + np.diag(np.tile(r, T)[idx])
    L = np.linalg.cholesky(Kyy); a = np.linalg.solve(L, Y.ravel()[idx])
    return float(-0.5 * (idx.size * np.log(2*np.pi) + 2*np.sum(np.log(np.diag(L))) + a @ a))


def blk(M, t, s, n):
    return M[t*n:(t+1)*n, s*n:(s+1)*n]


def compare_to_brute(A, Q, r, S0, Y, mask):
    """Max abs errors: filtered mean and cov, smoothed mean and cov, lag-one cov, log-likelihood."""
    T, n = Y.shape
    fr, sr = K.filter_smooth(Y, mask, A, Q, r, S0)
    Kxx = joint_state_cov(A, Q, S0, T)
    ef = efc = 0.0
    for t in range(T):
        mu, C = brute_condition(Kxx, Y, mask, r, t + 1)
        ef = max(ef, np.max(np.abs(fr.x_filt[t] - mu[t*n:(t+1)*n])))
        efc = max(efc, np.max(np.abs(fr.P_filt[t] - blk(C, t, t, n))))
    mu, C = brute_condition(Kxx, Y, mask, r, T)
    es = max(np.max(np.abs(sr.x_smooth[t] - mu[t*n:(t+1)*n])) for t in range(T))
    esc = max(np.max(np.abs(sr.P_smooth[t] - blk(C, t, t, n))) for t in range(T))
    el = max((np.max(np.abs(sr.P_lag[t] - blk(C, t + 1, t, n))) for t in range(T - 1)), default=0.0)
    ell = abs(fr.loglik - brute_loglik(Kxx, Y, mask, r))
    return ef, efc, es, esc, el, ell


CASES = [(0, 10), (1, 50), (2, 200)]     # (seed, T) at n = 3


def test_U1_filter_smoother_full_obs():
    for seed, T in CASES:
        rng = np.random.default_rng(unit_seed(1, seed))
        A, Q, r, S0 = random_system(3, rng)
        _, Y = simulate(A, Q, r, S0, T, rng)
        ef, efc, es, esc, _, _ = compare_to_brute(A, Q, r, S0, Y, np.ones((T, 3), bool))
        assert max(ef, efc, es, esc) < TOL_U1, (seed, T, ef, efc, es, esc)


def test_U2_loglik():
    for seed, T in CASES:
        rng = np.random.default_rng(unit_seed(2, seed))
        A, Q, r, S0 = random_system(3, rng)
        _, Y = simulate(A, Q, r, S0, T, rng)
        fr = K.kalman_filter(Y, None, A, Q, r, S0)
        d = abs(fr.loglik - brute_loglik(joint_state_cov(A, Q, S0, T), Y, np.ones((T, 3), bool), r))
        assert d < TOL_U2, (seed, T, d)


def _random_mask(T, n, rng, p_miss=0.35, p_allmiss=0.1):
    mask = rng.random((T, n)) > p_miss
    mask[rng.random(T) < p_allmiss] = False
    mask[0] = False; mask[-1] = False      # all-missing first and last frames
    if T > 4:
        mask[2:4] = False                  # and two in a row
    return mask


def test_U3_missing():
    for seed, T in CASES:
        rng = np.random.default_rng(unit_seed(3, seed))
        A, Q, r, S0 = random_system(3, rng)
        _, Y = simulate(A, Q, r, S0, T, rng)
        mask = _random_mask(T, 3, rng)
        Y = Y.copy(); Y[~mask] = rng.standard_normal((~mask).sum()) * 1e6    # must never be read
        ef, efc, es, esc, el, ell = compare_to_brute(A, Q, r, S0, Y, mask)
        assert max(ef, efc, es, esc) < TOL_U1, (seed, T, ef, efc, es, esc)
        assert ell < TOL_U2, (seed, T, ell)
        Yn = Y.copy(); Yn[~mask] = np.nan      # NaN-as-missing gives the same answer
        a = K.kalman_filter(Y, mask, A, Q, r, S0); b = K.kalman_filter(Yn, None, A, Q, r, S0)
        assert np.array_equal(a.x_filt, b.x_filt) and a.loglik == b.loglik


def test_U4_lag_one_cross_cov():
    for seed, T in CASES:
        rng = np.random.default_rng(unit_seed(4, seed))
        A, Q, r, S0 = random_system(3, rng)
        _, Y = simulate(A, Q, r, S0, T, rng)
        for mask in (np.ones((T, 3), bool), _random_mask(T, 3, rng)):
            el = compare_to_brute(A, Q, r, S0, Y, mask)[4]
            assert el < TOL_U4, (seed, T, el)


def test_U6_psd_long_run(T=40_000, n=36):
    rng = np.random.default_rng(unit_seed(6))
    A, Q, r, S0 = random_system(n, rng, rho=0.97)
    Q = Q * 1e-3; r = r * 1e-4             # tiny noise: ill-conditioned covariances
    _, Y = simulate(A, Q, r, S0, T, rng)
    mask = rng.random((T, n)) > 0.3        # time-varying, so no steady state
    mask[rng.random(T) < 0.02] = False
    fr, sr = K.filter_smooth(Y, mask, A, Q, r, S0)
    worst = np.inf
    for P in (fr.P_pred, fr.P_filt, sr.P_smooth):
        for i in range(0, T, 5000):
            B = P[i:i + 5000]
            assert np.array_equal(B, B.transpose(0, 2, 1)), "covariance not exactly symmetric"
            worst = min(worst, np.linalg.eigvalsh(B).min())
    assert worst >= TOL_U6, worst


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def steady_vs_exact(Y, obs, A, Q, r, S0):
    ex_f, ex_s = K.filter_smooth(Y, obs, A, Q, r, S0, steady_state=False)
    ss_f, ss_s = K.filter_smooth(Y, obs, A, Q, r, S0, steady_state=True)
    d = {'x_filt': _rel(ss_f.x_filt, ex_f.x_filt), 'P_filt': _rel(ss_f.P_filt, ex_f.P_filt),
         'x_pred': _rel(ss_f.x_pred, ex_f.x_pred), 'P_pred': _rel(ss_f.P_pred, ex_f.P_pred),
         'x_smooth': _rel(ss_s.x_smooth, ex_s.x_smooth), 'P_smooth': _rel(ss_s.P_smooth, ex_s.P_smooth),
         'P_lag': _rel(ss_s.P_lag, ex_s.P_lag), 'loglik': abs(ss_f.loglik - ex_f.loglik) / abs(ex_f.loglik)}
    return d, ss_f.steady_from


def test_U9_steady_state_synthetic():
    rng = np.random.default_rng(unit_seed(9))
    n, T = 36, 1900
    A, Q, r, S0 = random_system(n, rng, rho=0.9)
    _, Y = simulate(A, Q, r, S0, T, rng)
    for obs in (np.ones(n, bool), rng.permutation(n) >= 18):    # all visible, and half hidden
        d, f0 = steady_vs_exact(Y, obs, A, Q, r, S0)
        assert f0 is not None and f0 < 200, f0
        assert max(d.values()) < TOL_U9, d


def test_U9_steady_state_real(fly_ids=('2017-10-26_1', '2017-11-08_1', '2018-10-20_1')):
    """Parameters from the standard initialisation pooled over all flies, all regions visible and
    with the committed 50% hidden set 0."""
    flies, names, _, _ = K.load_standardised('data_processed/fly_ito36.npz')
    n = len(names)
    segs = [s for v in flies.values() for s in v]
    vis_half = np.ones(n, bool); vis_half[load_seeds()['hidden_sets']['50'][0]] = False
    for vis in (np.ones(n, bool), vis_half):
        p = em.init_params(segs, vis, np.zeros((n, n)))
        for fid in fly_ids:
            for Yk in flies[fid]:
                d, _ = steady_vs_exact(Yk, vis, p.A, p.Q, p.r, p.Sigma0)
                assert max(d.values()) < TOL_U9, (fid, d)


if __name__ == '__main__':
    ok = True
    for f in (test_U1_filter_smoother_full_obs, test_U2_loglik, test_U3_missing, test_U4_lag_one_cross_cov,
              test_U6_psd_long_run, test_U9_steady_state_synthetic, test_U9_steady_state_real):
        t0 = time.perf_counter()
        try:
            f(); res = 'PASS'
        except AssertionError as e:
            res = f'FAIL {e}'; ok = False
        print(f"{f.__name__:36s} {res}  ({time.perf_counter() - t0:.1f} s)")
    sys.exit(0 if ok else 1)
