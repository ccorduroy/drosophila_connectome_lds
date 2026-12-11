"""
Tests for em.py and prior.py.

  U5   the log posterior never decreases, with and without missing data and a never-seen region
  U5q  same with the prior on Q
  U7   rescaling a region's data rescales its state and leaves R^2 and hidden-region r unchanged
  U8   with r -> 0 and every region visible, one M-step equals the closed-form ridge fit with prior A0
  U10  kappa_Q = 0 reproduces the EM without the Q prior; the Q target keeps the visible block

    python test_em.py     (or pytest -q test_em.py)
"""
import sys
import time

import numpy as np

import em
import prior as P
from integrity import load_seeds, unit_seed
from test_kalman import random_system, simulate

TOL_U5 = 1e-8; TOL_U7 = 1e-6; TOL_U8 = 1e-5


def _data(n, Ts, rng, rho=0.85):
    A, Q, r, S0 = random_system(n, rng, rho=rho)
    return [simulate(A, Q, r, S0, T, rng)[1] for T in Ts], (A, Q, r, S0)


def _worst_drop(hist):
    h = np.asarray(hist)
    return float(((h[:-1] - h[1:]) / np.abs(h[:-1])).max())


def test_U5_monotonic():
    for case, (kappa, missing) in enumerate([(0.0, False), (0.0, True), (0.1, False), (0.1, True)]):
        rng = np.random.default_rng(unit_seed(5, case))
        n = 5
        segs, _ = _data(n, (150, 120), rng)
        A0 = 0.4 * np.eye(n) + 0.1 * P.uniform(n)
        obs, init = None, None
        if missing:
            obs = []
            for Y in segs:
                m = rng.random(Y.shape) > 0.3
                m[rng.random(len(Y)) < 0.1] = False
                m[:, 4] = False                       # region 4 never observed
                obs.append(m)
            segs = [np.where(m, Y, 0.0) for Y, m in zip(segs, obs)]
            init = em.Params(A0.copy() + 0.05 * rng.standard_normal((n, n)), np.eye(n) * 0.5,
                             np.full(n, 0.3), np.eye(n))
        res = em.fit(segs, obs, A0, kappa, init=init, max_iter=60, tol=-np.inf)
        assert _worst_drop(res.history) <= TOL_U5, case


def test_U5q_monotonic_q_prior():
    for case, kq in enumerate((0.1, 1.0)):
        rng = np.random.default_rng(unit_seed(5, 10 + case))
        n = 6
        segs, _ = _data(n, (200, 150), rng)
        vis = np.ones(n, bool); vis[[4, 5]] = False
        segs = [np.where(vis, Y, np.nan) for Y in segs]
        Wt = P.wiring(np.exp(rng.standard_normal((n, n))))
        A0 = P.prior_mean('M3', Wt=Wt, d=0.25, a_u=0.25, a_w=0.5)
        base = em.init_params(segs, vis, A0)
        Qt = P.q_target(base.Q, vis, Wt)
        init = base.copy(); init.Q = Qt.copy(); init.Sigma0 = P.q_target(base.Sigma0, vis, Wt)
        res = em.fit(segs, vis, A0, 0.1, init=init, max_iter=60, tol=-np.inf, Q_target=Qt, kappa_Q=kq)
        assert _worst_drop(res.history) <= TOL_U5, kq


def test_U10_q_prior_reduction():
    rng = np.random.default_rng(unit_seed(10))
    n = 6
    segs, _ = _data(n, (200,), rng)
    vis = np.ones(n, bool); vis[5] = False
    segs = [np.where(vis, Y, np.nan) for Y in segs]
    Wt = P.wiring(np.exp(rng.standard_normal((n, n))))
    A0 = P.prior_mean('M3', Wt=Wt, d=0.25, a_u=0.25, a_w=0.5)
    base = em.init_params(segs, vis, A0)
    Qt = P.q_target(base.Q, vis, Wt)
    a = em.fit(segs, vis, A0, 0.1, init=base, max_iter=20, tol=-np.inf)
    b = em.fit(segs, vis, A0, 0.1, init=base, max_iter=20, tol=-np.inf, Q_target=Qt, kappa_Q=0.0)
    assert a.history == b.history and np.array_equal(a.params.Q, b.params.Q) and np.array_equal(a.params.A, b.params.A)
    v, h = np.flatnonzero(vis), np.flatnonzero(~vis)
    sym = 0.5 * (base.Q + base.Q.T)
    assert np.allclose(Qt[np.ix_(v, v)], sym[np.ix_(v, v)], atol=1e-8)
    assert np.linalg.eigvalsh(Qt).min() > 0
    Q0 = P.q_target(base.Q, vis, None)
    assert np.allclose(Q0[np.ix_(h, v)], 0) and np.allclose(np.diag(Q0)[h], np.mean(np.diag(sym)[v]))


class _OneRegion:
    def __init__(self, fr, i):
        self.x_pred = fr.x_pred[:, [i]]


def test_U7_scale_invariance():
    """Started from correspondingly transformed parameters, since the ridge start isn't scale-equivariant."""
    rng = np.random.default_rng(unit_seed(7))
    n = 5
    segs, _ = _data(n, (300, 250), rng)
    hidden = np.zeros(n, bool); hidden[4] = True
    vis = ~hidden
    c = np.ones(n); c[1] = 3.0; c[4] = 0.25
    D, Di = np.diag(c), np.diag(1 / c)
    segs2 = [Y * c for Y in segs]
    A0 = np.zeros((n, n))
    p0 = em.init_params(segs, vis, 0.3 * np.eye(n) + 0.05 * P.uniform(n))
    p0s = em.Params(D @ p0.A @ Di, D @ p0.Q @ D, p0.r * c ** 2, D @ p0.Sigma0 @ D)
    r1 = em.fit(segs, vis, A0, 0.0, init=p0, max_iter=25, tol=-np.inf)
    r2 = em.fit(segs2, vis, A0, 0.0, init=p0s, max_iter=25, tol=-np.inf)
    dA = np.max(np.abs(Di @ r2.params.A @ D - r1.params.A)) / np.max(np.abs(r1.params.A))
    _, k1 = em.e_step(segs, vis, r1.params, keep=True)
    _, k2 = em.e_step(segs2, vis, r2.params, keep=True)
    dR2 = max(abs(em.one_step_r2(Y[:, [i]], _OneRegion(fr, i), [True]) -
                  em.one_step_r2(Y2[:, [i]], _OneRegion(fr2, i), [True]))
              for (Y, (fr, _)), (Y2, (fr2, _)) in zip(zip(segs, k1), zip(segs2, k2))
              for i in np.flatnonzero(vis))
    dr = abs(em.hidden_r(segs, k1, hidden)[0] - em.hidden_r(segs2, k2, hidden)[0])
    assert max(dA, dR2, dr) < TOL_U7, (dA, dR2, dr)


def test_U8_ridge_reduction():
    rng = np.random.default_rng(unit_seed(8))
    n = 36
    segs, (A, Q, _, S0) = _data(n, (800, 600, 700), rng, rho=0.8)
    Wt = P.wiring(np.exp(rng.standard_normal((n, n)) * 2))
    A0 = P.prior_mean('M3', Wt=Wt, d=0.5, a_u=0.25, a_w=1.0)
    S00 = sum(Y[:-1].T @ Y[:-1] for Y in segs); S10 = sum(Y[1:].T @ Y[:-1] for Y in segs)
    N = sum(len(Y) - 1 for Y in segs)
    for kappa in (0.0, 0.01, 1.0):
        p = em.Params(A.copy(), Q.copy(), np.full(n, 1e-6), S0.copy())
        A_em = em.m_step(em.e_step(segs, None, p), p, A0, kappa).A
        lam = kappa * N
        A_ridge = np.linalg.solve((S00 + lam * np.eye(n)).T, (S10 + lam * A0).T).T
        assert np.max(np.abs(A_em - A_ridge)) < TOL_U8, kappa


def test_prior_recipe():
    rng = np.random.default_rng(unit_seed(20))
    n = 36
    Wt = P.wiring(np.exp(rng.standard_normal((n, n)) * 2))
    assert np.allclose(Wt.sum(1), 1) and np.all(np.diag(Wt) == 0)
    A0 = P.prior_mean('M3', Wt=Wt, d=0.5, a_u=0.25, a_w=1.0)
    assert np.allclose(A0.sum(1), 0.75)                       # row sums are d + a_u
    A4 = P.prior_mean('M4', Wt=Wt, d=0.5, a_u=0.25, a_w=1.0, perm=load_seeds()['shuffles'][0])
    assert np.allclose(A4.sum(1), 0.75) and np.allclose(np.diag(A4), 0.5)
    assert np.allclose(np.sort(A4.ravel()), np.sort(A0.ravel()))
    assert np.allclose(P.prior_mean('M2', n=n, d=0.5, a_u=0.25), P.prior_mean('M3', Wt=Wt, d=0.5, a_u=0.25, a_w=0))


if __name__ == '__main__':
    ok = True
    for f in (test_prior_recipe, test_U5_monotonic, test_U5q_monotonic_q_prior, test_U7_scale_invariance,
              test_U8_ridge_reduction, test_U10_q_prior_reduction):
        t0 = time.perf_counter()
        try:
            f(); res = 'PASS'
        except AssertionError as e:
            res = f'FAIL {e}'; ok = False
        print(f"{f.__name__:28s} {res}  ({time.perf_counter() - t0:.1f} s)")
    sys.exit(0 if ok else 1)
