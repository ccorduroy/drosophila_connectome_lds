"""
R2, data-limited: fit each fly on its first m transitions alone and score one-step R^2 on its last
30% (m = 30 ... 1000). Each model's configuration for a fly is the one with the best mean score on
the other 19 flies, cut the same way. Tests H4 (M3 vs M0) and whether the wiring adds anything.

    python run_r2.py [--workers N] [--report_only]
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import em
import harness as H
import kalman as K
import prior as P
from build_distances import load_distances
from integrity import load_seeds, SETTINGS

M_VALUES = (30, 60, 120, 250, 500, 1000)
TEST_FRAC = 0.3
RIDGE = 100.0
CACHE, OUT = 'results/r2_tierB_v3/fits.jsonl', 'results/r2_tierB_v3.json'
_G = {}


def _init(payload):
    _G.update(payload)


def test_start(segs):
    """Index (over all within-segment transitions, in time order) where the test part starts."""
    n_tr = sum(len(Y) - 1 for Y in segs)
    return n_tr - int(round(TEST_FRAC * n_tr))


def train_segments(segs, m):
    """The fly's first m transitions, as segment pieces."""
    out, left = [], m
    for Y in segs:
        if left <= 0:
            break
        k = min(left, len(Y) - 1)
        if k >= 1:
            out.append(Y[:k + 1]); left -= k
    return out


def test_r2(segs, pred_fn):
    """1 - SSE/SS over the test transitions; pred_fn(Y) gives one-step predictions for a segment."""
    tr = [(k, t) for k, Y in enumerate(segs) for t in range(len(Y) - 1)]
    preds = {}
    sse = ss = 0.0
    for k, t in tr[test_start(segs):]:
        if k not in preds:
            preds[k] = pred_fn(segs[k])
        y = segs[k][t + 1]
        e = y - preds[k][t + 1]
        sse += float(e @ e); ss += float(y @ y)
    return 1.0 - sse / ss


def fit_job(job):
    segs = _G['flies'][job['fly']]
    wir = _G['wir']
    res = em.fit(train_segments(segs, job['m']), None, wir.a0(job['eff']), wir.kappa(job['eff']),
                 max_iter=job['iters'])
    p = res.params
    r2 = test_r2(segs, lambda Y: K.kalman_filter(Y, None, p.A, p.Q, p.r, p.Sigma0, steady_state=True).x_pred)
    return {'key': job['key'], 'R2': r2, 'n_iter': res.n_iter, 'converged': res.converged,
            'flags': res.flags, 'rho_A': res.diagnostics['rho_A']}


def ridge_b3(segs, m):
    """Baseline: ridge VAR(1) fitted on the same first m transitions."""
    pieces = train_segments(segs, m)
    X0 = np.concatenate([Y[:-1] for Y in pieces]); X1 = np.concatenate([Y[1:] for Y in pieces])
    A = np.linalg.solve(X0.T @ X0 + RIDGE * np.eye(X0.shape[1]), X0.T @ X1).T

    def pred(Y):
        out = np.zeros_like(Y); out[1:] = Y[:-1] @ A.T
        return out
    return test_r2(segs, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--report_only', action='store_true', help='rebuild the results from the cache')
    cfg = ap.parse_args()

    seeds = load_seeds()
    flies, names, S, _ = K.load_standardised('data_processed/fly_ito36.npz')
    order = sorted(flies)
    D, _ = load_distances()
    shuffle_ids = SETTINGS['shuffles']
    iters = SETTINGS['final_em_iters_max']
    wir = H.Wirings(P.wiring(S['Connectivity'].values), P.distance_wiring(D),
                    [(s, seeds['shuffles'][s]) for s in shuffle_ids])
    table, dropped = H.model_table(wir, shuffle_ids)
    effs = sorted({k for m in table for _, ks in table[m] for k in ks})
    avail = {(f, m): m <= test_start(flies[f]) for f in order for m in M_VALUES}
    missing = [f"{f} m={m}" for (f, m), ok in avail.items() if not ok]

    B3 = {m: {f: ridge_b3(flies[f], m) for f in order if avail[(f, m)]} for m in M_VALUES}
    cache = H.Cache(CACHE)
    payload = {'flies': flies, 'wir': wir}
    pool = None
    if not cfg.report_only and cfg.workers > 1:
        pool = ProcessPoolExecutor(cfg.workers, initializer=_init, initargs=(payload,))
    else:
        _init(payload)
    try:
        # largest m first: those fits take longest
        jobs = [{'key': f"{f}|{m}|{e}", 'fly': f, 'm': m, 'eff': e, 'iters': iters}
                for m in sorted(M_VALUES, reverse=True) for f in order if avail[(f, m)] for e in effs]
        if not cfg.report_only:
            H.run_jobs(pool, cache, jobs, fit_job, 'fits')
    finally:
        if pool is not None:
            pool.shutdown()

    def val(f, m, keys):    # M4: mean over its shuffles
        rs = [cache.d.get(f"{f}|{m}|{k}") for k in keys]
        return float(np.mean([r['R2'] for r in rs])) if all(r is not None for r in rs) else np.nan

    score, chosen, complete = {}, {}, True
    for m in M_VALUES:
        fl = [f for f in order if avail[(f, m)]]
        for mod in H.MODELS:
            V = np.array([[val(f, m, ks) for _, ks in table[mod]] for f in fl])     # flies x configs
            complete &= not np.isnan(V).any()
            score[(m, mod)] = {}
            for i, f in enumerate(fl):
                others = np.delete(V, i, axis=0)
                ci = int(np.nanargmax(np.nanmean(others, axis=0))) if np.isfinite(others).any() else 0
                chosen[(m, mod, f)] = table[mod][ci][0]
                score[(m, mod)][f] = float(V[i, ci])

    print("median one-step R^2:\n      m  " + "  ".join(f"{x:>7s}" for x in H.MODELS + ('B3',)))
    for m in M_VALUES:
        print(f"   {m:4d}  " + "  ".join(f"{np.median(list(score[(m, x)].values())):7.4f}" for x in H.MODELS)
              + f"  {np.median(list(B3[m].values())):7.4f}")
    tests = {}
    if complete:
        for m in M_VALUES:
            fl = sorted(score[(m, 'M3')])
            tests[m] = {}
            for b in ('M0', 'M1', 'M2', 'M4', 'M5'):
                s = H.compare([score[(m, 'M3')][f] for f in fl], [score[(m, b)][f] for f in fl], 'R2')
                tests[m][f'M3-{b}'] = s
                print(f"   m = {m:4d}  M3-{b}: {H.fmt(s)}")
    recs = list(cache.d.values())

    with open(OUT, 'w') as f:
        json.dump({'complete': complete, 'm_values': list(M_VALUES), 'unscored': missing,
                   'configs': {x: [h for h, _ in table[x]] for x in H.MODELS}, 'dropped_configs': dropped,
                   'scores': {f"{m}|{x}": v for (m, x), v in score.items()},
                   'chosen': {f"{m}|{x}|{fl}": c for (m, x, fl), c in chosen.items()},
                   'baseline_B3m': {str(m): v for m, v in B3.items()}, 'tests': {str(m): v for m, v in tests.items()},
                   'diagnostics_summary': {'n_fits': len(recs), 'n_capped': sum(not r['converged'] for r in recs)}},
                  f, indent=1, default=str)
    print(f"results -> {OUT}")


if __name__ == '__main__':
    main()
