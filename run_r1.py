"""
R1, population: train on 19 fully observed flies, test on the held-out fly (or, with --by day,
hold out a whole recording day). The prior shouldn't matter here because 19 flies pin down A (H5).

Each model is tuned by inner 3-fold cross-validation over the training flies, once for one-step
R^2 (T1) and once per hidden fraction for hidden-region r (T2, regions hidden in the test fly only),
then refitted on all training flies and scored on the held-out fly.

    python run_r1.py [--by day] [--workers N] [--report_only]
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
from stats import fz

RIDGE = 100.0
_G = {}


def _init(payload):
    _G.update(payload)


def day_of(fly):
    return fly.split('_')[0]


def baselines_t1(flies, order):
    """B1 persistence, B2 per-region AR(1), B3 ridge VAR(1), each fitted on the other 19 flies."""
    pairs = {f: (np.concatenate([Y[:-1].T for Y in flies[f]], 1), np.concatenate([Y[1:].T for Y in flies[f]], 1))
             for f in order}
    r2 = lambda pred, x1: float(1.0 - np.sum((x1 - pred) ** 2) / np.sum(x1 ** 2))
    n = flies[order[0]][0].shape[1]
    out = {'B1': {}, 'B2': {}, 'B3': {}}
    for h in order:
        tr = [pairs[f] for f in order if f != h]
        G = sum(x0 @ x0.T for x0, _ in tr); Hm = sum(x1 @ x0.T for x0, x1 in tr)
        x0, x1 = pairs[h]
        out['B1'][h] = r2(x0, x1)
        out['B2'][h] = r2((np.diag(Hm) / (np.diag(G) + RIDGE))[:, None] * x0, x1)
        out['B3'][h] = r2(Hm @ np.linalg.inv(G + RIDGE * np.eye(n)) @ x0, x1)
    return out


def cluster_ci(a, b, clusters, n_boot=10_000, seed=0):
    """Bootstrap over recording days of the median paired difference."""
    d = np.asarray(a, float) - np.asarray(b, float)
    cl = np.asarray(clusters); u = np.unique(cl)
    groups = [d[cl == c] for c in u]
    rng = np.random.default_rng(seed)
    meds = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(n_boot)]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return {'median': float(np.median(d)), 'ci_days': [float(lo), float(hi)], 'n_days': int(len(u))}


def score_t1(segs, p):
    """Filtered one-step R^2 pooled over segments, and log-likelihood per observed entry."""
    sse = ss = ll = 0.0; nobs = 0
    for Y in segs:
        fr = K.kalman_filter(Y, None, p.A, p.Q, p.r, p.Sigma0, steady_state=True)
        e = Y[1:] - fr.x_pred[1:]
        sse += float(np.sum(e * e)); ss += float(np.sum(Y[1:] ** 2)); ll += fr.loglik; nobs += fr.n_obs
    return 1.0 - sse / ss, ll / nobs


def score_t2(segs, p, hidden):
    """Hide `hidden` in this fly only: smoothed r, filtered r, smoothed R^2 of the hidden regions."""
    hid = np.zeros(p.A.shape[0], bool); hid[list(hidden)] = True
    res = [K.filter_smooth(Y, ~hid, p.A, p.Q, p.r, p.Sigma0, steady_state=True) for Y in segs]
    rs = em.hidden_r(segs, res, hid, 'smooth')[0]
    rf = em.hidden_r(segs, res, hid, 'filt')[0]
    est = np.concatenate([sr.x_smooth[:, hid] for _, sr in res]); tru = np.concatenate([Y[:, hid] for Y in segs])
    return rs, rf, float(1.0 - np.sum((tru - est) ** 2) / np.sum(tru ** 2))


def _fit(train, key, max_iter):
    segs = [Y for f in train for Y in _G['flies'][f]]
    return em.fit(segs, None, _G['wir'].a0(key), _G['wir'].kappa(key), max_iter=max_iter)


def tune_job(job):
    train = _G['folds'][job['fold']]['train']
    val = train[job['inner']::3]
    res = _fit([f for f in train if f not in val], job['eff'], job['iters'])
    p = res.params
    out = {'key': job['key'], 'T1': {f: score_t1(_G['flies'][f], p)[0] for f in val}, 'T2': {}}
    for fr, sets in _G['sets'].items():
        out['T2'][str(fr)] = {f: float(fz([score_t2(_G['flies'][f], p, h)[0] for h in sets])) for f in val}
    out['n_iter'] = res.n_iter; out['rho_A'] = res.diagnostics['rho_A']
    return out


def final_job(job):
    fold = _G['folds'][job['fold']]
    res = _fit(fold['train'], job['eff'], job['iters'])
    p = res.params
    per_fly = {}
    for f in fold['test']:
        segs = _G['flies'][f]
        t1, llo = score_t1(segs, p)
        t2 = {str(fr): [score_t2(segs, p, h) for h in sets] for fr, sets in _G['sets'].items()}
        per_fly[f] = {'T1': t1, 'loglik_per_obs': llo,
                      'T2_smooth': {k: [v[0] for v in vs] for k, vs in t2.items()},
                      'T2_filt': {k: [v[1] for v in vs] for k, vs in t2.items()},
                      'T2_R2': {k: [v[2] for v in vs] for k, vs in t2.items()}}
    return {'key': job['key'], 'per_fly': per_fly, 'logpost': res.logpost, 'n_iter': res.n_iter,
            'converged': res.converged, 'flags': res.flags, 'rho_A': res.diagnostics['rho_A']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--by', default='fly', choices=['fly', 'day'])
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--report_only', action='store_true', help='rebuild the results from the cache')
    cfg = ap.parse_args()
    tag = 'r1_tierB_v3' + ('_day' if cfg.by == 'day' else '')
    cache_path, out_path = f"results/{tag}/fits.jsonl", f"results/{tag}.json"

    seeds = load_seeds()
    flies, names, S, _ = K.load_standardised('data_processed/fly_ito36.npz')
    order = sorted(flies)
    Wt = P.wiring(S['Connectivity'].values)
    D, _ = load_distances()
    shuffle_ids = SETTINGS['shuffles']
    tune_iter, final_iter = SETTINGS['tuning_em_iters'], SETTINGS['final_em_iters_max']
    wir = H.Wirings(Wt, P.distance_wiring(D), [(s, seeds['shuffles'][s]) for s in shuffle_ids])
    table, dropped = H.model_table(wir, shuffle_ids)
    sets = {fr: [seeds['hidden_sets'][str(int(100 * fr))][j] for j in SETTINGS['hidden_sets']] for fr in H.FRACTIONS}

    if cfg.by == 'fly':
        units = [[f] for f in order]
    else:
        units = [[f for f in order if day_of(f) == d] for d in sorted({day_of(f) for f in order})]
    folds = [{'test': u, 'train': [f for f in order if f not in u]} for u in units]
    test_flies = [f for fo in folds for f in fo['test']]

    from run_r3 import baselines as baselines_t2
    B1 = baselines_t1(flies, order)
    B2 = baselines_t2(flies, order, Wt, sets, [seeds['shuffles'][s] for s in shuffle_ids])

    payload = {'flies': flies, 'wir': wir, 'folds': folds, 'sets': sets}
    cache = H.Cache(cache_path)
    pool = None
    if not cfg.report_only and cfg.workers > 1:
        pool = ProcessPoolExecutor(cfg.workers, initializer=_init, initargs=(payload,))
    else:
        _init(payload)
    try:
        effs = sorted({k for m in table for _, ks in table[m] for k in ks})
        jobs = [{'key': f"T|{fi}|{i}|{e}", 'fold': fi, 'inner': i, 'eff': e, 'iters': tune_iter}
                for fi in range(len(folds)) for i in range(3) for e in effs]
        if not cfg.report_only:
            H.run_jobs(pool, cache, jobs, tune_job, 'tuning')

        def inner_score(fi, keys, obj, fr=None):
            vals = []
            for k in keys:        # M4: one key per shuffle
                per_inner = []
                for i in range(3):
                    r = cache.d.get(f"T|{fi}|{i}|{k}")
                    if r is None:
                        return -np.inf
                    v = list(r['T1'].values()) if obj == 'T1' else list(r['T2'][str(fr)].values())
                    per_inner.append(np.mean(v) if obj == 'T1' else fz(v))
                vals.append(np.mean(per_inner))
            return float(np.mean(vals))

        chosen = {}
        for fi in range(len(folds)):
            for m in H.MODELS:
                cs = table[m]
                chosen[(fi, m, 'T1')] = int(np.argmax([inner_score(fi, ks, 'T1') for _, ks in cs]))
                for fr in H.FRACTIONS:
                    chosen[(fi, m, fr)] = int(np.argmax([inner_score(fi, ks, 'T2', fr) for _, ks in cs]))
        need = {(fi, k) for (fi, m, _), ci in chosen.items() for k in table[m][ci][1]}
        jobs = [{'key': f"F|{fi}|{e}", 'fold': fi, 'eff': e, 'iters': final_iter} for fi, e in sorted(need)]
        if not cfg.report_only:
            H.run_jobs(pool, cache, jobs, final_job, 'final fits')
    finally:
        if pool is not None:
            pool.shutdown()

    fold_of = {f: fi for fi, fo in enumerate(folds) for f in fo['test']}
    score = {'T1': {}, 'loglik_per_obs': {}, **{f'T2_{k}|{fr}': {} for k in ('smooth', 'filt', 'R2') for fr in H.FRACTIONS}}
    complete = True
    for m in H.MODELS:
        for name in score:
            score[name][m] = {}
        for f in test_flies:
            fi = fold_of[f]

            def recs(obj):
                return [cache.d.get(f"F|{fi}|{k}") for k in table[m][chosen[(fi, m, obj)]][1]]
            r1 = recs('T1')
            if any(r is None for r in r1):
                complete = False; continue
            score['T1'][m][f] = float(np.mean([r['per_fly'][f]['T1'] for r in r1]))
            score['loglik_per_obs'][m][f] = float(np.mean([r['per_fly'][f]['loglik_per_obs'] for r in r1]))
            for fr in H.FRACTIONS:
                rr = recs(fr)
                if any(r is None for r in rr):
                    complete = False; continue
                score[f'T2_smooth|{fr}'][m][f] = float(fz([fz(r['per_fly'][f]['T2_smooth'][str(fr)]) for r in rr]))
                score[f'T2_filt|{fr}'][m][f] = float(fz([fz(r['per_fly'][f]['T2_filt'][str(fr)]) for r in rr]))
                score[f'T2_R2|{fr}'][m][f] = float(np.mean([np.mean(r['per_fly'][f]['T2_R2'][str(fr)]) for r in rr]))
    # noise ceiling for one-step R^2: 1 - the fly's mean high-frequency floor
    ceiling = {f: float(1.0 - np.mean(em.hf_floor(flies[f], np.ones(len(names), bool)))) for f in test_flies}

    med = lambda d: float(np.median(list(d.values()))) if d else float('nan')
    print("one-step R^2: " + ", ".join(f"{m} {med(score['T1'][m]):.4f}" for m in H.MODELS))
    for fr in H.FRACTIONS:
        print(f"hidden r at {int(fr * 100)}%: " + ", ".join(f"{m} {med(score[f'T2_smooth|{fr}'][m]):.4f}" for m in H.MODELS))
    tests = {}
    if complete:
        for name, metric in [('T1', 'R2')] + [(f'T2_smooth|{fr}', 'r') for fr in H.FRACTIONS]:
            tests[name] = {}
            for b in ('M0', 'M1', 'M2', 'M4', 'M5'):
                a_ = [score[name]['M3'][f] for f in test_flies]; b_ = [score[name][b][f] for f in test_flies]
                s = H.compare(a_, b_, metric)
                if cfg.by == 'day':
                    s['cluster'] = cluster_ci(a_, b_, [day_of(f) for f in test_flies])
                tests[name][f'M3-{b}'] = s
                print(f"   {name:16s} M3-{b}: {H.fmt(s)}")
    fins = [cache.d[k] for k in (f"F|{fi}|{e}" for fi, e in need) if k in cache.d]

    with open(out_path, 'w') as f:
        json.dump({'complete': complete,
                   'configs': {m: [h for h, _ in table[m]] for m in H.MODELS}, 'dropped_configs': dropped,
                   'chosen': {f"{fi}|{m}|{obj}": table[m][ci][0] for (fi, m, obj), ci in chosen.items()},
                   'folds': folds, 'scores': score, 'noise_ceiling': ceiling,
                   'baselines_T1': B1, 'baselines_T2': {str(k): v for k, v in B2.items()}, 'tests': tests,
                   'diagnostics': [{k: v for k, v in r.items() if k != 'per_fly'} for r in fins]},
                  f, indent=1, default=str)
    print(f"results -> {out_path}")


if __name__ == '__main__':
    main()
