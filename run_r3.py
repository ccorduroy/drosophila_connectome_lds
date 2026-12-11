"""
R3, unseen regions (the primary analysis): a set of regions is hidden in every fly, all flies are
fitted jointly on their visible regions, and each model is scored on how well its smoothed state
estimate reconstructs the hidden regions (Pearson r, Fisher-z averaged).

For every fraction hidden (25, 50, 75%) and each of the 10 hidden sets:
  A  fit M0 on the test mask and on each test + validation-fold mask: the warm starts
  B  fit every tuning configuration of every model on each test + fold mask (30 EM iterations,
     warm-started from A), score it on that fold's regions (M4: on each of its 20 shuffles)
  C  refit each model at its best configuration on the test mask and score the hidden regions
Hidden data never enter a fit. Then H1-H3 are tested with Holm correction over the 7 tests.

    python run_r3.py [--workers N] [--report_only]
    python run_r3.py --matrix CellCount      # sensitivity run: M3 and M4 on the CellCount matrix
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
from integrity import load_seeds, SETTINGS
from stats import paired, holm, fz, SESOI_R

FRACTIONS = H.FRACTIONS
_G = {}


def _init(payload):
    _G.update(payload)


def a0_for(model, cfg, perm=None):
    Wt, n = _G['Wt'], _G['n']
    h = {'d': cfg.get('d', 0.0), 'a_u': cfg.get('a_u', 0.0), 'a_w': cfg.get('a_w', 0.0)}
    if model == 'M0':
        return np.zeros((n, n))
    if model == 'M4':
        return P.prior_mean('M4', Wt=Wt, perm=perm, **h)
    if model == 'M5':
        return P.prior_mean('M3', Wt=_G['Wd'], **h)
    return P.prior_mean(model, n=n, Wt=Wt, **h)


def configs_for(model, seeds, Wt, perms, Wd=None):
    """The committed tuning configurations, minus any whose A0 has spectral radius >= 0.98.
    M4 and M5 use M3's configurations."""
    keep, dropped = [], []
    for c in seeds['random_search_v3']['M3' if model in ('M3', 'M4', 'M5') else model]:
        h = {'d': c.get('d', 0.0), 'a_u': c.get('a_u', 0.0), 'a_w': c.get('a_w', 0.0)}
        if model == 'M0':
            ok = True
        elif model == 'M4':
            ok = all(P.spectral_radius(P.prior_mean('M4', Wt=Wt, perm=p, **h)) < 0.98 for p in perms)
        elif model == 'M5':
            ok = P.spectral_radius(P.prior_mean('M3', Wt=Wd, **h)) < 0.98
        else:
            ok = P.spectral_radius(P.prior_mean(model, n=Wt.shape[0], Wt=Wt, **h)) < 0.98
        (keep if ok else dropped).append(c)
    return keep, dropped


def fit_job(job):
    flies, order, n = _G['flies'], _G['order'], _G['n']
    vis = np.ones(n, bool); vis[list(job['fit_hidden'])] = False
    segs = [np.where(vis, Y, np.nan) for f in order for Y in flies[f]]
    A0 = a0_for(job['model'], job['cfg'], job['perm'])
    init = em.warm_start(job['warm'], A0, vis) if job['warm'] is not None else None
    qkw = {}
    if init is not None:
        # prior on Q: visible block from the M0 warm start, hidden blocks from the model's wiring
        W = P.wiring_for(job['model'], Wt=_G['Wt'], perm=job['perm'], Wdist=_G.get('Wd'), n=n)
        Qt = P.q_target(job['warm'].Q, vis, W, SETTINGS['q_structured_frac'])
        init.Q = Qt.copy()
        init.Sigma0 = P.q_target(job['warm'].Sigma0, vis, W, SETTINGS['q_structured_frac'])
        qkw = dict(Q_target=Qt, kappa_Q=SETTINGS['kappa_Q'])
    res = em.fit(segs, vis, A0, job['cfg'].get('kappa', 0.0), init=init, max_iter=job['max_iter'], **qkw)
    _, kept = em.e_step(segs, vis, res.params, keep=True)
    sc = np.zeros(n, bool); sc[list(job['score'])] = True
    per_fly, k = {}, 0
    for f in order:
        kk = kept[k:k + len(flies[f])]; k += len(flies[f])
        rs, per_region = em.hidden_r(flies[f], kk, sc, 'smooth')
        rf, _ = em.hidden_r(flies[f], kk, sc, 'filt')
        per_fly[f] = {'r_smooth': rs, 'r_filt': rf, 'per_region': per_region}
    out = {'key': job['key'], 'stage': job['stage'], 'per_fly': per_fly, 'logpost': res.logpost,
           'n_iter': res.n_iter, 'converged': res.converged, 'flags': res.flags,
           'rho_A': res.diagnostics['rho_A']}
    if job['stage'] == 'A':
        p = res.params
        out['params'] = {'A': p.A.tolist(), 'Q': p.Q.tolist(), 'r': p.r.tolist(), 'Sigma0': p.Sigma0.tolist()}
    return out


def baselines(flies, order, Wt, sets_by_frac, perms, ctx_frames=2):
    """Non-Kalman baselines, scored like the models:
    B4 Gaussian conditioning on the visible regions (covariance from the other 19 flies),
    B5 B4 plus +/-2 frames of context (ridge), B6 wiring-weighted average of visible regions,
    B7 the same with shuffled wiring, B8 plain average. B6-B8 never touch hidden data."""
    n = Wt.shape[0]
    Z = {f: [Y.T for Y in flies[f]] for f in order}
    allZ = {f: np.concatenate(Z[f], 1) for f in order}
    Sxx = {f: allZ[f] @ allZ[f].T for f in order}; Nf = {f: allZ[f].shape[1] for f in order}
    Stot, Ntot = sum(Sxx.values()), sum(Nf.values())
    U = P.uniform(n)
    rows = lambda est, tru: [em.pearson(est[i], tru[i]) for i in range(len(tru))]
    out = {}
    for frac, sets in sets_by_frac.items():
        acc = {b: {f: [] for f in order} for b in ('B4', 'B5', 'B6', 'B7', 'B8')}
        for Hh in sets:
            Hh = np.array(Hh); V = np.setdiff1d(np.arange(n), Hh)

            def ctx(segs):
                X, Y = [], []
                for a in segs:
                    T = a.shape[1]
                    if T <= 2 * ctx_frames:
                        continue
                    X.append(np.concatenate([a[V][:, ctx_frames + o:T - ctx_frames + o]
                                             for o in range(-ctx_frames, ctx_frames + 1)], 0))
                    Y.append(a[:, ctx_frames:T - ctx_frames])
                return np.concatenate(X, 1), np.concatenate(Y, 1)
            C = {f: ctx(Z[f]) for f in order}
            Gx = {f: C[f][0] @ C[f][0].T for f in order}; Hx = {f: C[f][1][Hh] @ C[f][0].T for f in order}
            Gt, Ht = sum(Gx.values()), sum(Hx.values())

            def wavg(Wm, X):
                w = Wm[np.ix_(Hh, V)]
                return (w / w.sum(1, keepdims=True)) @ X
            for h in order:
                Ctr = (Stot - Sxx[h]) / (Ntot - Nf[h])
                B = Ctr[np.ix_(Hh, V)] @ np.linalg.inv(Ctr[np.ix_(V, V)] + 1e-3 * np.eye(len(V)))
                Y = allZ[h][Hh]
                acc['B4'][h].append(fz(rows(B @ allZ[h][V], Y)))
                Bc = (Ht - Hx[h]) @ np.linalg.inv(Gt - Gx[h] + 100 * np.eye(Gt.shape[0]))
                acc['B5'][h].append(fz(rows(Bc @ C[h][0], C[h][1][Hh])))
                acc['B6'][h].append(fz(rows(wavg(Wt, allZ[h][V]), Y)))
                acc['B7'][h].append(fz([fz(rows(wavg(P.permute(Wt, p), allZ[h][V]), Y)) for p in perms]))
                acc['B8'][h].append(fz(rows(wavg(U, allZ[h][V]), Y)))
        out[frac] = {b: {f: float(fz(v)) for f, v in d.items()} for b, d in acc.items()}
    return out


def tests(score, order):
    """The primary family: H1 (M3 - M1) and H2 (M3 - M4 and M3 - M2, both must hold) at each fraction,
    and H3 = (M3 - M4 at 75%) - (M3 - M4 at 25%). Holm over the 7; supported means Holm p < 0.05,
    median >= 0.02 and the 95% interval above 0. M3 - M5 is reported outside the family."""
    v = lambda fr, m: np.array([score[fr][m][f] for f in order])
    rows = []
    for fr in FRACTIONS:
        rows.append({'test': f'H1 {int(fr * 100)}%', 'parts': {'M3-M1': paired(v(fr, 'M3'), v(fr, 'M1'))}})
        rows.append({'test': f'H2 {int(fr * 100)}%', 'parts': {'M3-M4': paired(v(fr, 'M3'), v(fr, 'M4')),
                                                                'M3-M2': paired(v(fr, 'M3'), v(fr, 'M2'))}})
    g = lambda fr: v(fr, 'M3') - v(fr, 'M4')
    rows.append({'test': 'H3 (75% - 25%)', 'parts': {'gap75-gap25': paired(g(0.75), g(0.25))}})
    raw = [max(s['p'] for s in r['parts'].values()) for r in rows]
    for r, pr, pa in zip(rows, raw, holm(raw)):
        r['p_raw'], r['p_holm'] = float(pr), float(pa)
        r['supported'] = bool(pa < 0.05 and all(s['median'] >= SESOI_R and s['ci'][0] > 0 for s in r['parts'].values()))
    if 'M5' in score[FRACTIONS[0]]:
        for fr in FRACTIONS:
            s5 = paired(v(fr, 'M3'), v(fr, 'M5'))
            rows.append({'test': f'secondary: M3 - M5 {int(fr * 100)}%', 'parts': {'M3-M5': s5}, 'p_raw': s5['p'],
                         'meets_rule_uncorrected': bool(s5['p'] < 0.05 and s5['median'] >= SESOI_R and s5['ci'][0] > 0)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matrix', default='Connectivity', choices=['Connectivity', 'CellCount'])
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--report_only', action='store_true', help='rebuild the results from the cache')
    cfg = ap.parse_args()
    tag = 'r3_tierB_v3' + ('_cellcount' if cfg.matrix == 'CellCount' else '')
    cache_path, out_path = f"results/{tag}/fits.jsonl", f"results/{tag}.json"
    # M0-M2 don't use the structural matrix, so the CellCount run only refits M3 and M4
    models = tuple(SETTINGS['models']) if cfg.matrix == 'Connectivity' else ('M3', 'M4')
    full = all(m in models for m in ('M1', 'M2', 'M3', 'M4'))

    seeds = load_seeds()
    flies, names, S, _ = K.load_standardised('data_processed/fly_ito36.npz')
    order = sorted(flies)
    n = len(names)
    if cfg.matrix == 'CellCount':
        S['CellCount'] = S['WeakConnections'] + S['MediumConnections'] + S['StrongConnections']
    Wt = P.wiring(S[cfg.matrix].values)
    Wd = None
    if 'M5' in models:
        from build_distances import load_distances
        Wd = P.distance_wiring(load_distances()[0])
    perms = [seeds['shuffles'][s] for s in SETTINGS['shuffles']]
    set_idx = SETTINGS['hidden_sets']
    tune_iter, final_iter = SETTINGS['tuning_em_iters'], SETTINGS['final_em_iters_max']

    cfgs, dropped = {}, {}
    for m in models:
        cfgs[m], dropped[m] = configs_for(m, seeds, Wt, perms, Wd)
    sets = {fr: {j: seeds['hidden_sets'][str(int(100 * fr))][j] for j in set_idx} for fr in FRACTIONS}
    folds = {fr: {j: seeds['validation_folds'][str(int(100 * fr))][j] for j in set_idx} for fr in FRACTIONS}

    B = baselines(flies, order, Wt, {fr: [sets[fr][j] for j in set_idx] for fr in FRACTIONS}, perms)

    cache = H.Cache(cache_path)
    payload = {'flies': flies, 'order': order, 'n': n, 'Wt': Wt, 'Wd': Wd}
    pool = None
    if not cfg.report_only and cfg.workers > 1:
        pool = ProcessPoolExecutor(cfg.workers, initializer=_init, initargs=(payload,))
    else:
        _init(payload)
    try:
        jobs = []
        for fr in FRACTIONS:
            for j in set_idx:
                h = sets[fr][j]
                jobs.append(dict(key=f"A|{fr}|{j}|test", stage='A', fit_hidden=h, score=h, model='M0',
                                 cfg={'kappa': 0.0}, perm=None, warm=None, max_iter=final_iter))
                for q, v in enumerate(folds[fr][j]):
                    jobs.append(dict(key=f"A|{fr}|{j}|fold{q}", stage='A', fit_hidden=h + v, score=v, model='M0',
                                     cfg={'kappa': 0.0}, perm=None, warm=None, max_iter=final_iter))
        if not cfg.report_only:
            H.run_jobs(pool, cache, jobs, fit_job, 'stage A (M0 warm starts)')

        jobs = []
        for fr in FRACTIONS:
            for j in set_idx:
                h = sets[fr][j]
                for q, v in enumerate(folds[fr][j]):
                    warm = cache.params(f"A|{fr}|{j}|fold{q}") if f"A|{fr}|{j}|fold{q}" in cache.d else None
                    for m in models:
                        for ci, c in enumerate(cfgs[m]):
                            for si, pi in (enumerate(perms) if m == 'M4' else [(None, None)]):
                                jobs.append(dict(key=f"B|{fr}|{j}|fold{q}|{m}|c{ci}|s{si}", stage='B',
                                                 fit_hidden=h + v, score=v, model=m, cfg=c, perm=pi,
                                                 warm=warm, max_iter=tune_iter))
        if not cfg.report_only:
            H.run_jobs(pool, cache, jobs, fit_job, 'stage B (tuning)')

        chosen = {}
        for fr in FRACTIONS:
            for j in set_idx:
                for m in models:
                    def val(ci):
                        ks = [k for k in cache.d if k.startswith(f"B|{fr}|{j}|") and f"|{m}|c{ci}|" in k]
                        return np.mean([fz(list(r['r_smooth'] for r in cache.d[k]['per_fly'].values())) for k in ks]) \
                            if ks else -np.inf
                    chosen[(fr, j, m)] = int(np.argmax([val(ci) for ci in range(len(cfgs[m]))]))

        jobs = []
        for fr in FRACTIONS:
            for j in set_idx:
                h = sets[fr][j]
                warm = cache.params(f"A|{fr}|{j}|test") if f"A|{fr}|{j}|test" in cache.d else None
                for m in models:
                    ci = chosen[(fr, j, m)]
                    for si, pi in (enumerate(perms) if m == 'M4' else [(None, None)]):
                        jobs.append(dict(key=f"C|{fr}|{j}|{m}|c{ci}|s{si}", stage='C', fit_hidden=h, score=h,
                                         model=m, cfg=cfgs[m][ci], perm=pi, warm=warm, max_iter=final_iter))
        if not cfg.report_only:
            H.run_jobs(pool, cache, jobs, fit_job, 'stage C (final fits)')
    finally:
        if pool is not None:
            pool.shutdown()

    # per fly: Fisher-z over M4's shuffles, then over hidden sets
    def final_r(fr, j, m, key='r_smooth'):
        ci = chosen[(fr, j, m)]
        ks = [f"C|{fr}|{j}|{m}|c{ci}|s{si}" for si in (range(len(perms)) if m == 'M4' else [None])]
        return [cache.d[k] for k in ks if k in cache.d]

    score, score_f, diag = {}, {}, []
    for fr in FRACTIONS:
        score[fr], score_f[fr] = {}, {}
        for m in models:
            per_set, per_set_f = [], []
            for j in set_idx:
                rs = final_r(fr, j, m)
                if not rs:
                    continue
                per_set.append([fz([r['per_fly'][f]['r_smooth'] for r in rs]) for f in order])
                per_set_f.append([fz([r['per_fly'][f]['r_filt'] for r in rs]) for f in order])
                ci = chosen[(fr, j, m)]
                diag += [{'frac': fr, 'set': j, 'model': m, 'config': cfgs[m][ci], 'rho_A': r['rho_A'],
                          'n_iter': r['n_iter'], 'converged': r['converged'], 'flags': r['flags']} for r in rs]
            if per_set:
                score[fr][m] = dict(zip(order, (float(x) for x in fz(np.array(per_set), axis=0))))
                score_f[fr][m] = dict(zip(order, (float(x) for x in fz(np.array(per_set_f), axis=0))))
    complete = all(m in score[fr] for fr in FRACTIONS for m in models)

    print("hidden-region r, median over flies (smoothed [filtered]):")
    for fr in FRACTIONS:
        if all(m in score[fr] for m in models):
            print(f"   {int(fr * 100)}%: " + ", ".join(
                f"{m} {np.median(list(score[fr][m].values())):.3f} [{np.median(list(score_f[fr][m].values())):.3f}]"
                for m in models))

    # hidden sets are the units that vary independently (flies share each set's fit), so also
    # count how many sets each difference is positive in
    set_level = {}
    if complete and full:
        from scipy.stats import binomtest
        for fr in FRACTIONS:
            per = {}
            for j in set_idx:
                fly_r = {m: np.array([fz([r['per_fly'][f]['r_smooth'] for r in final_r(fr, j, m)]) for f in order])
                         for m in models}
                per[j] = {c: float(np.median(fly_r['M3'] - fly_r[c[3:]]))
                          for c in ('M3-M1', 'M3-M4', 'M3-M2', 'M3-M5') if c[3:] in fly_r}
                per[j]['kappa0'] = [m for m in ('M2', 'M3', 'M4') if cfgs[m][chosen[(fr, j, m)]].get('kappa', 0) == 0]
            summ = {}
            for comp in [c for c in ('M3-M1', 'M3-M4', 'M3-M2', 'M3-M5') if c in per[set_idx[0]]]:
                d = np.array([per[j][comp] for j in set_idx]); pos = int(np.sum(d > 0)); nz = int(np.sum(d != 0))
                summ[comp] = {'positive': pos, 'nonzero': nz, 'median': float(np.median(d)),
                              'sign_p': float(binomtest(pos, nz).pvalue) if nz else 1.0}
            set_level[fr] = {'per_set': per, 'summary': summ}

    rows = []
    if complete and full:
        rows = tests(score, order)
        for r in rows:
            parts = "; ".join(f"{k}: {s['median']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]" for k, s in r['parts'].items())
            verdict = ('SUPPORTED' if r['supported'] else 'not supported') if 'supported' in r else 'secondary'
            print(f"   {r['test']:24s} {verdict:14s} {parts}")
        b6_ok = {fr: bool(np.median(list(score[fr]['M3'].values())) >= np.median(list(B[fr]['B6'].values())))
                 for fr in FRACTIONS}
        h1b8 = {fr: paired(np.array([score[fr]['M3'][f] for f in order]), np.array([B[fr]['B8'][f] for f in order]))
                for fr in FRACTIONS}
        rows.append({'test': 'secondary: M3 reaches B6', 'by_fraction': {str(k): v for k, v in b6_ok.items()}})
        rows.append({'test': 'secondary: H1 against B8', 'by_fraction': {str(k): v for k, v in h1b8.items()}})

    with open(out_path, 'w') as f:
        json.dump({'settings': SETTINGS, 'matrix': cfg.matrix, 'n_configs': {m: len(cfgs[m]) for m in models},
                   'dropped_configs': dropped, 'baselines_r': {str(k): v for k, v in B.items()},
                   'chosen': {f"{fr}|{j}|{m}": cfgs[m][ci] for (fr, j, m), ci in chosen.items()},
                   'score_smooth': {str(k): v for k, v in score.items()},
                   'score_filt': {str(k): v for k, v in score_f.items()},
                   'tests': rows, 'set_level': {str(k): v for k, v in set_level.items()},
                   'diagnostics': diag, 'complete': complete}, f, indent=1, default=str)
    print(f"results -> {out_path}")


if __name__ == '__main__':
    main()
