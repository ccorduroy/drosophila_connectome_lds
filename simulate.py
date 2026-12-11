"""
Simulation checks S0-S3, run before any fit on real data (gate G2).

Each check simulates 20 flies of 1,900 frames from a known A built on the real Connectivity
matrix, with a 47% observation-noise floor like the real data, and runs the same R3 pipeline:
nested tuning over the committed validation folds, warm starts from M0, the inverse-Wishart prior
on Q, and M4 averaged over 5 shuffles. d and a_u are held at their true values (0.5, 0.25);
kappa and, for wiring models, a_w are tuned.

    S0  hidden regions are only identified up to scale and sign; M0 and M1 can't reconstruct them
    S1  A follows the connectome: M3 should beat M4 and M2 (and the R2 learning curve shows it)
    S2  A follows an unrelated wiring: M3 should not beat M4 or M2
    S3  A follows a relabelled connectome: the matching relabelling should beat M3

    python simulate.py      -> results/simulations_v2.json
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

import em
import kalman as K
import prior as P
from integrity import load_seeds, sim_seed
from stats import paired, supported, significant, fz

T_FLY, FLOOR = 1900, 0.47
TRUE_H = {'d': 0.5, 'a_u': 0.25, 'a_w': 1.0}

CFG = SimpleNamespace(
    n_flies=20, n_sets=3, n_shuffles=5, fractions=[0.25, 0.5, 0.75], fractions_s23=[0.5],
    n_val=3, tune_iter=30, tune_perms=5, tune_kappa=[0.01, 0.1, 1.0], tune_aw=[0.0, 0.5, 1.0, 2.0],
    max_iter_m0=150, max_iter=300, kappa_Q=1.0,
    r2_m=[30, 120, 500, 1000], n_flies_r2=20, n_tune_flies=5,
    workers=os.cpu_count() or 1, out='results/simulations_v2.json')


def make_truth(base_A0, rng, noise=0.2, rho_max=0.95):
    """A = base + 20% noise; Q scaled so the state carries 1 - FLOOR of each region's variance."""
    n = base_A0.shape[0]
    E = rng.standard_normal((n, n))
    A = base_A0 + noise * np.linalg.norm(base_A0) / np.linalg.norm(E) * E
    rho = P.spectral_radius(A)
    if rho >= rho_max:
        A *= rho_max / rho
    B = rng.standard_normal((n, n))
    Q = B @ B.T / n + 0.5 * np.eye(n)
    Sx = solve_discrete_lyapunov(A, Q)
    s = (1 - FLOOR) / np.mean(np.diag(Sx))
    Q *= s; Sx *= s
    r = FLOOR / (1 - FLOOR) * np.diag(Sx)
    return A, Q, r, Sx


def simulate_flies(A, Q, r, Sx, rng, n_flies, T=T_FLY):
    n = A.shape[0]
    Lq, L0 = np.linalg.cholesky(Q), np.linalg.cholesky(Sx)
    flies = []
    for _ in range(n_flies):
        X = np.empty((T, n)); x = L0 @ rng.standard_normal(n)
        W = rng.standard_normal((T, n)) @ Lq.T
        for t in range(T):
            if t:
                x = A @ x + W[t]
            X[t] = x
        Y = X + np.sqrt(r) * rng.standard_normal((T, n))
        flies.append([(Y - Y.mean(0)) / Y.std(0)])
    return flies


def fmt(s):
    return (f"median {s['median']:+.4f}, HL {s['hl']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}], "
            f"p = {s['p']:.3g}{'  -> supported' if supported(s) else ''}")


# ---- worker jobs ----
_G = {}


def _init_worker(payload):
    _G.update(payload)


def _r3_job(job):
    """Fit all flies with job['fit_hidden'] hidden; return per-fly (smoothed, filtered) r on job['score']."""
    flies = _G['flies']
    n = flies[0][0].shape[1]
    vis = np.ones(n, bool); vis[list(job['fit_hidden'])] = False
    segs = [np.where(vis, Y, np.nan) for f in flies for Y in f]
    init = em.warm_start(job['warm'], job['A0'], vis) if job['warm'] is not None else None
    qkw = {}
    if job.get('kappa_Q', 0.0) > 0 and init is not None:
        Qt = P.q_target(job['warm'].Q, vis, job.get('Wq'))
        init.Q = Qt.copy(); init.Sigma0 = P.q_target(job['warm'].Sigma0, vis, job.get('Wq'))
        qkw = dict(Q_target=Qt, kappa_Q=job['kappa_Q'])
    res = em.fit(segs, vis, job['A0'], job['kappa'], init=init, max_iter=job['max_iter'], **qkw)
    _, kept = em.e_step(segs, vis, res.params, keep=True)
    sc = np.zeros(n, bool); sc[list(job['score'])] = True
    out, k = [], 0
    for f in flies:
        kk = kept[k:k + len(f)]; k += len(f)
        out.append((em.hidden_r(f, kk, sc, 'smooth')[0], em.hidden_r(f, kk, sc, 'filt')[0]))
    return np.array(out), (res.params if job['keep_params'] else None), res.diagnostics


def _r2_job(job):
    """Fit one fly on its first m frames; one-step R^2 on its last 30%."""
    which, fly, m, A0, kappa, max_iter = job
    Y = _G[which][fly][0]
    res = em.fit([Y[:m + 1]], None, A0, kappa, max_iter=max_iter)
    fr = K.kalman_filter(Y, None, res.params.A, res.params.Q, res.params.r, res.params.Sigma0,
                         steady_state=True)
    return em.one_step_r2(Y, fr, np.ones(Y.shape[1], bool), t_from=int(0.7 * len(Y)))


def _pool(payload):
    if CFG.workers <= 1:
        _init_worker(payload)
        return None
    return ProcessPoolExecutor(CFG.workers, initializer=_init_worker, initargs=(payload,))


def _map(pool, fn, jobs):
    return list(map(fn, jobs)) if pool is None else list(pool.map(fn, jobs))


def _configs(model):
    if model in ('M1', 'M2'):
        return [{'kappa': k} for k in CFG.tune_kappa]
    return [{'kappa': k, 'a_w': a} for k in CFG.tune_kappa for a in CFG.tune_aw]


def _Wq(kind, W, perm, n):
    if kind in ('M0', 'M1'):
        return None
    if kind == 'M2':
        return P.uniform(n)
    if kind == 'M4':
        return P.permute(W, perm)
    return W


def _A0(model, Wt, h, perm=None):
    n = Wt.shape[0]
    if model == 'M0':
        return np.zeros((n, n))
    if model == 'M1':
        return P.prior_mean('M1', n=n, d=TRUE_H['d'])
    if model == 'M2':
        return P.prior_mean('M2', n=n, d=TRUE_H['d'], a_u=TRUE_H['a_u'])
    hh = {**TRUE_H, 'a_w': h.get('a_w', TRUE_H['a_w'])}
    if model == 'M4':
        return P.prior_mean('M4', Wt=Wt, perm=perm, **hh)
    return P.prior_mean('M3', Wt=h.get('Wt', Wt), **hh)


def r3_scores(flies, Wt, models, fractions, perms, n_sets, extra_wirings=None):
    """Per-fly hidden-region r for each model, Fisher-z averaged over hidden sets (and over
    shuffles for M4). Same three stages as run_r3.py: M0 warm starts, tuning on the validation
    folds, final fit at the chosen setting. extra_wirings adds M3-like models on other wirings."""
    seeds = load_seeds()
    n = Wt.shape[0]
    extra_wirings = extra_wirings or {}
    out = {}
    pool = _pool({'flies': flies})
    try:
        for frac in fractions:
            key = str(int(100 * frac))
            sets = seeds['hidden_sets'][key][:n_sets]
            vals = [seeds['validation_folds'][key][si][:CFG.n_val] for si in range(len(sets))]

            jobsA, keyA = [], []
            for si, h in enumerate(sets):
                for j, v in [(None, [])] + list(enumerate(vals[si])):
                    jobsA.append(dict(fit_hidden=h + v, score=v or h, A0=np.zeros((n, n)), kappa=0.0,
                                      warm=None, max_iter=CFG.max_iter_m0, keep_params=True))
                    keyA.append((si, j))
            resA = dict(zip(keyA, _map(pool, _r3_job, jobsA)))

            mods = [(m, m, Wt) for m in models if m != 'M0'] + [(nm, 'M3', W2) for nm, W2 in extra_wirings.items()]
            jobsB, keyB = [], []
            for si, h in enumerate(sets):
                for name, kind, W in mods:
                    for ci, c in enumerate(_configs(kind)):
                        for j, v in enumerate(vals[si]):
                            for pi in (perms[:CFG.tune_perms] if kind == 'M4' else [None]):
                                jobsB.append(dict(fit_hidden=h + v, score=v, A0=_A0(kind, W, {**c, 'Wt': W}, pi),
                                                  kappa=c['kappa'], warm=resA[(si, j)][1], max_iter=CFG.tune_iter,
                                                  keep_params=False, kappa_Q=CFG.kappa_Q, Wq=_Wq(kind, W, pi, n)))
                                keyB.append((si, name, ci))
            val_score = {}
            for k, (sc, _, _) in zip(keyB, _map(pool, _r3_job, jobsB)):
                val_score.setdefault(k, []).append(fz(sc[:, 0]))
            chosen = {}
            for si in range(len(sets)):
                for name, kind, W in mods:
                    cs = _configs(kind)
                    chosen[(si, name)] = cs[max(range(len(cs)), key=lambda ci: np.mean(val_score[(si, name, ci)]))]

            jobsC, keyC = [], []
            for si, h in enumerate(sets):
                for name, kind, W in mods:
                    c = chosen[(si, name)]
                    for pi in (perms if kind == 'M4' else [None]):
                        jobsC.append(dict(fit_hidden=h, score=h, A0=_A0(kind, W, {**c, 'Wt': W}, pi),
                                          kappa=c['kappa'], warm=resA[(si, None)][1], max_iter=CFG.max_iter,
                                          keep_params=False, kappa_Q=CFG.kappa_Q, Wq=_Wq(kind, W, pi, n)))
                        keyC.append((si, name))
            resC = _map(pool, _r3_job, jobsC)

            per = {'M0': {si: [resA[(si, None)][0]] for si in range(len(sets))}}
            for (si, name), (sc, _, _) in zip(keyC, resC):
                per.setdefault(name, {}).setdefault(si, []).append(sc)
            out[frac] = {m: fz(np.stack([fz(np.stack(v)) for v in d.values()])) for m, d in per.items()}
            out[frac]['_chosen'] = {f"{name} set {si}": c for (si, name), c in chosen.items()}
            out[frac]['_diag'] = [r[2] for r in list(resA.values()) + resC]
    finally:
        if pool is not None:
            pool.shutdown()
    return out      # out[frac][model]: (flies, 2) array of smoothed and filtered r


def r2_scores(flies, tune_flies, Wt, ms, perms):
    """Per-fly one-step R^2 at each m for M0, M2, M3, M4, tuned on separate simulated flies."""
    mods = ['M2', 'M3', 'M4']
    pool = _pool({'flies': flies, 'tune': tune_flies})
    try:
        jobs, keys = [], []
        for m in ms:
            for mod in mods:
                for ci, c in enumerate(_configs(mod)):
                    for pi in (perms[:CFG.tune_perms] if mod == 'M4' else [None]):
                        for f in range(len(tune_flies)):
                            jobs.append(('tune', f, m, _A0(mod, Wt, c, pi), c['kappa'], CFG.max_iter))
                            keys.append((m, mod, ci))
        sc = {}
        for k, v in zip(keys, _map(pool, _r2_job, jobs)):
            sc.setdefault(k, []).append(v)
        chosen = {}
        for m in ms:
            for mod in mods:
                cs = _configs(mod)
                chosen[(m, mod)] = cs[max(range(len(cs)), key=lambda ci: np.mean(sc[(m, mod, ci)]))]

        jobs, keys = [], []
        for m in ms:
            for f in range(len(flies)):
                jobs.append(('flies', f, m, np.zeros_like(Wt), 0.0, CFG.max_iter)); keys.append((m, 'M0', f))
                for mod in mods:
                    c = chosen[(m, mod)]
                    for pi in (perms if mod == 'M4' else [None]):
                        jobs.append(('flies', f, m, _A0(mod, Wt, c, pi), c['kappa'], CFG.max_iter))
                        keys.append((m, mod, f))
        acc = {}
        for (m, mod, f), v in zip(keys, _map(pool, _r2_job, jobs)):
            acc.setdefault((m, mod), {}).setdefault(f, []).append(v)
    finally:
        if pool is not None:
            pool.shutdown()
    return {k: np.array([np.mean(d[f]) for f in sorted(d)]) for k, d in acc.items()}, chosen


def _compare(name, sc, frac, a, b):
    s = paired(sc[frac][a][:, 0], sc[frac][b][:, 0])
    print(f"   {name} {int(frac*100)}% hidden, {a} - {b}: {fmt(s)}")
    return s


def S0(Wt):
    rng = np.random.default_rng(sim_seed(0))
    n = Wt.shape[0]
    A, Q, r, Sx = make_truth(P.prior_mean('M3', Wt=Wt, **TRUE_H), rng)
    flies = simulate_flies(A, Q, r, Sx, rng, CFG.n_flies)
    hidden = load_seeds()['hidden_sets']['50'][0]
    vis = np.ones(n, bool); vis[hidden] = False
    # rescaling or flipping hidden coordinates must leave the likelihood unchanged
    c = np.ones(n); c[hidden] = rng.choice([-3.0, -0.5, 0.4, 2.5], len(hidden))
    D, Di = np.diag(c), np.diag(1 / c)
    segs = [np.where(vis, f[0], np.nan) for f in flies[:3]]
    ll1 = sum(K.kalman_filter(Y, vis, A, Q, r, Sx).loglik for Y in segs)
    ll2 = sum(K.kalman_filter(Y, vis, D @ A @ Di, D @ Q @ D, r, D @ Sx @ D).loglik for Y in segs)
    gauge = abs(ll1 - ll2) / abs(ll1)
    # M0 and M1 never couple hidden regions to anything, so their r should be ~0
    sc = r3_scores(flies, Wt, ['M0', 'M1', 'M3'], [0.5], [], n_sets=1)[0.5]
    worst = max(np.max(np.abs(sc['M0'][:, 0])), np.max(np.abs(sc['M1'][:, 0])))
    ok = gauge < 1e-8 and worst < 0.05
    print(f"S0: likelihood change under hidden rescaling {gauge:.1e}; max |r| for M0/M1 {worst:.3f}; "
          f"median M3 r {np.median(sc['M3'][:, 0]):+.3f}: {'PASS' if ok else 'FAIL'}")
    return ok, {'gauge_rel': gauge, 'max_abs_r_M0_M1': worst,
                'median_r': {m: float(np.median(sc[m][:, 0])) for m in ('M0', 'M1', 'M3')}}


def S1(Wt, perms):
    rng = np.random.default_rng(sim_seed(1))
    A, Q, r, Sx = make_truth(P.prior_mean('M3', Wt=Wt, **TRUE_H), rng)
    flies = simulate_flies(A, Q, r, Sx, rng, CFG.n_flies)
    sc = r3_scores(flies, Wt, ['M0', 'M2', 'M3', 'M4'], CFG.fractions, perms, CFG.n_sets)
    print("S1 (A follows the connectome), R3:")
    det, rec = True, {'R3': {}, 'R2': {}}
    for fr in CFG.fractions:
        a = _compare('S1', sc, fr, 'M3', 'M4'); b = _compare('S1', sc, fr, 'M3', 'M2')
        rec['R3'][fr] = {'M3-M4': a, 'M3-M2': b, 'chosen': sc[fr]['_chosen'],
                         'median_r': {m: float(np.median(sc[fr][m][:, 0])) for m in ('M0', 'M2', 'M3', 'M4')}}
        det &= supported(a) and supported(b)
    if 0.25 in CFG.fractions and 0.75 in CFG.fractions:
        g = lambda fr: sc[fr]['M3'][:, 0] - sc[fr]['M4'][:, 0]
        rec['H3_like'] = paired(g(0.75), g(0.25))
        print(f"   (M3-M4 at 75%) - (M3-M4 at 25%): {fmt(rec['H3_like'])}")

    print("S1, R2 (fit on the first m frames, one-step R^2 on the last 30%):")
    tune = simulate_flies(A, Q, r, Sx, rng, CFG.n_tune_flies)
    s2, chosen = r2_scores(flies[:CFG.n_flies_r2], tune, Wt, CFG.r2_m, perms)
    gaps = []
    for m in CFG.r2_m:
        a = paired(s2[(m, 'M3')], s2[(m, 'M4')]); b = paired(s2[(m, 'M3')], s2[(m, 'M2')])
        med = {k: float(np.median(s2[(m, k)])) for k in ('M0', 'M2', 'M3', 'M4')}
        print(f"   m = {m:4d}: " + ", ".join(f"{k} {v:.3f}" for k, v in med.items()) + f";  M3-M4 {fmt(a)}")
        gaps.append(a['hl'])
        rec['R2'][m] = {'M3-M4': a, 'M3-M2': b, 'median_R2': med,
                        'chosen': {k: chosen[(m, k)] for k in ('M2', 'M3', 'M4')}}
    first = rec['R2'][CFG.r2_m[0]]
    ok_r2 = supported(first['M3-M4'], 0.01) and supported(first['M3-M2'], 0.01) and gaps[-1] < gaps[0]
    print(f"   S1: {'PASS' if det else 'FAIL'} (R2 gap shrinks with m: {'yes' if ok_r2 else 'no'})")
    rec['detected_R3'] = det; rec['R2_ok'] = ok_r2
    return det, rec


def S2(Wt, perms):
    rng = np.random.default_rng(sim_seed(2))
    n = Wt.shape[0]
    Wr = P.wiring(np.exp(2.0 * rng.standard_normal((n, n))))
    A, Q, r, Sx = make_truth(P.prior_mean('M3', Wt=Wr, **TRUE_H), rng)
    flies = simulate_flies(A, Q, r, Sx, rng, CFG.n_flies)
    sc = r3_scores(flies, Wt, ['M0', 'M2', 'M3', 'M4'], CFG.fractions_s23, perms, CFG.n_sets)
    print("S2 (A unrelated to the connectome), R3:")
    ok, rec = True, {}
    for fr in CFG.fractions_s23:
        a = _compare('S2', sc, fr, 'M3', 'M4'); b = _compare('S2', sc, fr, 'M3', 'M2')
        ok &= not supported(a) and not supported(b)
        rec[fr] = {'M3-M4': a, 'M3-M2': b, 'chosen': sc[fr]['_chosen'],
                   'within_bootstrap_error': {k: s['ci'][0] <= 0 <= s['ci'][1] for k, s in (('M3-M4', a), ('M3-M2', b))}}
    print(f"   S2: {'PASS' if ok else 'FAIL'}")
    return ok, rec


def S3(Wt, perms):
    rng = np.random.default_rng(sim_seed(3))
    n = Wt.shape[0]
    pi_true = rng.permutation(n)
    A, Q, r, Sx = make_truth(P.prior_mean('M4', Wt=Wt, perm=pi_true, **TRUE_H), rng)
    flies = simulate_flies(A, Q, r, Sx, rng, CFG.n_flies)
    sc = r3_scores(flies, Wt, ['M0', 'M2', 'M3'], CFG.fractions_s23, perms, CFG.n_sets,
                   extra_wirings={'M4match': P.permute(Wt, pi_true)})
    print("S3 (A follows a relabelled connectome), R3:")
    ok, rec = True, {}
    for fr in CFG.fractions_s23:
        a = _compare('S3', sc, fr, 'M4match', 'M3'); b = _compare('S3', sc, fr, 'M3', 'M2')
        ok &= significant(a) and not supported(b)
        rec[fr] = {'M4match-M3': a, 'M3-M2': b, 'chosen': sc[fr]['_chosen']}
    print(f"   S3: {'PASS' if ok else 'FAIL'}")
    return ok, rec


def main():
    from build_dataset import load
    _, _, S, _ = load('data_processed/fly_ito36.npz')
    Wt = P.wiring(S['Connectivity'].values)
    perms = load_seeds()['shuffles'][:CFG.n_shuffles]
    results, verdict = {}, {}
    for name, fn in (('S0', lambda: S0(Wt)), ('S1', lambda: S1(Wt, perms)),
                     ('S2', lambda: S2(Wt, perms)), ('S3', lambda: S3(Wt, perms))):
        t0 = time.perf_counter()
        verdict[name], results[name] = fn()
        print(f"   [{name}: {time.perf_counter() - t0:.0f} s]\n")
    print("G2:", "PASS" if all(verdict.values()) else "FAIL")
    with open(CFG.out, 'w') as f:
        json.dump({'config': vars(CFG), 'verdict': verdict, 'results': results}, f, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f"results -> {CFG.out}")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        CFG.workers = int(sys.argv[1])
    main()
