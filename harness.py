"""Pieces shared by the R1, R2 and R3 run scripts: the fit cache, the job runner and the coarse grid."""
import itertools
import json
import os
import time
from concurrent.futures import as_completed

import numpy as np

import em
import prior as P
from stats import paired, SESOI_R, SESOI_R2

MODELS = ('M0', 'M1', 'M2', 'M3', 'M4', 'M5')
FRACTIONS = (0.25, 0.5, 0.75)


class Cache:
    """One JSON line per finished fit, so an interrupted run picks up where it stopped."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        self.d = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.d[r['key']] = r

    def add(self, r):
        self.d[r['key']] = r
        with open(self.path, 'a') as f:
            f.write(json.dumps(r) + '\n')

    def params(self, key):
        p = self.d[key]['params']
        return em.Params(np.array(p['A']), np.array(p['Q']), np.array(p['r']), np.array(p['Sigma0']))


def run_jobs(pool, cache, jobs, fn, label):
    todo = [j for j in jobs if j['key'] not in cache.d]
    print(f"  {label}: {len(jobs)} fits, {len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    results = map(fn, todo) if pool is None else (f.result() for f in as_completed([pool.submit(fn, j) for j in todo]))
    for done, r in enumerate(results, start=1):
        cache.add(r)
        if done % max(1, len(todo) // 20) == 0 or done == len(todo):
            el = time.perf_counter() - t0
            print(f"    {done}/{len(todo)} done, {el / 60:.1f} min elapsed, "
                  f"~{el / done * (len(todo) - done) / 60:.0f} min left", flush=True)


# ---- coarse grid for R1 and R2 ----
#
# In R1 and R2 every region is observed while fitting, so a fit depends only on (kappa, A0) and
# configurations that give the same pair can share one fit: kappa = 0 is the flat fit for every
# model, and a_w = 0 turns M3, M4 and M5 into M2. The Q prior only acts on hidden blocks, so it
# isn't used here.

def coarse_configs(model):
    names = P.FREE[model]
    out = []
    for vals in itertools.product(*(P.COARSE_GRID[k] for k in names)):
        h = {'kappa': 0.0, 'd': 0.0, 'a_u': 0.0, 'a_w': 0.0, **{k: float(v) for k, v in zip(names, vals)}}
        if h['d'] + h['a_u'] <= 0.9:
            out.append(h)
    return out


def eff_key(model, h, shuffle=None):
    k, d, au, aw = h['kappa'], h['d'], h['a_u'], h['a_w']
    if k == 0:
        return 'flat'
    if model in ('M0', 'M1', 'M2') or aw == 0:
        return f"U|k{k:g}|d{d:g}|au{au:g}"
    w = {'M3': 'conn', 'M5': 'dist', 'M4': f"shuf{shuffle}"}[model]
    return f"{w}|k{k:g}|d{d:g}|au{au:g}|aw{aw:g}"


class Wirings:
    def __init__(self, Wt, Wd, shuffles):
        self.Wt, self.Wd, self.shuffles = Wt, Wd, dict(shuffles)
        self.n = Wt.shape[0]

    def a0(self, key):
        if key == 'flat':
            return np.zeros((self.n, self.n))
        kind, *parts = key.split('|')
        v = {}
        for p in parts:
            name = p[:2] if p[:2] in ('aw', 'au') else p[0]
            v[name] = float(p[len(name):])
        d, au, aw = v['d'], v['au'], v.get('aw', 0.0)
        if kind == 'U':
            return P.prior_mean('M2', n=self.n, d=d, a_u=au)
        if kind == 'conn':
            return P.prior_mean('M3', Wt=self.Wt, d=d, a_u=au, a_w=aw)
        if kind == 'dist':
            return P.prior_mean('M3', Wt=self.Wd, d=d, a_u=au, a_w=aw)
        return P.prior_mean('M4', Wt=self.Wt, perm=self.shuffles[int(kind[4:])], d=d, a_u=au, a_w=aw)

    @staticmethod
    def kappa(key):
        return 0.0 if key == 'flat' else float(key.split('|')[1][1:])


def model_table(wir, shuffle_ids):
    """{model: [(config, [fit keys])]}, dropping configurations whose A0 has spectral radius >= 0.98."""
    table, dropped = {}, {}
    for m in MODELS:
        table[m], dropped[m] = [], []
        for h in coarse_configs(m):
            keys = [eff_key(m, h, s) for s in shuffle_ids] if m == 'M4' else [eff_key(m, h)]
            if all(P.spectral_radius(wir.a0(k)) < 0.98 for k in keys):
                table[m].append((h, keys))
            else:
                dropped[m].append(h)
    return table, dropped


def compare(a, b, metric):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    s = paired(a[ok], b[ok])
    s['n'] = int(ok.sum())
    sesoi = SESOI_R if metric == 'r' else SESOI_R2
    s['meets_rule'] = bool(s['p'] < 0.05 and s['median'] >= sesoi and s['ci'][0] > 0)
    return s


def fmt(s):
    return (f"median {s['median']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}], p {s['p']:.2g}, n {s['n']}"
            + ('  (meets rule)' if s['meets_rule'] else ''))
