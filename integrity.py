"""
Seeds, run settings and frozen-file hashes.

seeds.json holds every random draw of the protocol (hidden sets, validation folds, shuffles,
tuning configurations). It was written once from the rules below, and `python integrity.py`
checks that it still matches them and that every file in hashes.sha256 is unchanged.
"""
import hashlib
import itertools
import json
import os

import numpy as np

SEED = 675
N = 36

# Settings of the reported (tier B, protocol v3) runs
SETTINGS = {'hidden_sets': list(range(10)), 'shuffles': list(range(20)),
            'models': ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'],
            'tuning_em_iters': 30, 'final_em_iters_max': 300,
            'kappa_Q': 1.0, 'q_structured_frac': 0.5}

GRID_V1 = {'kappa': (0.0, 0.001, 0.01, 0.1, 1.0), 'd': (0.0, 0.25, 0.5, 0.75),
           'a_u': (0.0, 0.25, 0.5), 'a_w': (0.0, 0.5, 1.0, 2.0)}
GRID_V2 = {**GRID_V1, 'kappa': (0.01, 0.1, 1.0)}
GRID_V3 = {'kappa': (0.01, 0.1, 1.0, 10.0), 'd': (0.0, 0.25, 0.5, 0.75, 0.9),
           'a_u': (0.0, 0.25, 0.5, 0.75), 'a_w': (0.0, 0.5, 1.0, 2.0, 4.0)}
FREE = {'M1': ('kappa', 'd'), 'M2': ('kappa', 'd', 'a_u'), 'M3': ('kappa', 'd', 'a_u', 'a_w')}


def unit_seed(test_no, case=0):
    return [SEED, 1000 + test_no, case]


def sim_seed(sim_no, replicate=0):
    return [SEED, 100 + sim_no, replicate]


def hidden_sets():
    return {str(int(100 * p)): [sorted(int(i) for i in np.random.default_rng([SEED, int(100 * p), j])
                                       .choice(N, round(p * N), replace=False)) for j in range(10)]
            for p in (0.25, 0.50, 0.75)}


def shuffles():
    return [[int(i) for i in np.random.default_rng([SEED, 9, s]).permutation(N)] for s in range(20)]


def validation_folds(sets):
    """Hidden set j: the visible regions in a seeded random order, split into 3 folds."""
    out = {}
    for key, ss in sets.items():
        out[key] = []
        for j, hs in enumerate(ss):
            visible = np.setdiff1d(np.arange(N), hs)
            order = np.random.default_rng([SEED, 300, int(key), j]).permutation(len(visible))
            out[key].append([sorted(int(i) for i in f) for f in np.array_split(visible[order], 3)])
    return out


def _grid_points(grid, names, keep=lambda v: True):
    pts = []
    for v in itertools.product(*(grid[x] for x in names)):
        d_au = v[names.index('d')] + (v[names.index('a_u')] if 'a_u' in names else 0.0)
        if d_au <= 0.9 and keep(v):
            pts.append(dict(zip(names, v)))
    return pts


def _draw(pts, k, stream, idx):
    pick = np.random.default_rng([SEED, stream, idx]).choice(len(pts), min(k, len(pts)), replace=False)
    return [{x: float(y) for x, y in pts[i].items()} for i in sorted(int(j) for j in pick)]


def search_configs():
    """Tuning configurations: 16 per model from the v2 grid, plus 8 from the points of the
    extended v3 grid that use a new value. M0 tries every kappa of the original grid."""
    out = {'M0': [{'kappa': v} for v in GRID_V1['kappa']]}
    for idx, m in enumerate(('M1', 'M2', 'M3'), start=1):
        names = FREE[m]
        base = _draw(_grid_points(GRID_V2, names), 16, 401, idx)
        new = _grid_points(GRID_V3, names,
                           lambda v: any(val not in GRID_V2[x] for x, val in zip(names, v)))
        out[m] = base + _draw(new, 8, 402, idx)
    return out


def load_seeds(path='seeds.json'):
    with open(path) as f:
        return json.load(f)


def check_seeds(seeds):
    sets = hidden_sets()
    want = {'hidden_sets': sets, 'shuffles': shuffles(), 'validation_folds': validation_folds(sets),
            'random_search_v3': search_configs()}
    bad = [k for k, v in want.items() if seeds[k] != v]
    if bad:
        raise RuntimeError(f"seeds.json does not match the seed rules: {bad}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_hashes(path='hashes.sha256'):
    root = os.path.dirname(os.path.abspath(path))
    bad = []
    with open(path, encoding='ascii') as f:
        for line in f:
            if not line.strip():
                continue
            hx, rel = line.split(None, 1)
            full = os.path.join(root, rel.strip().lstrip('*'))
            if not os.path.exists(full) or sha256(full) != hx.lower():
                bad.append(rel.strip())
    if bad:
        raise RuntimeError("frozen files missing or changed: " + ", ".join(bad))


if __name__ == '__main__':
    check_seeds(load_seeds())
    print('seeds.json OK')
    check_hashes()
    print('hashes.sha256 OK')
