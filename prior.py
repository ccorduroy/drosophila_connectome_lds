"""
Prior means for A.

From a structural matrix S (36 x 36, region order of fly_ito36.npz):
    W~ = row-normalised log10(1 + (S + S^T)/2), zero diagonal
    U  = (11^T - I) / (n - 1)
    A0 = d I + a_u U + a_w (W~ - U)

    M0 flat        0
    M1 persistence d I
    M2 uniform     d I + a_u U
    M3 connectome  d I + a_u U + a_w (W~ - U)
    M4 shuffled    M3 with W~ relabelled on rows and columns (permutations from seeds.json)
    M5 distance    M3 with W~ built from exp(-D / l), D = centroid distances, l = their median
"""
import numpy as np

MODELS = ('M0', 'M1', 'M2', 'M3', 'M4', 'M5')
FREE = {'M0': ('kappa',), 'M1': ('kappa', 'd'), 'M2': ('kappa', 'd', 'a_u'),
        'M3': ('kappa', 'd', 'a_u', 'a_w'), 'M4': ('kappa', 'd', 'a_u', 'a_w'),
        'M5': ('kappa', 'd', 'a_u', 'a_w')}
COARSE_GRID = {'kappa': (0.0, 0.01, 1.0), 'd': (0.0, 0.5), 'a_u': (0.0, 0.25), 'a_w': (0.0, 1.0)}   # R1, R2


def _row_normalise(W):
    W = np.array(W, dtype=np.float64)
    np.fill_diagonal(W, 0.0)
    return W / W.sum(1)[:, None]


def wiring(S):
    S = np.asarray(S, np.float64)
    return _row_normalise(np.log10(1.0 + 0.5 * (S + S.T)))


def distance_wiring(D):
    D = np.asarray(D, np.float64)
    return _row_normalise(np.exp(-D / np.median(D[~np.eye(len(D), dtype=bool)])))


def uniform(n):
    return (np.ones((n, n)) - np.eye(n)) / (n - 1)


def permute(Wt, perm):
    p = np.asarray(perm)
    return Wt[np.ix_(p, p)]


def prior_mean(model, n=None, Wt=None, d=0.0, a_u=0.0, a_w=0.0, perm=None):
    n = Wt.shape[0] if n is None else n
    I = np.eye(n)
    if model == 'M0':
        return np.zeros((n, n))
    if model == 'M1':
        return d * I
    U = uniform(n)
    if model == 'M2':
        return d * I + a_u * U
    if model == 'M4':
        Wt = permute(Wt, perm)
    return d * I + a_u * U + a_w * (Wt - U)


def spectral_radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def q_target(base, vis, W=None, structured_frac=0.5, floor=1e-6):
    """Prior mean for Q (and Sigma0) when some regions are hidden.

    The visible block is copied from `base` (the M0 fit, which never saw hidden data). With
    G = W[hidden, visible] row-normalised, the hidden blocks are Q_hv = g G Q_vv and
    Q_hh = g^2 G Q_vv G^T + (1 - f) qbar I, where qbar is the mean visible variance and g makes
    the structured part carry a fraction f of it. W = None leaves hidden regions decoupled.
    """
    base = 0.5 * (np.asarray(base, np.float64) + np.asarray(base, np.float64).T)
    vis = np.asarray(vis, bool)
    v, h = np.flatnonzero(vis), np.flatnonzero(~vis)
    T = base.copy()
    if h.size == 0:
        return T
    Bvv = base[np.ix_(v, v)]
    qbar = float(np.mean(np.diag(Bvv)))
    T[h, :] = 0.0; T[:, h] = 0.0
    if W is None:
        T[np.ix_(h, h)] = qbar * np.eye(len(h))
    else:
        G = np.asarray(W, np.float64)[np.ix_(h, v)]
        G = G / G.sum(1, keepdims=True)
        C = G @ Bvv @ G.T
        g = np.sqrt(structured_frac * qbar / np.mean(np.diag(C)))
        T[np.ix_(h, v)] = g * G @ Bvv
        T[np.ix_(v, h)] = T[np.ix_(h, v)].T
        T[np.ix_(h, h)] = g * g * C + (1.0 - structured_frac) * qbar * np.eye(len(h))
    w, V = np.linalg.eigh(0.5 * (T + T.T))
    return (V * np.maximum(w, floor)) @ V.T


def wiring_for(model, Wt=None, perm=None, Wdist=None, n=None):
    """The wiring a model's Q target uses (None = hidden regions decoupled)."""
    if model in ('M0', 'M1'):
        return None
    if model == 'M2':
        return uniform(n if n is not None else Wt.shape[0])
    if model == 'M3':
        return Wt
    if model == 'M4':
        return permute(Wt, perm)
    return Wdist
