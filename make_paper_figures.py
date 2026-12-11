"""
Figures for the EE 675 paper, drawn only from committed results and the frozen dataset (no fitting).

  figures/paper/fig1_data_design.png            data, R3 design, connectome, structure vs FC
  figures/paper/fig2_simulation_checks.png      gate G2 (S1-S3), protocol v2
  figures/paper/fig3_r3_hidden_r.png            R3 tier B: hidden-region r vs fraction hidden (H1, H2)
  figures/paper/fig4_r3_paired_differences.png  R3 tier B: per-fly and per-hidden-set paired differences
  figures/paper/fig5_protocol_evolution.png     tier A (v1) -> tier A' (v3) -> tier B: why the Q prior was added
  figures/paper/fig7_r1_r2_prediction.png       R1 null and R2 learning curve (H4, H5)
  figures/paper/fig6_per_region.png             per-region reconstruction vs wiring; M3-M4, M3-M5 per region
  figures/paper/figA1_sensitivity.png           filtered, drop-fly and CellCount sensitivity
  figures/paper/figA2_hyperparameters.png       tuned hyperparameters and grid edges

Fig. 7 reads the R3 tier B fit cache results/r3_tierB_v3/fits.jsonl (about 230 MB, not in git).
Sized for a 7.2 in page width at 9/8/7 pt.

Usage: python make_paper_figures.py
"""
import collections
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures' / 'paper'
TEXT, TEXT2 = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
GRAY, GRAY_L, NAVY, PURP = '#8c8c8c', '#bdbdbd', '#16202E', '#7a3db8'
MC = {'M0': GRAY_L, 'M1': GRAY, 'M2': AQUA, 'M3': BLUE, 'M4': ORANGE, 'M5': NAVY}
SESOI = 0.02
FR = ('0.25', '0.5', '0.75')
X = np.array([25, 50, 75])
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'text.color': TEXT, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.edgecolor': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
                     'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'savefig.facecolor': 'white', 'pdf.fonttype': 42})


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def load(p):
    with open(ROOT / p) as f:
        return json.load(f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print('  wrote', OUT / name)


# ---------- shared data ----------
def standardised_flies(npz):
    flies = {}
    for k in npz.files:
        if k.startswith('seg__'):
            _, fid, i = k.split('__')
            flies.setdefault(fid, []).append((int(i), npz[k].astype(float)))
    Z = {}
    for f, v in flies.items():
        segs = [a for _, a in sorted(v)]
        allx = np.hstack(segs)
        mu, sd = allx.mean(1, keepdims=True), allx.std(1, keepdims=True)
        Z[f] = [(s - mu) / sd for s in segs]
    return Z


def med(res, m):
    return np.array([np.median(list(res['score_smooth'][f][m].values())) for f in FR])


def bmed(res, b):
    return np.array([np.median(list(res['baselines_r'][f][b].values())) for f in FR])


# ---------- Figure 1 ----------
def fig1(npz, seeds, Z, W, fc, reg):
    n = len(reg)
    iu = np.triu_indices(n, 1)
    rho = stats.spearmanr(W[iu], fc[iu])[0]
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], height_ratios=[1, 1.25], wspace=0.62, hspace=0.55)
    a = fig.add_subplot(gs[0, 0])
    show = ['AL(R)', 'LH(R)', 'MBCA(R)', 'SMP(R)', 'FB', 'PB']
    seg = Z['2017-10-30_2'][0]
    t0, t1 = 600, 960
    tt = np.arange(t1 - t0) / 1.2
    for i, rn in enumerate(show):
        a.plot(tt, seg[reg.index(rn), t0:t1] * 0.28 - i, color=TEXT, lw=0.6)
        a.text(-4, -i, rn, ha='right', va='center', fontsize=7)
    a.set_yticks([]); a.spines['left'].set_visible(False)
    a.set_xlabel('Time (s)'); a.set_xlim(0, tt[-1])
    a.set_title('Example region-averaged activity (one fly)')
    xb = tt[-1] + 8
    a.plot([xb] * 2, [-5.3, -5.3 + 0.56], color=TEXT, lw=1.2, clip_on=False)
    a.text(xb + 4, -5.3 + 0.28, '2 SD', ha='left', va='center', fontsize=7)
    letter(a, 'a', dx=-0.24)

    b = fig.add_subplot(gs[0, 1])
    hs = seeds['hidden_sets']['50'][0]
    mask = np.ones((20, n)); mask[:, hs] = 0
    b.imshow(mask, cmap=ListedColormap(['white', '#9ec5ef']), aspect='auto', interpolation='nearest')
    for j in hs:
        b.add_patch(Rectangle((j - 0.5, -0.5), 1, 20, fill=False, hatch='////', lw=0, edgecolor=GRAY_L))
    b.set_xlabel('Region (36)'); b.set_ylabel('Fly (20)'); b.set_xticks([]); b.set_yticks([])
    for s in b.spines.values():
        s.set_visible(True); s.set_color(GRAY_L)
    b.set_title('Hidden-region mask, regime R3 (50% hidden)')
    b.text(0.0, -0.12, 'blue = observed, used in fitting\nhatched = never observed; scored (50% shown)',
           transform=b.transAxes, fontsize=7, color=TEXT2, va='top')
    letter(b, 'b', dx=-0.12)

    c = fig.add_subplot(gs[1, 0])
    im = c.imshow(W, cmap='Blues', interpolation='nearest')
    c.set_yticks(range(n)); c.set_yticklabels([r if i % 2 == 0 else '' for i, r in enumerate(reg)], fontsize=7)
    c.set_xticks([])
    ax2 = c.secondary_yaxis('right')
    ax2.set_yticks([i for i in range(n) if i % 2 == 1])
    ax2.set_yticklabels([reg[i] for i in range(n) if i % 2 == 1], fontsize=7)
    c.tick_params(length=1.5); ax2.tick_params(length=1.5)
    for s in c.spines.values():
        s.set_visible(False)
    ax2.spines['right'].set_visible(False)
    cb = fig.colorbar(im, ax=c, orientation='horizontal', fraction=0.045, pad=0.03, aspect=30)
    cb.set_label('log$_{10}$(1 + Connectivity), symmetrised', fontsize=8); cb.ax.tick_params(labelsize=7)
    c.set_title('Symmetrised log Connectivity matrix')
    letter(c, 'c', dx=-0.30)

    d = fig.add_subplot(gs[1, 1])
    d.scatter(W[iu], np.tanh(fc[iu]), s=6, color=BLUE, alpha=0.45, lw=0)
    d.set_xlabel('Structural weight, log$_{10}$(1 + Connectivity)')
    d.set_ylabel('Functional connectivity (mean r)')
    d.set_title('Structural weight vs. functional connectivity')
    d.text(0.03, 0.97, f'Spearman ρ = {rho:.2f}\n630 region pairs, 20 flies', transform=d.transAxes, va='top', fontsize=8)
    d.margins(0.04)
    letter(d, 'd', dx=-0.2)
    save(fig, 'fig1_data_design.png')


# ---------- Figure 2 ----------
def fig2(sim):
    S1 = sim['S1']['R3']
    rows = [('S1', f"M3 − M4, {int(float(f) * 100)}% hidden", S1[f]['M3-M4'], ORANGE) for f in FR]
    rows += [('S1', f"M3 − M2, {int(float(f) * 100)}% hidden", S1[f]['M3-M2'], AQUA) for f in FR]
    rows += [('S2', "M3 − M4, 50% hidden", sim['S2']['0.5']['M3-M4'], ORANGE),
             ('S2', "M3 − M2, 50% hidden", sim['S2']['0.5']['M3-M2'], AQUA),
             ('S3', "matched shuffle − M3, 50%", sim['S3']['0.5']['M4match-M3'], GRAY),
             ('S3', "M3 − M2, 50% hidden", sim['S3']['0.5']['M3-M2'], AQUA)]
    heads = {'S1': 'S1  dynamics aligned with the connectome', 'S2': 'S2  dynamics unrelated to the wiring',
             'S3': 'S3  dynamics built from a permuted wiring'}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y, yt, yl, prev = 0, [], [], None
    for g, lab, s, col in rows:
        if g != prev:
            y -= 0.6 if prev else 0
            ax.text(-0.0135, y, heads[g], fontsize=8, fontweight='bold', va='center', ha='left', zorder=5,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
            y -= 1; prev = g
        ax.plot(s['ci'], [y, y], color=col, lw=2, solid_capstyle='round')
        ax.plot(s['hl'], y, 'o', ms=5, color=col, mec='white', mew=0.8, zorder=3)
        yt.append(y); yl.append(lab); y -= 1
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.axvline(0, color=TEXT2, lw=0.8); ax.axvline(SESOI, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(-0.0135, 0.04); ax.set_ylim(y + 0.4, 1.0)
    ax.text(SESOI + 0.0005, y + 0.6, '0.02 = smallest\neffect of interest', fontsize=7, color=TEXT2, va='bottom')
    ax.set_xlabel('Paired difference in hidden-region r (simulated flies)')
    save(fig, 'fig2_simulation_checks.png')


# ---------- Figure 3 ----------
def fig3(rB):
    q = lambda m, p: np.array([np.percentile(list(rB['score_smooth'][f][m].values()), p) for f in FR])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.45})
    for m in ('M3', 'M1', 'M0'):
        a.plot(X, med(rB, m), '-o', color=MC[m], lw=2 if m == 'M3' else 1.4, ms=5, mec='white', mew=0.8, zorder=3)
    a.fill_between(X, q('M3', 25), q('M3', 75), color=BLUE, alpha=0.15, lw=0)
    a.plot(X, bmed(rB, 'B5'), color=GRAY, lw=1, ls=(0, (1, 2)))
    a.text(25, 0.74, "B5: Gaussian conditioning on other flies'\nhidden regions (reference, not R3-valid)",
           fontsize=7, color=TEXT2, va='bottom')
    a.text(50, med(rB, 'M3')[1] - 0.09, 'M3 connectome (band: IQR over flies)', fontsize=7, va='top', ha='center', color=BLUE)
    a.text(50, 0.05, 'M0 flat, M1 persistence', fontsize=7, color=TEXT2, va='bottom', ha='center')
    a.set_xlim(20, 80); a.set_ylim(-0.08, 0.86); a.set_xticks(X); a.set_xticklabels(['25%', '50%', '75%'])
    a.set_xlabel('Regions hidden in every fly'); a.set_ylabel('Hidden-region r (smoothed)')
    a.set_title('Hidden-region correlation, all models')
    letter(a, 'a', dx=-0.24)
    for m in ('M5', 'M3', 'M2', 'M4'):
        off = {'M5': 0, 'M3': 0, 'M2': -0.8, 'M4': 0.8}[m]
        b.plot(X + off, med(rB, m), '-s' if m == 'M5' else '-o', color=MC[m], lw=1.8 if m in ('M3', 'M5') else 1.3,
               ms=5, mec='white', mew=0.8, zorder=3)
    for bb, ls in (('B6', (0, (5, 2))), ('B8', (0, (1, 2)))):
        b.plot(X, bmed(rB, bb), color=TEXT2, lw=1, ls=ls, zorder=1)
    labs = {'M5': ('M5 distance', 0.554), 'M3': ('M3 connectome', 0.541), 'B6': ('B6 wiring-weighted avg.', 0.530),
            'M2': ('M2 uniform', 0.520), 'M4': ('M4 shuffled', 0.511), 'B8': ('B8 plain avg.', 0.497)}
    for k, (t, yv) in labs.items():
        b.text(78, yv, t, fontsize=7, va='center', color=TEXT2 if k[0] == 'B' else MC[k])
    b.set_xlim(20, 100); b.set_ylim(0.485, 0.625); b.set_xticks(X); b.set_xticklabels(['25%', '50%', '75%'])
    b.set_xlabel('Regions hidden in every fly'); b.set_ylabel('Hidden-region r (smoothed)')
    b.set_title('Coupled priors and baselines (detail)')
    letter(b, 'b', dx=-0.2)
    save(fig, 'fig3_r3_hidden_r.png')


# ---------- Figure 4 ----------
COMPS = [('M3-M4', 'vs M4 shuffled', ORANGE, 'o'), ('M3-M2', 'vs M2 uniform', AQUA, 'o'), ('M3-M5', 'vs M5 distance', NAVY, 's')]
LAB = {'0.25': '25%', '0.5': '50%', '0.75': '75%'}


def fig4(rB, tc):
    r3t = tc[tc.regime == 'R3']
    sl = rB['set_level']
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.5, 1], 'wspace': 0.42})
    rng = np.random.default_rng(0)
    for fi, f in enumerate(FR):
        for ci, (c, lab, col, mk) in enumerate(COMPS):
            xc = fi * 4 + ci
            A_ = rB['score_smooth'][f]; m1, m2 = c.split('-')
            d = np.array([A_[m1][k] - A_[m2][k] for k in A_[m1]])
            row = r3t[(r3t.comparison == c) & (r3t.test.str.endswith(LAB[f]))].iloc[0]
            a.scatter(xc + rng.uniform(-0.18, 0.18, len(d)), d, s=7, color=col, alpha=0.45, lw=0, marker=mk)
            a.plot([xc, xc], [row.ci95_lo, row.ci95_hi], color=TEXT, lw=1.4, zorder=4)
            a.plot(xc, row.hodges_lehmann, mk, color=col, ms=6, mec=TEXT, mew=0.8, zorder=5)
    a.axhline(0, color=TEXT2, lw=0.8); a.axhline(SESOI, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
    a.set_xticks([1, 5, 9]); a.set_xticklabels(['25% hidden', '50% hidden', '75% hidden']); a.tick_params(axis='x', length=0)
    a.set_ylabel('M3 minus comparator, hidden-region r')
    a.set_title('Per-fly paired differences (n = 20 flies)')
    for c, lab, col, mk in COMPS:
        a.scatter([], [], color=col, marker=mk, s=18, label=lab)
    a.legend(loc='upper center', ncol=3, handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0.5, -0.1), fontsize=7)
    a.text(10.75, SESOI + 0.003, '0.02', fontsize=7, color=TEXT2, va='bottom', ha='right')
    a.set_xlim(-0.7, 10.9); a.set_ylim(-0.075, 0.06)
    letter(a, 'a', dx=-0.14)
    for fi, f in enumerate(FR):
        for ci, (c, lab, col, mk) in enumerate(COMPS):
            vals = [sl[f]['per_set'][s][c] for s in sl[f]['per_set']]
            b.scatter(fi * 4 + ci + rng.uniform(-0.15, 0.15, len(vals)), vals, s=10, color=col, marker=mk, lw=0, alpha=0.8)
    b.axhline(0, color=TEXT2, lw=0.8); b.axhline(SESOI, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
    b.set_xticks([1, 5, 9]); b.set_xticklabels(['25%', '50%', '75%']); b.tick_params(axis='x', length=0)
    b.set_xlabel('Regions hidden'); b.set_ylabel('Difference in r, one hidden set')
    b.set_title('Per-hidden-set differences (n = 10 sets)')
    b.set_ylim(-0.075, 0.06); b.set_xlim(-0.7, 10.7)
    letter(b, 'b', dx=-0.26)
    save(fig, 'fig4_r3_paired_differences.png')


# ---------- Figure 5 ----------
def fig5(rA, rA3, rB):
    runs = [('Tier A, protocol v1\n(prior on A only; κ = 0 allowed)', rA), ('Tier A′, protocol v3\n(+ connectome prior on Q)', rA3),
            ('Tier B, protocol v3\n(confirmatory, 10 sets)', rB)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, gridspec_kw={'wspace': 0.12})
    for i, (ax, (t, r)) in enumerate(zip(axes, runs)):
        for m, lab in (('M3', 'M3 connectome'), ('M2', 'M2 uniform'), ('M4', 'M4 shuffled')):
            off = {'M3': 0, 'M2': -1, 'M4': 1}[m]
            ax.plot(X + off, med(r, m), '-o', color=MC[m], lw=1.8 if m == 'M3' else 1.3, ms=5, mec='white', mew=0.8, zorder=3, label=lab)
        ax.plot(X, bmed(r, 'B6'), color=TEXT2, lw=1, ls=(0, (5, 2)), zorder=1, label='B6 wiring-weighted avg.')
        ax.set_title(t, fontsize=8); ax.set_xticks(X); ax.set_xticklabels(['25%', '50%', '75%']); ax.set_xlim(18, 82)
        ax.set_xlabel('Regions hidden')
        letter(ax, 'abc'[i], dx=-0.25 if i == 0 else -0.08)
    axes[0].set_ylabel('Hidden-region r (smoothed)'); axes[0].set_ylim(0.1, 0.68)
    axes[1].legend(loc='lower left', fontsize=7, handlelength=1.6)
    save(fig, 'fig5_protocol_evolution.png')


# ---------- Figure 6 ----------
def fig6(r1, r2):
    T1, nc = r1['scores']['T1'], r1['noise_ceiling']
    fl = sorted(nc); ms = r2['m_values']
    med2 = lambda k: [np.median(list(r2['scores'][f'{m}|{k}'].values())) for m in ms]
    b3 = [np.median(list(r2['baseline_B3m'][str(m)].values())) for m in ms]
    cols = [('B1', 'B1 persist.', GRAY_L), ('B2', 'B2 AR(1)', GRAY_L), ('B3', 'B3 ridge VAR', GRAY),
            ('M0', 'M0 flat', GRAY), ('M3', 'M3 conn.', BLUE), ('M5', 'M5 dist.', NAVY)]
    fig, (a, b, c3) = plt.subplots(1, 3, figsize=(7.2, 3.3), gridspec_kw={'width_ratios': [1, 1.15, 1.15], 'wspace': 0.55})
    rng = np.random.default_rng(1)
    for i, (k, lab, col) in enumerate(cols):
        v = np.array([(r1['baselines_T1'][k] if k[0] == 'B' else T1[k])[f] for f in fl])
        a.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=6, color=col, alpha=0.6, lw=0, marker='s' if k == 'M5' else 'o')
        a.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=TEXT, lw=1.6)
    ncm = np.median(list(nc.values()))
    a.plot([-0.5, len(cols) - 0.5], [ncm] * 2, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    a.text(len(cols) - 0.5, ncm + 0.01, 'noise ceiling (median)', fontsize=7, color=TEXT2, ha='right', va='bottom')
    a.set_xticks(range(len(cols))); a.set_xticklabels([c[1] for c in cols], rotation=45, ha='right', fontsize=7)
    a.set_ylabel('One-step R² (held-out fly)'); a.set_title('R1 one-step R²'); a.set_ylim(-0.38, 0.72)
    letter(a, 'a', dx=-0.42)
    for k, col, lab in (('M3', BLUE, 'M3 connectome'), ('M1', GRAY, 'M1 persistence'), ('M0', GRAY_L, 'M0 flat')):
        b.plot(ms, med2(k), '-o', color=col, lw=1.8 if k == 'M3' else 1.3, ms=4, mec='white', mew=0.8, zorder=3, label=lab)
    b.plot(ms, b3, color=TEXT2, lw=1, ls=(0, (4, 3)), label='B3 ridge VAR')
    b.set_xscale('log'); b.set_xticks(ms); b.set_xticklabels([str(m) for m in ms]); b.minorticks_off()
    b.set_xlabel('Frames used to fit (m)'); b.set_ylabel('One-step R², last 30%'); b.set_title('R2 learning curve')
    b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), fontsize=7, ncol=2, handlelength=1.5, columnspacing=0.8)
    b.text(30, 0.36, 'M2, M4, M5 within\n0.001 of M3', fontsize=7, color=TEXT2, va='top'); b.set_ylim(0.1, 0.37)
    letter(b, 'b', dx=-0.3)
    cmp = (('M3-M0', GRAY, 'o', 'vs M0 flat'), ('M3-M2', AQUA, 'o', 'vs M2 uniform'),
           ('M3-M4', ORANGE, 'o', 'vs M4 shuffled'), ('M3-M5', NAVY, 's', 'vs M5 distance'))
    off = np.array([-1.5, -0.5, 0.5, 1.5]) * 0.045
    for (cc, col, mk, lab), o in zip(cmp, off):
        xs = [m * 10 ** o for m in ms]; t = [r2['tests'][str(m)][cc] for m in ms]
        c3.vlines(xs, [u['ci'][0] for u in t], [u['ci'][1] for u in t], color=col, lw=1.3)
        c3.plot(xs, [u['hl'] for u in t], mk, color=col, ms=4, mec='white', mew=0.6, ls='none', label=lab, zorder=3)
    c3.axhline(0, color=TEXT2, lw=0.8); c3.axhline(0.01, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
    c3.text(ms[-1] * 1.45, 0.0105, '0.01', fontsize=7, color=TEXT2, ha='right', va='bottom')
    c3.set_xscale('log'); c3.set_xticks(ms); c3.set_xticklabels([str(m) for m in ms]); c3.minorticks_off()
    c3.set_xlim(ms[0] / 1.3, ms[-1] * 1.5); c3.set_xlabel('Frames used to fit (m)'); c3.set_ylabel('M3 minus comparator, R²')
    c3.set_title('R2 paired differences')
    c3.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), fontsize=7, ncol=2, handletextpad=0.2, handlelength=1, columnspacing=0.8)
    letter(c3, 'c', dx=-0.32)
    save(fig, 'fig7_r1_r2_prediction.png')


# ---------- Figure 7 (needs the tier B fit cache) ----------
def per_region_table(rB, seeds, cache):
    """Per-region smoothed r of each final R3 tier B fit, matched to the chosen configuration."""
    def same(a, b):
        return all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-12 for k in set(a) | set(b))
    rs3 = seeds['random_search_v3']
    cfgs = {m: [c for c in (rs3['M3'] if m in ('M4', 'M5') else rs3[m])
                if not any(same(c, d) for d in rB['dropped_configs'][m])] for m in rB['n_configs']}
    C = {}
    with open(cache) as f:
        for line in f:
            r = json.loads(line)
            if r['stage'] == 'C':
                C[r['key']] = r['per_fly']
    rows, m4count = [], collections.Counter()
    for dg in rB['diagnostics']:
        f, s, m = dg['frac'], dg['set'], dg['model']
        idx = [i for i, c in enumerate(cfgs[m]) if same(c, dg['config'])][0]
        keys = sorted(k for k in C if k.startswith(f"C|{f}|{s}|{m}|c{idx}|"))
        if m == 'M4':
            j = m4count[(f, s)]; m4count[(f, s)] += 1
            keys = [k for k in keys if k.endswith(f"|s{j}")]
        assert len(keys) == 1, (f, s, m, keys)
        hs = seeds['hidden_sets'][str(int(f * 100))][s]
        for fly, v in C[keys[0]].items():
            for reg_i, rv in zip(hs, v['per_region']):
                rows.append(dict(frac=f, set=s, model=m, fly=fly, region=reg_i, r=rv))
    return pd.DataFrame(rows)


def fig7(pr, seeds, W, fc, reg):
    n = len(reg)
    pr = pr.assign(z=np.arctanh(np.clip(pr.r, -0.999, 0.999)))
    g = pr.groupby(['frac', 'set', 'region', 'fly', 'model']).z.mean().unstack('model').reset_index()
    recs = []
    for (f, s), grp in g.groupby(['frac', 'set']):
        hs = seeds['hidden_sets'][str(int(f * 100))][s]; vis = np.setdiff1d(np.arange(n), hs)
        for ri in hs:
            sub = grp[grp.region == ri]
            recs.append(dict(frac=f, region=ri, zM3=sub.M3.mean(), zM4=sub.M4.mean(), zM5=sub.M5.mean(),
                             w_vis=W[ri, vis].mean(), fc_vis=np.tanh(fc[ri, vis]).max()))
    agg = pd.DataFrame(recs).groupby(['frac', 'region']).mean().reset_index()
    agg['rM3'] = np.tanh(agg.zM3)
    agg['g4'] = agg.rM3 - np.tanh(agg.zM4)
    agg['g5'] = agg.rM3 - np.tanh(agg.zM5)
    left = [i for i, r in enumerate(reg) if '(L)' in r]
    s5 = agg[agg.frac == 0.5].copy(); s5['L'] = s5.region.isin(left)

    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], wspace=0.55, hspace=0.6)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[1, 0]); c3 = fig.add_subplot(gs[:, 1])
    for ax, xcol, ttl in ((a, 'w_vis', 'Reconstruction vs. structural weight'),
                          (b, 'fc_vis', 'Reconstruction vs. strongest visible FC')):
        for L in (False, True):
            d = s5[s5.L == L]
            ax.scatter(d[xcol], d.rM3, s=14, color=PURP if L else BLUE, marker='D' if L else 'o', lw=0, alpha=0.85,
                       label='left-side region' if L else 'right / midline')
        rho = stats.spearmanr(s5[xcol], s5.rM3)[0]
        ax.set_ylabel('M3 hidden-region r'); ax.set_title(ttl); ax.margins(0.05)
        ax.text(0.97, 0.04, f'Spearman ρ = {rho:.2f}\n36 regions', transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
    a.set_xlabel('Mean structural weight to visible regions')
    b.set_xlabel('Strongest FC with a visible region (mean r)')
    a.legend(loc='upper left', fontsize=7, handletextpad=0.2, borderaxespad=0)
    letter(a, 'a', dx=-0.26); letter(b, 'b', dx=-0.26)
    o = s5.sort_values('g5').reset_index(drop=True); yy = np.arange(len(o))
    c3.hlines(yy, np.minimum(o.g4, o.g5), np.maximum(o.g4, o.g5), color=GRAY_L, lw=0.8)
    c3.scatter(o.g4, yy, s=14, color=ORANGE, zorder=3, label='M3 − M4 shuffled')
    c3.scatter(o.g5, yy, s=14, color=NAVY, marker='s', zorder=3, label='M3 − M5 distance')
    c3.axvline(0, color=TEXT2, lw=0.8)
    c3.set_yticks(yy); c3.set_yticklabels([reg[i] for i in o.region], fontsize=7)
    for t, L in zip(c3.get_yticklabels(), o.L):
        if L:
            t.set_color(PURP); t.set_fontweight('bold')
    c3.tick_params(axis='y', length=0); c3.set_ylim(-0.8, len(o) - 0.2)
    c3.set_xticks([-0.08, -0.04, 0, 0.04]); c3.set_xlim(-0.095, 0.07)
    c3.set_xlabel('Difference in hidden-region r'); c3.set_title('Per-region paired differences (50% hidden)')
    c3.legend(loc='upper center', bbox_to_anchor=(0.45, -0.09), fontsize=7, ncol=2, handletextpad=0.2, columnspacing=0.8)
    c3.text(0.45, -0.165, 'bold purple labels = left-side regions', transform=c3.transAxes, ha='center', va='top', fontsize=7, color=PURP)
    letter(c3, 'c', dx=-0.32, dy=1.01)
    save(fig, 'fig6_per_region.png')
    return agg


# ---------- Appendix A1 ----------
def figA1(tc, fvs, dfl, ccs):
    subs = list(dfl.subset.unique())
    fl = {0.25: '25%', 0.5: '50%', 0.75: '75%'}

    def prim(f, c):
        r = tc[(tc.regime == 'R3') & (tc.comparison == c) & (tc.test.str.endswith(fl[f]))].iloc[0]
        return r.hodges_lehmann, r.ci95_lo, r.ci95_hi

    def filt(f, c):
        r = fvs[(fvs.regime == 'R3') & (fvs.fraction_hidden == f) & (fvs.model_or_comparison == c) & (fvs.row == 'filtered')].iloc[0]
        return r.filtered_or_hl, r.median_smooth_minus_filt_or_ci_lo, r.min_smooth_minus_filt_or_ci_hi

    def drop(f, c, sub):
        r = dfl[(dfl.regime == 'R3') & (dfl.subset == sub) & (dfl.comparison == c) & (dfl.test.str.endswith(fl[f]))].iloc[0]
        return r.hodges_lehmann, r.ci95_lo, r.ci95_hi

    def cc(f, c):
        cm = {'M3-M4': 'M3cc-M4cc', 'M3-M2': 'M3cc-M2', 'M3-M5': 'M3cc-M5'}[c]
        r = ccs[(ccs.fraction_hidden_or_test.astype(str) == str(f)) & (ccs.comparison == cm)].iloc[0]
        return r.hodges_lehmann, r.ci95_lo, r.ci95_hi

    analyses = [('Primary (smoothed)', prim), ('Filtered (causal)', filt),
                ('Drop 2017-10-26_1', lambda f, c: drop(f, c, subs[1])),
                ('Drop 4 flies', lambda f, c: drop(f, c, subs[2])), ('CellCount matrix', cc)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True, gridspec_kw={'wspace': 0.12})
    for k, (ax, f) in enumerate(zip(axes, [0.25, 0.5, 0.75])):
        y, yt, yl = 0, [], []
        for c, lab, col, mk in COMPS:
            for an, fn in analyses:
                hl, lo, hi = fn(f, c)
                ax.plot([lo, hi], [y, y], color=col, lw=1.5)
                ax.plot(hl, y, mk, color=col, ms=4.5, mec='white', mew=0.6, zorder=3)
                yt.append(y); yl.append(an); y -= 1
            y -= 0.8
        ax.axvline(0, color=TEXT2, lw=0.8); ax.axvline(SESOI, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
        ax.set_title(f'{int(f * 100)}% hidden', loc='center'); ax.set_xlim(-0.032, 0.045); ax.set_xticks([-0.02, 0, 0.02, 0.04])
        ax.set_xlabel('Δ hidden-region r'); ax.tick_params(axis='y', length=0)
        if k:
            ax.spines['left'].set_visible(False)
        letter(ax, 'abc'[k], dx=-0.62 if k == 0 else -0.04)
    axes[0].set_yticks(yt); axes[0].set_yticklabels(yl, fontsize=7); axes[0].spines['left'].set_visible(False)
    for c, lab, col, mk in COMPS:
        axes[2].plot([], [], mk, color=col, label='M3 ' + lab.replace('vs', '−'), ms=4.5)
    axes[2].legend(loc='upper center', bbox_to_anchor=(-0.6, -0.17), ncol=3, fontsize=7)
    save(fig, 'figA1_sensitivity.png')


# ---------- Appendix A2 ----------
def figA2(rB):
    sel = pd.DataFrame([dict(model=k.split('|')[2], **v) for k, v in rB['chosen'].items()])
    models = ['M1', 'M2', 'M3', 'M4', 'M5']
    grids = {'kappa': [0.01, 0.1, 1.0, 10.0], 'd': [0, 0.25, 0.5, 0.75, 0.9], 'a_u': [0, 0.25, 0.5, 0.75], 'a_w': [0, 0.5, 1, 2, 4]}
    free = {'kappa': models, 'd': models, 'a_u': ['M2', 'M3', 'M4', 'M5'], 'a_w': ['M3', 'M4', 'M5']}
    names = {'kappa': 'κ (strength)', 'd': 'd (persistence)', 'a_u': 'a$_u$ (uniform)', 'a_w': 'a$_w$ (wiring)'}
    edge = {'kappa': 3, 'd': 4, 'a_u': 3, 'a_w': 4}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw={'width_ratios': [4, 5, 4, 5], 'wspace': 0.25})
    for i, (ax, (hp, gv)) in enumerate(zip(axes, grids.items())):
        M = np.full((len(models), len(gv)), np.nan)
        for r_, m in enumerate(models):
            if m in free[hp]:
                vc = sel[sel.model == m][hp].round(4).value_counts()
                M[r_] = [vc.get(round(v, 4), 0) for v in gv]
        ax.imshow(M, cmap='Blues', vmin=0, vmax=30, aspect='auto')
        for r_ in range(len(models)):
            for c_ in range(len(gv)):
                if np.isnan(M[r_, c_]):
                    ax.text(c_, r_, '–', ha='center', va='center', fontsize=7, color=GRAY_L)
                else:
                    v = int(M[r_, c_])
                    ax.text(c_, r_, str(v), ha='center', va='center', fontsize=7, color='white' if v > 17 else TEXT)
        ax.set_xticks(range(len(gv))); ax.set_xticklabels([f'{v:g}' for v in gv], fontsize=7)
        ax.set_yticks(range(len(models))); ax.set_yticklabels(models if i == 0 else [], fontsize=7)
        ax.set_title(names[hp], fontsize=8, loc='center')
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.add_patch(Rectangle((edge[hp] - 0.5, -0.5), 1, len(models), fill=False, ec=TEXT2, lw=0.8, ls=(0, (2, 2))))
        letter(ax, 'abcd'[i], dx=-0.3 if i == 0 else -0.12, dy=1.06)
    save(fig, 'figA2_hyperparameters.png')


if __name__ == '__main__':
    os.chdir(ROOT)
    npz = np.load('data_processed/fly_ito36.npz', allow_pickle=False)
    seeds = load('seeds.json')
    reg = [str(r) for r in npz['regions']]
    S = npz['struct__Connectivity']
    W = np.log10(1 + 0.5 * (S + S.T)); np.fill_diagonal(W, 0)
    Z = standardised_flies(npz)
    fc = np.mean([np.arctanh(np.clip(np.corrcoef(np.hstack(Z[f])), -0.999, 0.999)) for f in Z], 0)
    rB = load('results/r3_tierB_v3.json')
    tc = pd.read_csv('results/report/tests.csv')
    fig1(npz, seeds, Z, W, fc, reg)
    fig2(load('results/simulations_v2.json')['results'])
    fig3(rB)
    fig4(rB, tc)
    fig5(load('results/r3_tierA.json'), load('results/r3_tierA_v3.json'), rB)
    fig6(load('results/r1_tierB_v3.json'), load('results/r2_tierB_v3.json'))
    cache = Path('results/r3_tierB_v3/fits.jsonl')
    if cache.exists():
        pr = per_region_table(rB, seeds, cache)
        agg = fig7(pr, seeds, W, fc, reg)
        agg.to_csv('results/report/r3_per_region.csv', index=False)
        print('  wrote results/report/r3_per_region.csv')
    else:
        print('  skipped fig7: results/r3_tierB_v3/fits.jsonl not found')
    figA1(tc, pd.read_csv('results/report/filtered_vs_smoothed.csv'), pd.read_csv('results/report/dropfly.csv'),
          pd.read_csv('results/report/cellcount.csv'))
    figA2(rB)
