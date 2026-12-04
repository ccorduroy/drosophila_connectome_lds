"""Report figures that the talk did not have (spec section 15). Reads committed results only.

  figures/report_F5_learning_curve.png   R2 (H4): one-step R2 against frames of the target fly, and the
                                         paired differences M3 - M0/M2/M4/M5 (Hodges-Lehmann, 95% bootstrap
                                         interval over 20 flies; dashed line = 0.02, the smallest effect of interest)
Sized for a full page width (7.2 in) at print sizes 9/8/7 pt. Colours follow make_talk_figures.py
(validated categorical slots; M5 in dark ink with square markers).

Usage: python make_report_figures.py
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
GRAY, GRAY_L, NAVY = '#8c8c8c', '#bdbdbd', '#16202E'
SESOI = 0.02
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'text.color': TEXT, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.edgecolor': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
                     'axes.titleweight': 'normal', 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'savefig.facecolor': 'white', 'pdf.fonttype': 42})


def f5(r2, out):
    ms = r2['m_values']
    med = lambda k: [np.median(list(r2['scores'][f'{m}|{k}'].values())) for m in ms]
    b3 = [np.median(list(r2['baseline_B3m'][str(m)].values())) for m in ms]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'wspace': 0.38})
    # (a) learning curve
    for k, c, lab in (('M3', BLUE, 'M3 connectome (M2, M4, M5\nwithin 0.001 of it)'), ('M1', GRAY, 'M1 persistence'),
                      ('M0', GRAY_L, 'M0 flat')):
        a.plot(ms, med(k), '-o', color=c, lw=2 if k == 'M3' else 1.5, ms=5, mec='white', mew=1,
               zorder=3 if k == 'M3' else 2, label=lab)
    a.plot(ms, b3, color=TEXT2, lw=1.2, ls=(0, (4, 3)), zorder=1, label='B3 ridge VAR')
    a.set_xscale('log'); a.set_xticks(ms); a.set_xticklabels([str(m) for m in ms]); a.minorticks_off()
    a.set_xlabel('Frames of the target fly used to fit (m)')
    a.set_ylabel('One-step R² on its last 30%')
    a.set_title('A coupling prior helps when data are scarce')
    a.legend(loc='upper left', frameon=False, handlelength=1.8, borderaxespad=0.2)
    a.set_ylim(0.12, 0.385)
    # (b) paired differences
    comps = (('M3-M0', GRAY, 'o', 'vs M0 flat'), ('M3-M2', AQUA, 'o', 'vs M2 uniform'),
             ('M3-M4', ORANGE, 'o', 'vs M4 shuffled'), ('M3-M5', NAVY, 's', 'vs M5 distance'))
    off = np.array([-1.5, -0.5, 0.5, 1.5]) * 0.045
    for (comp, c, mk, lab), o in zip(comps, off):
        xs = [m * 10 ** o for m in ms]
        hl = [r2['tests'][str(m)][comp]['hl'] for m in ms]
        lo = [r2['tests'][str(m)][comp]['ci'][0] for m in ms]
        hi = [r2['tests'][str(m)][comp]['ci'][1] for m in ms]
        b.vlines(xs, lo, hi, color=c, lw=1.4)
        b.plot(xs, hl, mk, color=c, ms=4.5, mec='white', mew=0.8, ls='none', label=lab, zorder=3)
    b.axhline(0, color=TEXT2, lw=0.8)
    b.axhline(SESOI, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
    b.set_xscale('log'); b.set_xticks(ms); b.set_xticklabels([str(m) for m in ms]); b.minorticks_off()
    b.set_xlim(ms[0] / 1.3, ms[-1] * 1.5)
    b.set_xlabel('Frames of the target fly used to fit (m)')
    b.set_ylabel('M3 minus comparator, one-step R²')
    b.set_title('The gain is generic coupling, not wiring')
    b.legend(loc='upper right', frameon=False, handletextpad=0.3, borderaxespad=0.2)
    b.margins(y=0.08)
    fig.savefig(out); plt.close(fig)
    print(f"  {out}")


if __name__ == '__main__':
    with open('results/r2_tierB_v3.json') as f:
        f5(json.load(f), 'figures/report_F5_learning_curve.png')
