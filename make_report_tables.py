"""Report tables (spec section 15 deliverables) and two section-11 sensitivity analyses that need no new fits.

Reads only committed result files; fits nothing.
  results/r3_tierB_v3.json   R3 tier B (confirmatory)
  results/r1_tierB_v3.json   R1 leave-one-fly-out        results/r1_tierB_v3_day.json   R1 leave-one-day-out
  results/r2_tierB_v3.json   R2 learning curve
  results/r3_tierB_v3_cellcount.json   A4 (CellCount), used only if present and complete

Writes results/report/:
  r3_scores.csv  r1_scores.csv  r2_scores.csv   one row per fly x model x regime x fraction (or m) x metric
  tests.csv                                     every pre-registered comparison, one row each
  filtered_vs_smoothed.csv                      section 11: filtered and smoothed T2 side by side
  dropfly.csv                                   section 11: drop 2017-10-26_1, then also the 3 lowest-R2 flies
                                                (RE-SCORED from the per-fly scores of the frozen run, not refitted;
                                                in R3 the dropped flies' visible data still informed the joint fit)
  cellcount.csv                                 A4: M3 and M4 refitted with CellCount (if the run is complete)
  summary.json                                  the headline numbers quoted in the README and report

Usage: python make_report_tables.py [--boot 10000]
"""
import argparse, csv, json, os
import numpy as np
from simulate import paired
from run_r3 import tests as r3_tests, FRACTIONS

OUT = 'results/report'
UNTRIMMED = '2017-10-26_1'          # spec section 3: untrimmed steps between frames 1228 and 1787
MODELS = ('M0', 'M1', 'M2', 'M3', 'M4', 'M5')


def load(p):
    with open(p) as f:
        return json.load(f)


def wcsv(name, header, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"  {name}: {len(rows)} rows")


def stat_row(s):
    return [round(s['median'], 6), round(s['hl'], 6), round(s['ci'][0], 6), round(s['ci'][1], 6), s['p']]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--boot', type=int, default=10_000)
    a = ap.parse_args()
    P = lambda x, y: paired(x, y, n_boot=a.boot)
    os.makedirs(OUT, exist_ok=True)
    r3, r1, r1d, r2 = (load(f'results/{n}.json') for n in ('r3_tierB_v3', 'r1_tierB_v3', 'r1_tierB_v3_day', 'r2_tierB_v3'))
    assert all(d['complete'] for d in (r3, r1, r1d, r2)), "a source run is incomplete"
    order = sorted(r3['score_smooth']['0.25']['M3'])
    fr_keys = [str(f) for f in FRACTIONS]
    summary = {'n_flies': len(order)}

    # ---------------- per-fly score tables ----------------
    rows = []
    for fk in fr_keys:
        for est, key in (('smoothed', 'score_smooth'), ('filtered', 'score_filt')):
            for m in MODELS:
                for f in order:
                    rows.append(['R3', fk, m, est, f, r3[key][fk][m][f]])
        for b, v in r3['baselines_r'][fk].items():
            for f in order:
                rows.append(['R3', fk, b, 'baseline', f, v[f]])
    wcsv('r3_scores.csv', ['regime', 'fraction_hidden', 'model', 'estimate', 'fly', 'hidden_region_r'], rows)

    rows = []
    for scheme, d in (('leave-one-fly-out', r1), ('leave-one-day-out', r1d)):
        for metric, per in d['scores'].items():
            for m, v in per.items():
                for f, x in v.items():
                    rows.append([scheme, metric, m, f, x])
        for b, v in d['baselines_T1'].items():
            for f, x in v.items():
                rows.append([scheme, 'T1', b, f, x])
        for fk, bs in d['baselines_T2'].items():
            for b, v in bs.items():
                for f, x in v.items():
                    rows.append([scheme, f'T2_baseline|{fk}', b, f, x])
        for f, x in d['noise_ceiling'].items():
            rows.append([scheme, 'noise_ceiling', '-', f, x])
    wcsv('r1_scores.csv', ['fold_scheme', 'metric', 'model', 'fly', 'value'], rows)

    rows = []
    for k, v in r2['scores'].items():
        mm, m = k.split('|')
        for f, x in v.items():
            rows.append([int(mm), m, f, x])
    for mm, v in r2['baseline_B3m'].items():
        for f, x in v.items():
            rows.append([int(mm), 'B3', f, x])
    wcsv('r2_scores.csv', ['m_transitions', 'model', 'fly', 'one_step_R2'], rows)

    # ---------------- every pre-registered comparison ----------------
    hdr = ['regime', 'analysis', 'test', 'comparison', 'fraction_or_m', 'n_flies', 'median', 'hodges_lehmann',
           'ci95_lo', 'ci95_hi', 'p_raw', 'p_holm', 'verdict']
    rows = []
    for t in r3['tests']:
        if 'parts' not in t:
            continue
        for comp, s in t['parts'].items():
            v = ('supported' if t['supported'] else 'not supported') if 'supported' in t else \
                ('meets rule (uncorrected)' if t.get('meets_rule_uncorrected') else 'secondary')
            rows.append(['R3', 'primary' if 'p_holm' in t else 'secondary', t['test'], comp, '', len(order),
                         *stat_row(s)[:4], t['p_raw'], t.get('p_holm', ''), v])
    for scheme, d in (('R1 leave-one-fly-out', r1), ('R1 leave-one-day-out', r1d)):
        for metric, comps in d['tests'].items():
            for comp, s in comps.items():
                row = [scheme, 'secondary', metric, comp, metric.split('|')[-1] if '|' in metric else '', s['n'],
                       *stat_row(s)[:4], s['p'], '', 'meets rule (uncorrected)' if s['meets_rule'] else 'null']
                if 'cluster' in s:
                    row[-1] += f"; day-cluster CI [{s['cluster']['ci'][0]:+.4f}, {s['cluster']['ci'][1]:+.4f}]" \
                        if isinstance(s['cluster'], dict) and 'ci' in s['cluster'] else ''
                rows.append(row)
    for mm, comps in r2['tests'].items():
        for comp, s in comps.items():
            rows.append(['R2', 'secondary (H4)', 'one-step R2', comp, mm, s['n'], *stat_row(s)[:4], s['p'], '',
                         'meets rule (uncorrected)' if s['meets_rule'] else 'not met'])
    wcsv('tests.csv', hdr, rows)

    # ---------------- filtered vs smoothed (section 11) ----------------
    rows, fs = [], {}
    for fk in fr_keys:
        for m in MODELS:
            sm = np.array([r3['score_smooth'][fk][m][f] for f in order])
            fi = np.array([r3['score_filt'][fk][m][f] for f in order])
            rows.append(['R3', fk, m, 'median over flies', round(float(np.median(sm)), 4), round(float(np.median(fi)), 4),
                         round(float(np.median(sm - fi)), 4), round(float(np.min(sm - fi)), 4)])
        for comp, (x, y) in {'M3-M1': ('M3', 'M1'), 'M3-M2': ('M3', 'M2'), 'M3-M4': ('M3', 'M4'), 'M3-M5': ('M3', 'M5')}.items():
            for est, key in (('smoothed', 'score_smooth'), ('filtered', 'score_filt')):
                s = P(np.array([r3[key][fk][x][f] for f in order]), np.array([r3[key][fk][y][f] for f in order]))
                rows.append(['R3', fk, comp, est, *stat_row(s)[:4]])
                fs[f"{fk}|{comp}|{est}"] = s
    for scheme, d in (('R1 fly-out', r1), ('R1 day-out', r1d)):
        for fk in fr_keys:
            for m in MODELS:
                sm = np.array(list(d['scores'][f'T2_smooth|{fk}'][m].values()))
                fi = np.array([d['scores'][f'T2_filt|{fk}'][m][f] for f in d['scores'][f'T2_smooth|{fk}'][m]])
                rows.append([scheme, fk, m, 'median over flies', round(float(np.median(sm)), 4), round(float(np.median(fi)), 4),
                             round(float(np.median(sm - fi)), 4), round(float(np.min(sm - fi)), 4)])
    wcsv('filtered_vs_smoothed.csv', ['regime', 'fraction_hidden', 'model_or_comparison', 'row',
                                      'smoothed_or_median', 'filtered_or_hl', 'median_smooth_minus_filt_or_ci_lo',
                                      'min_smooth_minus_filt_or_ci_hi'], rows)
    summary['filtered_vs_smoothed'] = {
        k: {'median': round(v['median'], 4), 'ci': [round(v['ci'][0], 4), round(v['ci'][1], 4)], 'p': v['p']}
        for k, v in fs.items()}

    # ---------------- drop-fly re-score (section 11) ----------------
    b3 = r1['baselines_T1']['B3']
    low3 = sorted((f for f in b3 if f != UNTRIMMED), key=lambda f: b3[f])[:3]
    subsets = {'all 20': order, f'drop {UNTRIMMED}': [f for f in order if f != UNTRIMMED],
               f'drop {UNTRIMMED} + 3 lowest B3 R2 ({", ".join(low3)})': [f for f in order if f != UNTRIMMED and f not in low3]}
    summary['dropfly_lowest3'] = {f: round(b3[f], 3) for f in low3}
    rows, dsum = [], {}
    sc = {float(k): v for k, v in r3['score_smooth'].items()}
    for lab, sub in subsets.items():
        dsum[lab] = {}
        for t in r3_tests(sc, sub):
            for comp, s in t['parts'].items():
                v = ('supported' if t['supported'] else 'not supported') if 'supported' in t else 'secondary'
                rows.append(['R3', lab, len(sub), t['test'], comp, *stat_row(s)[:4], t['p_raw'], t.get('p_holm', ''), v])
            dsum[lab][t['test']] = t.get('supported', None)
        for metric in ('T1',):
            for comp in ('M3-M0', 'M3-M2', 'M3-M4', 'M3-M5'):
                x, y = comp.split('-')
                s = P(np.array([r1['scores'][metric][x][f] for f in sub]), np.array([r1['scores'][metric][y][f] for f in sub]))
                rows.append(['R1 fly-out', lab, len(sub), metric, comp, *stat_row(s)[:4], s['p'], '', ''])
        for mm in r2['m_values']:
            ks = [f for f in sub if f in r2['scores'][f'{mm}|M3']]
            for comp in ('M3-M0', 'M3-M2', 'M3-M4', 'M3-M5'):
                x, y = comp.split('-')
                s = P(np.array([r2['scores'][f'{mm}|{x}'][f] for f in ks]), np.array([r2['scores'][f'{mm}|{y}'][f] for f in ks]))
                rows.append(['R2', lab, len(ks), f'm = {mm}', comp, *stat_row(s)[:4], s['p'], '', ''])
    wcsv('dropfly.csv', ['regime', 'subset', 'n_flies', 'test', 'comparison', 'median', 'hodges_lehmann',
                         'ci95_lo', 'ci95_hi', 'p_raw', 'p_holm', 'verdict'], rows)
    summary['dropfly_r3_verdicts'] = dsum

    # ---------------- A4: CellCount (if complete) ----------------
    pc = 'results/r3_tierB_v3_cellcount.json'
    if os.path.exists(pc) and load(pc).get('complete'):
        cc = load(pc); rows = []; csum = {}
        for fk in fr_keys:
            # M0-M2 do not use the structural matrix: their tier B scores are shared with the primary run
            sc2 = {m: r3['score_smooth'][fk][m] for m in ('M0', 'M1', 'M2', 'M5')}
            sc2.update({m: cc['score_smooth'][fk][m] for m in ('M3', 'M4')})
            v = lambda m: np.array([sc2[m][f] for f in order])
            vC = np.array([r3['score_smooth'][fk]['M3'][f] for f in order])
            for comp, (x, y) in {'M3cc-M1': (v('M3'), v('M1')), 'M3cc-M2': (v('M3'), v('M2')),
                                 'M3cc-M4cc': (v('M3'), v('M4')), 'M3cc-M5': (v('M3'), v('M5')),
                                 'M3cc-M3conn': (v('M3'), vC)}.items():
                s = P(x, y); rows.append([fk, comp, *stat_row(s)]); csum[f"{fk}|{comp}"] = s
            rows.append([fk, 'median r M3cc / M4cc', round(float(np.median(v('M3'))), 4), round(float(np.median(v('M4'))), 4), '', '', ''])
        # the pre-registered family recomputed with M3 and M4 from the CellCount run (same rule, Holm over 7)
        scc = {float(fk): {**{m: r3['score_smooth'][fk][m] for m in ('M0', 'M1', 'M2', 'M5')},
                           **{m: cc['score_smooth'][fk][m] for m in ('M3', 'M4')}} for fk in fr_keys}
        fam = {}
        for t in r3_tests(scc, order):
            if 'p_holm' not in t:
                continue
            fam[t['test']] = bool(t['supported'])
            for comp, s_ in t['parts'].items():
                rows.append([t['test'], f'family (CellCount): {comp}', *stat_row(s_)[:4],
                             t['p_holm'], 'supported' if t['supported'] else 'not supported'])
        summary['cellcount_family'] = fam
        gap = lambda fk: np.array([cc['score_smooth'][fk]['M3'][f] - cc['score_smooth'][fk]['M4'][f] for f in order])
        s = P(gap('0.75'), gap('0.25')); rows.append(['75-25', 'H3 quantity (CellCount)', *stat_row(s)]); csum['H3'] = s
        wcsv('cellcount.csv', ['fraction_hidden_or_test', 'comparison', 'median', 'hodges_lehmann', 'ci95_lo', 'ci95_hi',
                               'p (p_holm for family rows)', 'verdict'], rows)
        print('  CellCount family verdicts: ' + '; '.join(f"{k}: {'S' if v else '-'}" for k, v in fam.items()))
        summary['cellcount'] = {k: {'median': round(v['median'], 4), 'ci': [round(v['ci'][0], 4), round(v['ci'][1], 4)],
                                    'p': v['p']} for k, v in csum.items()}
    else:
        print("  cellcount.csv: skipped (A4 run not complete)")

    # ---------------- headline numbers ----------------
    med = lambda d: round(float(np.median(list(d.values()))), 4)
    summary['r3_median_r'] = {fk: {**{m: med(r3['score_smooth'][fk][m]) for m in MODELS},
                                   **{b: med(r3['baselines_r'][fk][b]) for b in r3['baselines_r'][fk]}} for fk in fr_keys}
    summary['r3_tests'] = {t['test']: {c: {'median': round(s['median'], 4), 'ci': [round(s['ci'][0], 4), round(s['ci'][1], 4)]}
                                       for c, s in t['parts'].items()} | {'supported': t.get('supported')}
                           for t in r3['tests'] if 'parts' in t}
    summary['r1_T1_median'] = {m: med(r1['scores']['T1'][m]) for m in MODELS}
    summary['r1_T1_baselines'] = {b: med(v) for b, v in r1['baselines_T1'].items()}
    summary['r2_median'] = {mm: {m: med(r2['scores'][f'{mm}|{m}']) for m in MODELS} | {'B3': med(r2['baseline_B3m'][str(mm)])}
                            for mm in r2['m_values']}
    with open(os.path.join(OUT, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"  summary.json\nlowest-3 B3 flies (excluding {UNTRIMMED}): {summary['dropfly_lowest3']}")
    for lab, v in dsum.items():
        print(f"  R3 verdicts, {lab}: " + "; ".join(f"{k}: {'S' if s else ('-' if s is False else 'sec')}" for k, s in v.items()))


if __name__ == '__main__':
    main()
