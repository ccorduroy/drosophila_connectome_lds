# Connectome prior for a Drosophila whole-brain LDS (EE 675)

Does the fly connectome help a linear dynamical system (LDS) model whole-brain activity? This repo fits a
36-region LDS to the whole-brain imaging data of Turner, Mann and Clandinin (2021), with a matrix-normal
prior on the dynamics matrix A whose mean is built from the hemibrain connectome, and compares it against
controls that keep the same model but swap the prior. Everything was pre-registered in the protocol spec
(`spec.md`; the live copy is a Claude Doc) before any fit on real data, and every reported number comes
from one frozen run of the committed code.

Branch: `protocol-v2` (the protocol as amended through v3). Report due Thu Dec 10, 2026; 10 pages.

## Headline results

Unit of analysis: the fly (n = 20). Effects are Hodges-Lehmann median paired differences with 95% bootstrap
intervals over flies; "supported" means Holm-corrected p < 0.05 over the 7-test family, median >= 0.02 and
interval above 0. Full tables: `results/report/`.

| Regime | Question | Result |
|---|---|---|
| **R3** unseen regions (primary, tier B) | Can the prior reconstruct regions no fly ever shows the model? | **H1 supported** at 25, 50, 75% hidden (M3 median r 0.600, 0.570, 0.535 vs 0 for M0/M1). **H2 supported at 25% and 50%** (M3 - M4 shuffled +0.029, +0.026; M3 - M2 uniform +0.030, +0.025), **not at 75%** (+0.019, +0.018: below 0.02). **H3 not supported**: the wiring's advantage shrinks with more hidden (-0.011), as simulation S1 predicted (-0.032). |
| R3, secondary | Is it the wiring or just proximity? | **M5 (centroid distance only) beats M3** by 0.019, 0.013, 0.009, in all 10 hidden sets at every fraction. |
| R1 population (leave-one-fly-out) | Does any prior help when 19 full flies pin down A? | **Null, as predicted (H5).** One-step R2 0.350 (M0) vs 0.348 (M1-M5); every M3 comparison within about 0.001. Same with leave-one-recording-day-out. |
| R2 data-limited | Does a prior help with few frames of one fly? | **Coupling helps, wiring does not (H4).** M3 beats M0 by +0.011 to +0.028 at m = 60-250 frames, but M2, M4 and M5 match M3 within about 0.001. |

Sensitivity analyses (spec section 11), none used to choose a headline:

- **Filtered vs smoothed**: the causal filtered estimate gives the same R3 conclusions (M3 - M4 +0.027, +0.025,
  +0.017). `results/report/filtered_vs_smoothed.csv`.
- **Leave-one-recording-day-out** (R1): unchanged; day-cluster intervals within +/-0.0015.
- **Drop-fly** (re-scored, not refitted): dropping 2017-10-26_1, then also the three lowest-R2 flies
  (2017-11-16_1, 2018-10-19_1, 2017-10-30_1), changes no verdict. `results/report/dropfly.csv`.
- **CellCount in place of Connectivity (A4)**: M3 and M4 refitted in R3 (37.4 h). M3 improves slightly
  (+0.006, +0.005, +0.004 over Connectivity), and **H2 then also passes at 75%** (M3 - M4 +0.023, M3 - M2
  +0.021), where it narrowly fails with Connectivity. H1 and H3 verdicts are unchanged, and M5 still beats M3.
  The headline stays the Connectivity result; the 75% H2 verdict depends on the matrix.
  `results/r3_tierB_v3_cellcount.json`, `results/report/cellcount.csv`.
- Cut for time: per-fly noise scale (A1), directed prior (A3), diagonal Q (A2), right-side-only refit (A6),
  FC-ceiling model (M6).

## Models

State = 36 Ito regions; y_t = C x_t + noise, x_{t+1} = A x_t + w. Prior on A: matrix-normal with mean
A0 = d*I + a_u*U + a_w*(W~ - U) and strength kappa; inverse-Wishart prior on Q (protocol v2, kappa_Q = 1).

| Model | Prior mean A0 | Role |
|---|---|---|
| M0 | none (kappa = 0 allowed) | flat |
| M1 | d*I | persistence only |
| M2 | d*I + a_u*U | uniform coupling |
| M3 | d*I + a_u*U + a_w*(W~ - U), W~ = row-normalised log connectome | **connectome** |
| M4 | M3 with regions jointly relabelled (20 shuffles, tier B) | shuffled wiring |
| M5 | as M3 with W~ from exp(-D/l), D = centroid distances | distance only |

Hyperparameters are tuned only on data that never include the scored fly or hidden entries (R3: nested
3-fold hiding of visible regions; random search, up to 24 configurations per variant under protocol v3).

## Reproducing

Python 3.11+ with numpy, scipy, pandas, numba, nibabel and matplotlib.

```
python build_dataset.py        # data_raw/ -> data_processed/fly_ito36.npz
python build_distances.py      # -> data_processed/centroids_ito36.npz
python integrity.py            # seeds.json matches its rules and every file in hashes.sha256 is unchanged
python test_kalman.py
python test_em.py
python simulate.py             # simulation checks S0-S3 -> results/simulations_v2.json
python run_r3.py               # R3 (about 44 h on 6 workers)
python run_r3.py --matrix CellCount
python run_r1.py               # R1 (about 12 h); --by day for the leave-one-day-out run
python run_r2.py               # R2 (about 3 h)
python make_report_tables.py   # results/report/
python make_paper_figures.py   # figures/paper/
```

The run scripts take `--workers N` and save every finished fit to a `fits.jsonl` cache, so a rerun picks
up where it stopped; `--report_only` rebuilds the results file from the cache without fitting. The R3 caches
(`results/r3_tierB_v3/fits.jsonl`, about 230 MB, and `results/r3_tierB_v3_cellcount/fits.jsonl`, 188 MB)
are over GitHub's file limit and kept outside git.

## Files

| File | What it does |
|---|---|
| `build_dataset.py` | Cleans Turner et al.'s per-fly responses and structural matrices into `fly_ito36.npz` |
| `build_distances.py` | Region centroids from the atlas, and the distances M5 uses |
| `kalman.py` | Kalman filter and RTS smoother, with missing entries and a steady-state shortcut |
| `em.py` | EM with the matrix-normal prior on A and the inverse-Wishart prior on Q; scoring |
| `prior.py` | Prior means A0 for M0-M5, and the Q target for hidden regions |
| `integrity.py` | The rules behind `seeds.json`, the settings of the reported runs, and the hash check |
| `stats.py` | Paired Wilcoxon, Hodges-Lehmann, bootstrap intervals, Holm, the decision rule |
| `harness.py` | Fit cache and job runner shared by the run scripts; the coarse grid for R1 and R2 |
| `simulate.py` | Simulation checks S0-S3 |
| `run_r3.py`, `run_r1.py`, `run_r2.py` | The three regimes |
| `make_report_tables.py`, `make_paper_figures.py` | Tables and figures from the results |
| `test_kalman.py`, `test_em.py` | Unit tests |
| `analysis_demo.py` | Exploratory checks done before the protocol was fixed (SC-FC, ridge VAR baselines) |

The `protocol-v2` branch has the code exactly as it ran, including the earlier protocol versions,
smoke-test options and launch scripts.

## Results files

| File | Content |
|---|---|
| `results/simulations_v2.json` | G2 under protocol v2: S0 gauge, S1 planted effect detected, S2 no false positive, S3 matched shuffle |
| `results/r3_tierA.json`, `results/r3_tierA_v3.json` | Preliminary runs (5 hidden sets) before and after the Q prior was added; the talk numbers |
| `results/r3_tierB_v3.json` | **R3 tier B, confirmatory**: per-fly smoothed and filtered r, tests, hidden-set summary, diagnostics |
| `results/r1_tierB_v3.json`, `r1_tierB_v3_day.json` | R1 leave-one-fly-out and leave-one-day-out |
| `results/r2_tierB_v3.json` | R2 learning curve |
| `results/r3_tierB_v3_cellcount.json` | A4 sensitivity (CellCount): M3 and M4 refitted; its 188 MB cache is not in git |
| `results/report/*.csv` | One row per fly x model x regime x fraction (or m) x metric; `tests.csv` lists every comparison |
| `results/logs/` | Run logs and wall times |
| `figures/paper/` | Paper figures (`make_paper_figures.py`) |

## Data

Turner, M. H., Mann, K., and Clandinin, T. R. (2021). The connectome predicts resting-state functional
connectivity across the Drosophila brain. *Current Biology* 31, 2386-2394. Raw inputs in `data_raw/`
(figshare release and the Ito atlas).
