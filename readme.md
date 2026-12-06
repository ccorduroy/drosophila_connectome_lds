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

Python 3.11+ with numpy, scipy, pandas, numba, matplotlib (`.venv` on the run PCs). Windows or Linux.

```
python build_dataset.py                 # data_raw/ -> data_processed/fly_ito36.npz (frozen; hashed)
python build_distances.py               # -> data_processed/centroids_ito36.npz (frozen; hashed)
python integrity.py --check             # seeds.json and hashes.sha256 must verify before any run
python test_kalman.py && python test_em.py
python simulate.py --workers 16         # gate G2: simulation checks S0-S3 -> results/simulations_v2.json
python run_r3.py --tier B --protocol v3 --workers 6     # R3 confirmatory (~44 h on 6 workers)
python run_r1_prod.py --protocol v3 --workers 6         # R1 (~12 h); add --by day for the day-out run
python run_r2.py --protocol v3 --workers 6              # R2 (~3 h)
python make_report_tables.py            # CSV tables, sensitivity re-scoring, summary.json (no fitting)
python make_talk_figures.py; python make_report_figures.py
```

Every harness checkpoints to a `fits.jsonl` cache, so rerunning a command resumes it, and `--report_only`
rebuilds a result from its cache. `launch/` keeps the scripts that started each long run (see
`launch/README.md`). The R3 tier B cache (`results/r3_tierB_v3/fits.jsonl`, about 230 MB) and the A4 cache
(`results/r3_tierB_v3_cellcount/fits.jsonl`, 188 MB) are over GitHub's file limit and kept outside git;
everything else is committed.

## Files

| File | What it does |
|---|---|
| `build_dataset.py` | Cleans Turner et al.'s per-fly Ito responses and structural tables into `fly_ito36.npz` |
| `build_distances.py` | Region centroids from the atlas mask; distances for M5 |
| `kalman.py` | Kalman filter and RTS smoother (steady-state, numba), segment restarts, missing entries |
| `em.py` | EM with the matrix-normal A prior and inverse-Wishart Q prior; hidden-region scoring |
| `prior.py` | Prior construction: wiring W~, uniform U, A0, shuffles, distance wiring, grids |
| `integrity.py` | `seeds.json` (hidden sets, folds, shuffles, search configurations, protocol amendments), file hashes |
| `simulate.py` | Gate G2 simulations S0-S3 and the shared paired statistics (Wilcoxon, HL, bootstrap) |
| `run_r3.py` | R3 harness: baselines B4-B8, staged tuning and final fits, primary family; `--matrix`, `--models` for A4 |
| `tierb.py`, `run_r1_prod.py`, `run_r2.py` | R1 and R2 harnesses on the coarse grid |
| `run_r1.py` | Phase 4 (gate G3): first real fits, M0 in R1 |
| `analysis_demo.py` | Pre-registration exploratory checks (SC-FC, ridge VAR); not evidence for any hypothesis |
| `make_report_tables.py` | Report CSVs, filtered-vs-smoothed and drop-fly analyses, `summary.json` |
| `make_talk_figures.py`, `make_report_figures.py` | Figures (talk F2-F4; report F5) |
| `test_kalman.py`, `test_em.py` | Unit tests U1-U9 (spec section 13) |

## Results files

| File | Content |
|---|---|
| `results/simulations_v2.json` | G2 under protocol v2: S0 gauge, S1 planted effect detected, S2 no false positive, S3 matched shuffle |
| `results/r3_tierA_v3.json` | Tier A' (preliminary; the talk numbers) |
| `results/r3_tierB_v3.json` | **R3 tier B, confirmatory**: per-fly smoothed and filtered r, tests, hidden-set summary, diagnostics |
| `results/r1_tierB_v3.json`, `r1_tierB_v3_day.json` | R1 leave-one-fly-out and leave-one-day-out |
| `results/r2_tierB_v3.json` | R2 learning curve |
| `results/r3_tierB_v3_cellcount.json` | A4 sensitivity (CellCount): M3 and M4 refitted; its 188 MB cache is not in git |
| `results/report/*.csv` | One row per fly x model x regime x fraction (or m) x metric; `tests.csv` lists every comparison |
| `results/logs/` | Run logs and `tierB_status.txt` (wall times) |

## For the 10-page report

Page budget from spec section 15, with what each part draws on:

| Part | Pages | Sources |
|---|---|---|
| Abstract, introduction | 1.0 | Headline table above |
| Related work | 0.5 | Turner et al. 2021; hemibrain; one qualitative sentence on Li et al. (spec decision 8) |
| Dataset and connectome | 0.75 | spec section 3; `build_dataset.py`; multiplicity bias and left/right imbalance (section 14) |
| Model, prior and EM | 1.75 | spec sections 4-9; F1 schematic (to draw) |
| Protocol | 1.0 | spec sections 10-11; regimes, hidden sets, nested tuning, Holm family; protocol v2/v3 amendments |
| Results (4 figures, 1 table) | 3.0 | F2 `figures/talk_F2_sim_checks.png`; F3 `talk_F3_hidden_r_tierB.png`; F4 `talk_F4_paired_tierB.png`; F5 `report_F5_learning_curve.png`; table from `results/report/tests.csv` (R1 null as one row) |
| Discussion and limitations | 1.0 | distance beats wiring; H3 sign; remaining grid edges (kappa 10, a_w 4); transductive R3; sensitivity table |
| References | 0.5 | |

Still to do before writing: F1 schematic; re-render F2-F4 at page width (they are slide-sized); the per-region
r versus wiring figure (the R3 tier B cache is now on both PCs, so it can be drawn).

## Data

Turner, M. H., Mann, K., and Clandinin, T. R. (2021). The connectome predicts resting-state functional
connectivity across the Drosophila brain. *Current Biology* 31, 2386-2394. Raw inputs in `data_raw/`
(figshare release and the Ito atlas).
