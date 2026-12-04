# Run launchers

The scripts that started the long runs on the Windows PC (6 workers), kept as the record of how each was
launched. Paths are that PC's (`A:\caitswork\drosophila_connectome_lds`, `.venv`).

| Script | Run | Logs |
|---|---|---|
| `run_gates.py` | G2 rerun under protocol v2, then tier A′ (v2) only if G2 passed | `results/logs/simulate_v2.log`, `r3_tierA_v2.log`, `gates.txt` |
| `run_v3.py` | Tier A′ under protocol v3 (grid-edge extension), reusing identical v2 fits | `results/logs/r3_tierA_v3.log` |
| `run_tierB.py` | Tier B: R3 (v3, reusing identical tier A′ v3 fits), then R1, then R2 | `results/logs/r3_tierB_v3.log`, `r1_tierB_v3.log`, `r2_tierB_v3.log`, `tierB_status.txt` |
| `run_r1_day.py` | R1 sensitivity, leave-one-recording-day-out (second PC, 14 workers) | `results/logs/r1_tierB_v3_day.log` |
| `run_r3_cellcount.py` | A4 sensitivity: R3 tier B with CellCount, M3 and M4 refitted (second PC, 15 workers) | `results/logs/r3_tierB_v3_cellcount.log` |

Each harness checkpoints to its cache, so rerunning a launcher resumes where it stopped. The R3 tier B cache
(`results/r3_tierB_v3/fits.jsonl`, ~230 MB) is not in git: it exceeds GitHub's 100 MB file limit.
