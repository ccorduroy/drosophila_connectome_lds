"""A4 sensitivity run (spec sections 10-11): R3 tier B, protocol v3, CellCount in place of Connectivity,
refitting only the models whose prior depends on the wiring (M3, and M4 with all 20 shuffles).
M0, M1 and M2 do not use the structural matrix, so their tier B scores are shared with the primary run.
Logs to results/logs/r3_tierB_v3_cellcount.log; status line appended to results/logs/tierB_status.txt.
The harness checkpoints (results/r3_tierB_v3_cellcount/fits.jsonl), so rerunning this resumes."""
import os, subprocess, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO, '.venv', 'Scripts', 'python.exe')
W = sys.argv[1] if len(sys.argv) > 1 else '15'
os.chdir(REPO); os.makedirs(os.path.join('results', 'logs'), exist_ok=True)
args = ['run_r3.py', '--npz', 'data_processed/fly_ito36.npz', '--tier', 'B', '--protocol', 'v3',
        '--matrix', 'CellCount', '--models', 'M3,M4',
        '--cache', 'results/r3_tierB_v3_cellcount/fits.jsonl', '--out', 'results/r3_tierB_v3_cellcount.json',
        '--workers', W]
log = os.path.join('results', 'logs', 'r3_tierB_v3_cellcount.log')
t = time.time()
with open(log, 'a', encoding='utf-8') as f:
    f.write(f"\nstarted {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(args)}\n"); f.flush()
    rc = subprocess.call([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT)
    f.write(f"\nexit {rc} after {(time.time() - t) / 3600:.2f} h at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
with open(os.path.join('results', 'logs', 'tierB_status.txt'), 'a') as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} R3 CellCount (A4) exit {rc} after {(time.time() - t) / 3600:.2f} h ({log})\n")
