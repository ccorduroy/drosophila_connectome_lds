"""R1 sensitivity run (spec section 11): leave-one-recording-day-out, cluster bootstrap over days.
Logs to results/logs/r1_tierB_v3_day.log; status line appended to results/logs/tierB_status.txt.
The harness checkpoints (results/r1_tierB_v3_day/fits.jsonl), so rerunning this resumes."""
import os, subprocess, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO, '.venv', 'Scripts', 'python.exe')
W = sys.argv[1] if len(sys.argv) > 1 else '14'
os.chdir(REPO); os.makedirs(os.path.join('results', 'logs'), exist_ok=True)
args = ['run_r1_prod.py', '--npz', 'data_processed/fly_ito36.npz', '--protocol', 'v3', '--by', 'day', '--workers', W]
log = os.path.join('results', 'logs', 'r1_tierB_v3_day.log')
t = time.time()
with open(log, 'a', encoding='utf-8') as f:
    f.write(f"\nstarted {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(args)}\n"); f.flush()
    rc = subprocess.call([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT)
    f.write(f"\nexit {rc} after {(time.time() - t) / 3600:.2f} h at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
with open(os.path.join('results', 'logs', 'tierB_status.txt'), 'a') as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} R1 day-out exit {rc} after {(time.time() - t) / 3600:.2f} h ({log})\n")
