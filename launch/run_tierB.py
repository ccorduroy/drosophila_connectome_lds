"""Tier B on this PC, in order: R3 (primary, confirmatory), then R1, then R2. Each step logs to
results/logs/; a failed step is recorded in results/logs/tierB_status.txt and the next one still runs.
Each harness checkpoints, so rerunning this launcher resumes where it stopped."""
import os, subprocess, sys, time
REPO = r'A:\caitswork\drosophila_connectome_lds'
PY = os.path.join(REPO, '.venv', 'Scripts', 'python.exe')
W = sys.argv[1] if len(sys.argv) > 1 else '6'
os.chdir(REPO); os.makedirs(r'results\logs', exist_ok=True)
NPZ = ['--npz', 'data_processed/fly_ito36.npz']
steps = [
    ('R3', ['run_r3.py', *NPZ, '--tier', 'B', '--protocol', 'v3',
            '--reuse_from', 'A,v3,results/r3_tierA_v3/fits.jsonl', '--workers', W], r'results\logs\r3_tierB_v3.log'),
    ('R1', ['run_r1_prod.py', *NPZ, '--protocol', 'v3', '--workers', W], r'results\logs\r1_tierB_v3.log'),
    ('R2', ['run_r2.py', *NPZ, '--protocol', 'v3', '--workers', W], r'results\logs\r2_tierB_v3.log'),
]
for name, args, log in steps:
    t = time.time()
    with open(log, 'a', encoding='utf-8') as f:
        f.write(f"\nstarted {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(args)}\n"); f.flush()
        rc = subprocess.call([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\nexit {rc} after {(time.time() - t) / 3600:.2f} h at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    with open(r'results\logs\tierB_status.txt', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name} exit {rc} after {(time.time() - t) / 3600:.2f} h ({log})\n")
