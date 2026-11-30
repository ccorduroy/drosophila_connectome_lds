"""Tier A-prime rerun under protocol v3 (grid-edge extension); log in results/logs/r3_tierA_v3.log."""
import os, subprocess, sys, time
REPO = r'A:\caitswork\drosophila_connectome_lds'
PY = os.path.join(REPO, '.venv', 'Scripts', 'python.exe')
os.chdir(REPO); os.makedirs(r'results\logs', exist_ok=True)
args = ['run_r3.py', '--npz', 'data_processed/fly_ito36.npz', '--protocol', 'v3', '--reuse_v2', '--workers', sys.argv[1] if len(sys.argv) > 1 else '6']
t = time.time()
with open(r'results\logs\r3_tierA_v3.log', 'w', encoding='utf-8') as f:
    f.write(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(args)}\n"); f.flush()
    rc = subprocess.call([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT)
    f.write(f"\nexit {rc} after {(time.time() - t) / 3600:.2f} h at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
