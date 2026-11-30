"""Step 5 then step 6: G2 rerun under protocol v2; tier A' only if G2 passes. Logs in results/logs/."""
import json, os, subprocess, sys, time
REPO = r'A:\caitswork\drosophila_connectome_lds'
PY = os.path.join(REPO, '.venv', 'Scripts', 'python.exe')
W = sys.argv[1] if len(sys.argv) > 1 else '6'
os.chdir(REPO); os.makedirs(r'results\logs', exist_ok=True)

def run(args, log):
    t = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        f.write(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(args)}\n"); f.flush()
        rc = subprocess.call([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\nexit {rc} after {(time.time() - t) / 3600:.2f} h at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return rc

rc = run(['simulate.py', '--npz', 'data_processed/fly_ito36.npz', '--workers', W], r'results\logs\simulate_v2.log')
v = json.load(open(r'results\simulations_v2.json'))['verdict'] if rc == 0 else {}
g2 = rc == 0 and all(v.get(k) for k in ('S0', 'S1', 'S2', 'S3'))
with open(r'results\logs\gates.txt', 'w') as f:
    f.write(f"G2 (protocol v2): {'PASS' if g2 else 'FAIL'}  verdict={v}  simulate exit={rc}\n")
if g2:
    rc = run(['run_r3.py', '--npz', 'data_processed/fly_ito36.npz', '--workers', W], r'results\logs\r3_tierA_v2.log')
    with open(r'results\logs\gates.txt', 'a') as f:
        f.write(f"tier A' run_r3 exit={rc}\n")
else:
    with open(r'results\logs\gates.txt', 'a') as f:
        f.write("tier A' not started because G2 did not pass\n")
