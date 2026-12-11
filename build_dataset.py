"""
Connectome-aligned whole-brain imaging data from Turner, Mann and Clandinin (2021) -> data_processed/fly_ito36.npz

Inputs (from the figshare release, in data_raw/):
  ito_responses/ito_<date>_<n>.pkl          per-fly responses: rows = Ito atlas label, columns = frames at 1.2 Hz
  connectome_connectivity/*_computed_*.pkl  36 x 36 hemibrain structural matrices
  ito_68_atlas/Original_Index_panda_full.csv  atlas label -> region name

Processing follows the authors' SC-FC code:
  1. first-order Butterworth high-pass at 0.01 Hz, then drop the first 100 frames
  2. average IB_R and IB_L into one region, since the connectome doesn't split IB by side
  3. trim three recordings with documented artifacts, keeping the pieces as separate segments
  4. order regions like the rows of the structural matrices

The npz holds seg__<fly>__<k> arrays (36 x T_k), the region names and the structural matrices.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import signal

FS, HP_CUTOFF, START = 1.2, 0.01, 100
# frame ranges kept for recordings with artifacts; everything else keeps frames [100:T]
TRIMS = {'2018-10-19_1': [(100, 900), (1100, 2000)],   # single-frame dropouts near frames 1009-1056
         '2017-11-08_1': [(100, 1900), (2000, 4000)],  # baseline step at ~1955
         '2018-10-20_1': [(100, 1000)]}                # signal lost from ~1010 on

INC37 = ['AL_R', 'AOTU_R', 'ATL_R', 'ATL_L', 'AVLP_R', 'BU_R', 'BU_L', 'CAN_R', 'CRE_R', 'CRE_L', 'EB', 'EPA_R', 'FB',
         'GOR_R', 'GOR_L', 'IB_R', 'IB_L', 'ICL_R', 'LAL_R', 'LH_R', 'MB_CA_R', 'MB_ML_R', 'MB_ML_L', 'MB_PED_R',
         'MB_VL_R', 'NO', 'PB', 'PLP_R', 'PVLP_R', 'SCL_R', 'SIP_R', 'SLP_R', 'SMP_R', 'SMP_L', 'SPS_R', 'VES_R', 'WED_R']


def display(n):
    """Ito name -> structural-matrix name, e.g. MB_ML_L -> MBML(L)."""
    return n.replace('_R', '(R)').replace('_L', '(L)').replace('_', '')


def build(ito_dir='data_raw/ito_responses', cc_dir='data_raw/connectome_connectivity',
          csv_path='data_raw/ito_68_atlas/Original_Index_panda_full.csv', out_dir='data_processed'):
    idx = pd.read_csv(csv_path, keep_default_na=False)
    idx.columns = ['name', 'num', 'i0']
    num_of = idx.set_index('name')['num']

    S = {os.path.basename(f).split('_computed')[0]: pd.read_pickle(f)
         for f in sorted(glob.glob(cc_dir + '/*_computed_*.pkl'))}
    names = list(S['Connectivity'].index)
    fmap = {s: [n for n in INC37 if display(n) == s] for s in names}
    fmap['IB'] = ['IB_R', 'IB_L']

    sos = signal.butter(1, HP_CUTOFF, 'hp', fs=FS, output='sos')
    out, meta = {}, {'regions': names, 'fs': FS, 'ib_weights': {'IB_R': 1.0, 'IB_L': 1.0}, 'flies': {}}
    for f in sorted(glob.glob(ito_dir + '/ito_*.pkl')):
        fid = os.path.basename(f)[4:-4]
        df = pd.read_pickle(f)
        rows = [np.stack([df.loc[num_of[n]].values.astype(float) for n in fmap[s]]).sum(0) / len(fmap[s])
                for s in names]
        X = signal.sosfilt(sos, np.vstack(rows), axis=1)     # filter, then trim, as the authors do
        T = X.shape[1]
        segs = TRIMS.get(fid, [(START, T)])
        for k, (a, b) in enumerate(segs):
            out[f'seg__{fid}__{k}'] = X[:, a:b].astype(np.float32)
        meta['flies'][fid] = {'T_raw': T, 'segments': segs, 'n_frames_kept': int(sum(b - a for a, b in segs))}

    out['regions'] = np.array(names)
    for k, m in S.items():
        out['struct__' + k] = m.values.astype(float)
    out['meta_json'] = np.array(json.dumps(meta))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, 'fly_ito36.npz'), **out)


def load(npz_path):
    """-> ({fly: [segments, 36 x T_k]}, region names, {matrix name: DataFrame}, meta)"""
    z = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(z['meta_json']))
    names = list(z['regions'])
    flies = {}
    for k in sorted(z.files):
        if k.startswith('seg__'):
            _, fid, i = k.split('__')
            flies.setdefault(fid, []).append((int(i), z[k]))
    flies = {fid: [a for _, a in sorted(v, key=lambda t: t[0])] for fid, v in flies.items()}
    S = {k[8:]: pd.DataFrame(z[k], index=names, columns=names) for k in z.files if k.startswith('struct__')}
    return flies, names, S, meta


if __name__ == '__main__':
    build()
