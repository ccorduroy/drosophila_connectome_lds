"""
Region centroids and distances for the M5 distance prior -> data_processed/centroids_ito36.npz

A region's centroid is the mean world coordinate of its voxels in the Ito atlas (IB is the union
of IB_R and IB_L). D is the Euclidean distance between centroids; M5 uses exp(-D / median D), so
the unit doesn't matter.
"""
import json

import nibabel as nib
import numpy as np
import pandas as pd

from build_dataset import INC37, display, load
from integrity import sha256

MASK = 'data_raw/ito_68_atlas/vfb_68_2018-11-03_5.nii.gz'
CSV = 'data_raw/ito_68_atlas/Original_Index_panda_full.csv'
NPZ = 'data_processed/fly_ito36.npz'
OUT = 'data_processed/centroids_ito36.npz'


def region_labels(names):
    idx = pd.read_csv(CSV, keep_default_na=False)
    idx.columns = ['name', 'num', 'i0']
    num_of = idx.set_index('name')['num']
    fmap = {s: [n for n in INC37 if display(n) == s] for s in names}
    fmap['IB'] = ['IB_R', 'IB_L']
    return {s: [(n, int(num_of[n])) for n in fmap[s]] for s in names}


def build():
    _, names, _, _ = load(NPZ)
    labels = region_labels(names)
    img = nib.load(MASK)
    m = np.asarray(np.squeeze(img.get_fdata()), 'uint16')
    aff = np.asarray(img.affine, np.float64)
    cent, counts = np.zeros((len(names), 3)), np.zeros(len(names), np.int64)
    for i, s in enumerate(names):
        vox = np.argwhere(np.isin(m, [lab for _, lab in labels[s]]))
        world = vox @ aff[:3, :3].T + aff[:3, 3]
        cent[i] = world.mean(0); counts[i] = len(vox)
    D = np.sqrt(((cent[:, None, :] - cent[None, :, :]) ** 2).sum(-1))
    meta = {'inputs': {p: sha256(p) for p in (MASK, CSV, NPZ)},
            'units': f"affine units (header: {img.header.get_xyzt_units()[0]}); voxel size "
                     f"{[round(float(z), 4) for z in img.header.get_zooms()[:3]]}",
            'recipe': 'centroid = mean world coordinate of all voxels with the region labels (IB = IB_R + IB_L union); '
                      'D = Euclidean distance between centroids'}
    return {'regions': np.array(names), 'labels_json': json.dumps(labels), 'voxel_counts': counts,
            'centroids': cent, 'D': D, 'affine': aff, 'meta_json': json.dumps(meta)}


def load_distances(path=OUT):
    z = np.load(path, allow_pickle=False)
    return np.asarray(z['D'], np.float64), [str(x) for x in z['regions']]


if __name__ == '__main__':
    np.savez_compressed(OUT, **build())
    print(f"written {OUT}")
