"""Convert the P1 oracle goldens (<run>/golden/*.npz) into safetensors the Swift gate can load.

    python goldens_to_safetensors.py <oracle evidence dir> [run ...]

Writes <run>/golden_st/<name>.safetensors next to each golden dir. Tensor names are the npz keys.
Dtypes are kept (fp16 noise stays fp16); 0-d arrays become shape [1]; empty arrays are skipped.
"""
import os
import sys

import numpy as np
from safetensors.numpy import save_file

root = sys.argv[1]
runs = sys.argv[2:] or sorted(os.listdir(root))
for run in runs:
    src = os.path.join(root, run, 'golden')
    if not os.path.isdir(src):
        continue
    dst = os.path.join(root, run, 'golden_st')
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith('.npz'):
            continue
        out = os.path.join(dst, f[:-4] + '.safetensors')
        if os.path.exists(out):
            continue
        z = np.load(os.path.join(src, f))
        tensors = {}
        for k in z.files:
            a = np.ascontiguousarray(z[k])
            if a.size == 0:
                continue
            tensors[k] = a.reshape(1) if a.ndim == 0 else a
        save_file(tensors, out)
        print(run, f, {k: v.shape for k, v in tensors.items()}, flush=True)
