"""Compare the Swift pyfqmr port with the installed pyfqmr wheel on the same mesh and settings as export_mesh.

The arm64 wheel is compiled with FMA contraction, so counts match but faces differ in the order of 1 in 3 rows; the
bit-exact reference is Simplify.h built with -ffp-contract=off (Tools/simplify_harness.cpp).

    python check_simplify.py <source.npz with vertices/faces> <swift_output.glb> <target_faces>
"""
import sys, time
import numpy as np, pyfqmr, trimesh

src = np.load(sys.argv[1]); target = int(sys.argv[3])
s = pyfqmr.Simplify(); s.setMesh(src['vertices'], src['faces'])
t = time.time()
s.simplify_mesh(target_count=target, aggressiveness=5, preserve_border=True, verbose=False)
v, f, _ = s.getMesh()
print(f'pyfqmr: {len(f)} faces, {len(v)} vertices, {time.time() - t:.1f} s')
m = trimesh.load(sys.argv[2], force='mesh', process=False)
sv, sf = np.asarray(m.vertices), np.asarray(m.faces)
print(f'swift : {len(sf)} faces, {len(sv)} vertices')
if sf.shape == f.shape:
    print('faces identical:', bool((sf == f).all()), ' rows differing:', int((sf != f).any(1).sum()))
if sv.shape == v.shape:
    print('vertices max |d| (float32 out):', float(np.abs(sv - v.astype(np.float32)).max()))
