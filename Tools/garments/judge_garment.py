"""Score a refined mesh against a garment sample's true shell.

    python judge_garment.py SAMPLE_DIR MESH.glb [MESH2.glb ...]

The truth is the marching-cubes surface of the sample's 1024 target (a thin shell around the alpha-kept garment,
the same kind of surface the model outputs). Each mesh is aligned to it by bounding box (centre and largest extent)
before scoring, because a refined mesh lives in the coarse mesh's normalisation, not the sample's. Prints precision,
recall and F at two and four voxels of the 1024 grid, and the symmetric Chamfer distance, in the unit cube.

Ground truth here is VRoid geometry (700-1,400 triangles a garment): F measures conformity to that shape, not added
detail. A mesh with more true-looking relief than the truth can score lower.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from safetensors.numpy import load_file
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import garment_samples as gs                                           # noqa: E402


def truth(sample_dir):
    cache = Path(sample_dir) / 'shell1024.npy'
    if cache.exists():
        return np.load(cache)
    s = load_file(str(Path(sample_dir) / 'sample.safetensors'))
    v, f = gs.marching_cubes(s['s1024_coords'][:, 1:].astype(np.int64), s['s1024_x0'].astype(np.float32), 1024)
    pts = trimesh.Trimesh(v, f, process=False).sample(400_000).astype(np.float32)
    np.save(cache, pts)
    return pts


def align(p, ref):
    lo, hi = p.min(0), p.max(0)
    rlo, rhi = ref.min(0), ref.max(0)
    s = float((rhi - rlo).max() / (hi - lo).max())
    return (p - (lo + hi) / 2) * s + (rlo + rhi) / 2


def front_normals(points, normals, lo, hi, res=256):
    """Orthographic front view (yUpFront: x right, y up, the viewer on +z): the nearest surface's normal per pixel,
    turned toward the viewer."""
    ij = ((points[:, :2] - lo) / (hi - lo).max() * (res - 1)).astype(np.int64)
    ok = np.all((ij >= 0) & (ij < res), 1)
    ij, z, n = ij[ok], points[ok, 2], normals[ok]
    key = ij[:, 1] * res + ij[:, 0]
    order = np.lexsort((z, key))                                        # per pixel, nearest (largest z) last
    key, n = key[order], n[order]
    last = np.r_[key[1:] != key[:-1], True]
    img = np.full((res * res, 3), np.nan)
    nn = n[last] * np.where(n[last][:, 2:3] < 0, -1, 1)
    img[key[last]] = nn
    return img


def surface(mesh, n):
    p, fi = trimesh.sample.sample_surface(mesh, n, seed=0)
    return p, mesh.face_normals[fi]


def score(sample_dir, mesh_path):
    ref = truth(sample_dir)
    m = trimesh.load(mesh_path, force='mesh', process=False)
    p = align(m.sample(400_000).astype(np.float64), ref)
    da, _ = cKDTree(ref).query(p, workers=-1)
    db, _ = cKDTree(p).query(ref, workers=-1)
    out = dict(mesh=str(mesh_path), chamfer=float(da.mean() + db.mean()))
    for k in (2, 4):
        tau = k / 1023
        pr, rc = float((da < tau).mean()), float((db < tau).mean())
        out[f'f{k}vox'] = dict(precision=pr, recall=rc, f=2 * pr * rc / max(pr + rc, 1e-12))
    # Front-view normals against the truth's (the surface the image shows).
    s = load_file(str(Path(sample_dir) / 'sample.safetensors'))
    tv, tf = gs.marching_cubes(s['s1024_coords'][:, 1:].astype(np.int64), s['s1024_x0'].astype(np.float32), 1024)
    tp, tn = surface(trimesh.Trimesh(tv, tf, process=False), 1_500_000)
    mp, mn = surface(m, 1_500_000)
    mp = align(mp, ref)
    lo, hi = tp[:, :2].min(0), tp[:, :2].max(0)
    a, b = front_normals(tp, tn, lo, hi), front_normals(mp, mn, lo, hi)
    both = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
    ang = np.degrees(np.arccos(np.clip((a[both] * b[both]).sum(1), -1, 1)))
    out['front_normal_deg'] = dict(median=float(np.median(ang)), mean=float(ang.mean()), pixels=int(both.sum()))
    return out


if __name__ == '__main__':
    for mp in sys.argv[2:]:
        r = score(sys.argv[1], mp)
        print(json.dumps(r))
