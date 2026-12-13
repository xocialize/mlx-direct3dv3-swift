"""Python side of the VRoid garment pilot: turn vroid_garments_blender.py's exports into Direct3D-V3 training samples.

    python garment_samples.py gate-golden GOLDEN_DIR STAGE        rebuild a golden stage's latents from its own mesh
    python garment_samples.py build GARMENTS_DIR [--only NAME]    one sample per garment folder
    python garment_samples.py cutmesh GARMENTS_DIR [--only NAME]  the alpha-cut garment as a triangle mesh (cut.glb)

The target encoding (AB-R-1279 follow-up, fitted on the CUDA goldens): at stage V the grid has V samples per axis at
i / (V - 1) - 0.5 in the unit cube, a token is an 8^3 patch (local index lx * 64 + ly * 8 + lz), and a sample's value
is clamp(K * signed distance in voxels, -1, 1), positive outside. Meshes enter the grid normalised the way upstream
normalises its input (centred, largest extent 1.9) and then halved.

A VRoid garment is an open, single-layer surface whose hems and lace are cut out by the texture's alpha. Its target
is a thin shell around the alpha-kept surface: signed distance = unsigned distance - SHELL_HALF, with SHELL_HALF =
1/512 of the unit cube (2 voxels at 1024, 1 at 512), the thickness the released model gives the dress golden.

cutmesh writes cut.glb per garment: the garment with the texture's alpha cut into the triangles themselves, for tools
that take a mesh rather than surface points (TRELLIS.2's O-Voxel dual grid). A triangle whose alpha samples all pass
is kept, one where none pass is dropped, and a mixed one is split into four (flat, positions and UVs at the edge
midpoints) up to CUT_DEPTH times, then kept by its centre. Coordinates are glTF's (Y up, facing +Z), so importing it
into Blender gives back the garment's Blender world coordinates, which is the frame TRELLIS.2's dump_mesh records.
It also writes cut_bbox.json, the cut mesh's bounding box in Blender world, which vroid_garments_blender.py --views
frames the condition views on.

build writes per garment: sample.safetensors (s512/s1024 coords [N, 4] int32 and x0 [N, 512] float16), points.npy
(the alpha-kept surface in Direct3D-V3's frame), normal.png (camera-space normal map, upstream's colours), shell.glb
(marching cubes of the 512 target, the round-trip check) and sample.json (provenance and every check's numbers).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

K = 0.5                        # latent per voxel of signed distance: the golden rebuild's best at 1024 and 512
SHELL_HALF = 1.0 / 512         # unit-cube half-thickness of a garment shell
PS = 8
LOC = np.stack(np.meshgrid(np.arange(PS), np.arange(PS), np.arange(PS), indexing='ij'), -1).reshape(-1, 3)


# ------------------------------------------------------------------ surface sampling
def lattice_sample(v0, v1, v2, spacing):
    """Points on each triangle on a barycentric lattice no coarser than `spacing`, with each point's triangle index
    and barycentric weights."""
    L = np.maximum.reduce([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1),
                           np.linalg.norm(v0 - v2, axis=1)])
    n = np.maximum(1, np.ceil(L / spacing).astype(np.int64))
    pts, tri, bary = [], [], []
    for nn in np.unique(n):
        idx = np.nonzero(n == nn)[0]
        a, b = np.meshgrid(np.arange(nn + 1), np.arange(nn + 1), indexing='ij')
        keep = a + b <= nn
        w1, w2 = a[keep] / nn, b[keep] / nn
        w = np.stack([1 - w1 - w2, w1, w2], 1)                         # [m, 3]
        p = (w[None, :, 0:1] * v0[idx, None] + w[None, :, 1:2] * v1[idx, None] + w[None, :, 2:3] * v2[idx, None])
        pts.append(p.reshape(-1, 3))
        tri.append(np.repeat(idx, len(w)))
        bary.append(np.tile(w, (len(idx), 1)))
    return np.concatenate(pts), np.concatenate(tri), np.concatenate(bary)


def alpha_kept(g, tri, bary):
    """True where the garment texture's alpha passes the material's cutoff (MASK) at the sampled point."""
    keep = np.ones(len(tri), dtype=bool)
    uv = (g['uv'][tri] * bary[:, :, None]).sum(1)
    mats = {m['slot']: m for m in g['meta']['materials']}
    mat = g['mat'][tri]
    for slot, m in mats.items():
        sel = mat == slot
        a = g.get(f'alpha_{slot}')
        if a is None or m['alpha_mode'] == 'OPAQUE' or not sel.any():
            continue
        h, w = a.shape
        u = np.mod(uv[sel, 0], 1.0)
        v = np.mod(uv[sel, 1], 1.0)
        px = np.clip((u * w).astype(np.int64), 0, w - 1)
        py = np.clip((v * h).astype(np.int64), 0, h - 1)                # rows bottom-up, like Blender's v
        keep[sel] = a[py, px] >= m['cutoff'] * 255
    return keep


def load_garment(path):
    z = np.load(path)
    g = {k: z[k] for k in z.files if k != 'meta'}
    g['meta'] = json.loads(bytes(z['meta']).decode())
    return g


CUT_DEPTH = 3
CUT_SAMPLES = np.array([[1 / 3, 1 / 3, 1 / 3], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8],
                        [0.45, 0.45, 0.1], [0.1, 0.45, 0.45], [0.45, 0.1, 0.45]])


def alpha_at(g, uv, mat):
    """alpha_kept for explicit UVs [m, 2] and material slots [m]."""
    keep = np.ones(len(uv), dtype=bool)
    for m in g['meta']['materials']:
        slot = m['slot']
        a = g.get(f'alpha_{slot}')
        sel = mat == slot
        if a is None or m['alpha_mode'] == 'OPAQUE' or not sel.any():
            continue
        h, w = a.shape
        px = np.clip((np.mod(uv[sel, 0], 1.0) * w).astype(np.int64), 0, w - 1)
        py = np.clip((np.mod(uv[sel, 1], 1.0) * h).astype(np.int64), 0, h - 1)
        keep[sel] = a[py, px] >= m['cutoff'] * 255
    return keep


def cut_mesh(g):
    """Alpha-cut triangles (see the module docstring): positions [K, 3, 3] in Blender world and their count."""
    P = g['verts'][g['tris']].astype(np.float64)
    U = g['uv'].astype(np.float64)
    M = g['mat'].copy()
    out = []
    for depth in range(CUT_DEPTH + 1):
        ns = len(CUT_SAMPLES)
        uv = np.einsum('sk,tkc->tsc', CUT_SAMPLES, U).reshape(-1, 2)
        k = alpha_at(g, uv, np.repeat(M, ns)).reshape(-1, ns)
        if depth == CUT_DEPTH:
            out.append(P[k[:, 0]])
            break
        full, mixed = k.all(1), k.any(1) & ~k.all(1)
        out.append(P[full])
        P, U, M = P[mixed], U[mixed], M[mixed]
        def split(X):
            a, b, c = X[:, 0], X[:, 1], X[:, 2]
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            return np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1),
                                   np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)])
        P, U, M = split(P), split(U), np.concatenate([M] * 4)
    return np.concatenate(out)


def cutmesh(gdir_root, only=None):
    import trimesh
    root = Path(gdir_root)
    for d in sorted(p for p in root.iterdir() if (p / 'garment.npz').exists()):
        if only and d.name != only:
            continue
        g = load_garment(d / 'garment.npz')
        T = cut_mesh(g)
        area = lambda X: 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1).sum()
        full = g['verts'][g['tris']].astype(np.float64)
        m = trimesh.Trimesh(blender_to_yupfront(T.reshape(-1, 3)), np.arange(len(T) * 3).reshape(-1, 3), process=False)
        m.merge_vertices()
        m.export(d / 'cut.glb')
        info = json.loads((d / 'sample.json').read_text()) if (d / 'sample.json').exists() else {}
        flat = T.reshape(-1, 3)
        info['cut_mesh'] = dict(triangles=int(len(m.faces)), vertices=int(len(m.vertices)),
                                kept_area_fraction=float(area(T) / area(full)))
        bbox = dict(lo=flat.min(0).tolist(), hi=flat.max(0).tolist())
        (d / 'cut_bbox.json').write_text(json.dumps(bbox))
        info['cut_mesh']['bbox_blender'] = bbox
        if info.get('name'):
            (d / 'sample.json').write_text(json.dumps(info, indent=1))
        print(f"{d.name}: cut {len(m.faces)} tris, kept area {info['cut_mesh']['kept_area_fraction']:.3f} "
              f"(point kept fraction {info.get('kept_fraction', float('nan')):.3f})", flush=True)


# ------------------------------------------------------------------ frames
def blender_to_yupfront(p):
    """Blender world (Z up, the VRM facing -Y) to the shared yUpFront frame (Y up, facing +Z, +X the subject's left):
    the glTF axis change, (x, y, z) -> (x, z, -y)."""
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


def normaliser(p):
    lo, hi = p.min(0), p.max(0)
    centre, scale = (lo + hi) / 2, 1.9 / float((hi - lo).max())
    return centre, scale


# ------------------------------------------------------------------ targets
def stage_values(points, normals, coords, V, mode):
    """Target latents [N, 512] at token coords [N, 3] from surface points in unit-cube coordinates."""
    vox = (coords[:, None, :] * PS + LOC[None]).reshape(-1, 3)
    X = vox / (V - 1) - 0.5
    tree = cKDTree(points)
    trunc = (1.0 / K) / (V - 1)                                         # beyond this the value is saturated
    bound = trunc + (SHELL_HALF if mode == 'shell' else 0) + 1e-6
    d, i = tree.query(X, distance_upper_bound=bound, workers=-1)
    far = ~np.isfinite(d)
    if mode == 'shell':
        sd = np.where(far, bound, d) - SHELL_HALF
    else:                                                               # closed: sign by the nearest point's normal
        i = np.where(far, 0, i)
        s = np.sign(((X - points[i]) * normals[i]).sum(1))
        s[s == 0] = 1
        sd = np.where(far, bound, d * s)
        if far.any():                                                   # far voxels: sign from an unbounded query
            _, j = tree.query(X[far], workers=-1)
            sd[far] = bound * np.sign(((X[far] - points[j]) * normals[j]).sum(1))
    return np.clip(K * sd * (V - 1), -1, 1).reshape(len(coords), PS ** 3).astype(np.float32)


def _pkey(c, G):
    return (c[:, 0] * G + c[:, 1]) * G + c[:, 2]


def shell_tokens(points, V):
    """Tokens the inference voxelizer would give the shell's own surface, and their target values: every voxel cube
    whose 8 corner samples change sign, then upstream's dilation (patches of i // 8 and min(i + 1, V - 1) // 8 on each
    axis). Candidates are the patches whose centre lies within a patch half-diagonal plus the shell and two voxels of
    the surface."""
    G = V // PS
    q = (points + 0.5) * (V - 1)
    pc = np.unique(_pkey(np.clip(np.floor(q / PS).astype(np.int64), 0, G - 1), G))
    ring = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(-1, 3)
    base = np.stack([pc // (G * G), (pc // G) % G, pc % G], 1)
    nb = (base[:, None, :] + ring[None]).reshape(-1, 3)
    nb = nb[np.all((nb >= 0) & (nb < G), 1)]
    cand = np.unique(_pkey(nb, G))
    cand = np.stack([cand // (G * G), (cand // G) % G, cand % G], 1)
    centre = ((cand + 0.5) * PS - 0.5) / (V - 1) - 0.5
    reach = (PS * 3 ** 0.5 / 2 + 2) / (V - 1) + SHELL_HALF
    d, _ = cKDTree(points).query(centre, distance_upper_bound=reach, workers=-1)
    cand = cand[np.isfinite(d)]
    vals = stage_values(points, None, cand, V, 'shell')                 # [C, 512]
    vox = (cand[:, None, :] * PS + LOC[None]).reshape(-1, 3)
    v = vals.reshape(-1)
    key = (vox[:, 0] * V + vox[:, 1]) * V + vox[:, 2]
    order = np.argsort(key)
    ks, vs = key[order], v[order]
    lo, hi = v.copy(), v.copy()
    for o in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
        nbv = vox + o
        ok = np.all(nbv < V, 1)
        nk = (nbv[:, 0] * V + nbv[:, 1]) * V + nbv[:, 2]
        pos = np.clip(np.searchsorted(ks, nk), 0, len(ks) - 1)
        found = ok & (ks[pos] == nk)
        nv = np.where(found, vs[pos], 1.0)                              # a missing corner is outside
        lo, hi = np.minimum(lo, nv), np.maximum(hi, nv)
    occ = vox[(lo <= 0) & (hi >= 0)]
    keys = [_pkey(np.minimum(occ + off, V - 1) // PS, G)
            for off in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]]
    tk = np.unique(np.concatenate(keys))
    ck = _pkey(cand, G)
    corder = np.argsort(ck)
    pos = np.clip(np.searchsorted(ck[corder], tk), 0, len(ck) - 1)
    hit = ck[corder][pos] == tk
    tok = np.stack([tk // (G * G), (tk // G) % G, tk % G], 1)
    x0 = np.empty((len(tok), PS ** 3), dtype=np.float32)
    x0[hit] = vals[corder[pos[hit]]]
    if (~hit).any():
        x0[~hit] = stage_values(points, None, tok[~hit], V, 'shell')
    return tok, x0, int((~hit).sum())


def marching_cubes(coords, vals, V, level=0.0):
    """Dense marching cubes over the tokens' bounding box (outside the tokens is +1)."""
    from skimage.measure import marching_cubes as mc
    lo = coords.min(0) * PS
    hi = (coords.max(0) + 1) * PS
    vol = np.ones(tuple(hi - lo), dtype=np.float32)
    vox = (coords[:, None, :] * PS + LOC[None]).reshape(-1, 3) - lo
    vol[vox[:, 0], vox[:, 1], vox[:, 2]] = vals.reshape(-1)
    v, f, _, _ = mc(vol, level)
    return (v + lo) / (V - 1) - 0.5, f


def fscore(a, b, tau):
    da, _ = cKDTree(b).query(a, workers=-1)
    db, _ = cKDTree(a).query(b, workers=-1)
    p, r = float((da < tau).mean()), float((db < tau).mean())
    return dict(precision=p, recall=r, f=2 * p * r / max(p + r, 1e-12))


# ------------------------------------------------------------------ checks against the render
def project(points_bl, cam):
    M = np.array(cam['matrix_world'])
    R, t = M[:3, :3], M[:3, 3]
    q = (points_bl - t) @ R                                             # camera coordinates, looking down -Z
    res, lens, sw = cam['res'], cam['lens'], cam['sensor_width']
    sx, sy = cam['shift']
    f = lens / sw                                                       # square frame: focal length in frame widths
    u = (q[:, 0] / -q[:, 2] * f - sx + 0.5) * res                    # shift moves the frame, not the image
    v = (0.5 - (q[:, 1] / -q[:, 2] * f - sy)) * res
    return u, v, -q[:, 2]


def silhouette_check(points_bl, cam, alpha):
    """Kept points projected through the render camera must land on the render's foreground (precision), and the
    foreground must be covered by them (recall, after a one-pixel dilation of the splats)."""
    from scipy.ndimage import binary_dilation
    u, v, _ = project(points_bl, cam)
    res = cam['res']
    iu, iv = np.clip(u.astype(np.int64), 0, res - 1), np.clip(v.astype(np.int64), 0, res - 1)
    fg = alpha > 127
    precision = float(fg[iv, iu].mean())
    splat = np.zeros_like(fg)
    splat[iv, iu] = True
    splat = binary_dilation(splat, iterations=1)
    recall = float(splat[fg].mean())
    return dict(precision=precision, recall=recall, iou=float((splat & fg).sum() / (splat | fg).sum()))


def normal_map(exr_path, alpha, cam):
    """Camera-space normal map from the render's world-space Normal pass: x right -> red, y up -> green, z toward the
    viewer -> blue, (n + 1) / 2; back faces seen through openings flipped toward the camera; outside the alpha mask
    left transparent."""
    import OpenEXR
    with OpenEXR.File(str(exr_path)) as f:
        part = next(pt for pt in f.parts if pt.name().lower().endswith('normal'))
        ch = {k.split('.')[-1]: v.pixels for k, v in part.channels.items()}
        n = np.stack([ch['X'], ch['Y'], ch['Z']], -1).astype(np.float32)
    n = n[..., :3]
    R = np.array(cam['matrix_world'])[:3, :3]
    nc = n @ R                                                          # world -> camera (columns are camera axes)
    nc[nc[..., 2] < 0] *= -1
    nc /= np.maximum(np.linalg.norm(nc, axis=-1, keepdims=True), 1e-6)
    rgb = ((nc + 1) * 0.5 * 255 + 0.5).clip(0, 255).astype(np.uint8)
    return np.concatenate([rgb, alpha[..., None]], -1)


# ------------------------------------------------------------------ commands
def gate_golden(gdir, V):
    from safetensors.numpy import load_file
    import trimesh
    coords = load_file(f'{gdir}/s{V}_patches.safetensors')['coords'].astype(np.int64)[:, 1:4]
    lat = load_file(f'{gdir}/s{V}_final.safetensors')['latents'].astype(np.float32).clip(-1, 1)
    mc = load_file(f'{gdir}/s{V}_mc_out.safetensors')
    m = trimesh.Trimesh(mc['vertices'].astype(np.float64), mc['faces'].astype(np.int64), process=False)
    v = m.vertices[m.faces]
    pts, tri, _ = lattice_sample(v[:, 0], v[:, 1], v[:, 2], 0.25 / (V - 1))
    nrm = m.face_normals[tri]
    global K
    out = {}
    for k in (0.48, 0.5, 0.52, 0.55, 0.6):
        K = k
        rec = stage_values(pts, nrm, coords, V, 'closed')
        thr = 0.1 if V == 512 else 0.0
        e = rec - lat
        out[k] = dict(mse=float((e ** 2).mean()), mae=float(np.abs(e).mean()),
                      corr=float(np.corrcoef(rec.reshape(-1), lat.reshape(-1))[0, 1]),
                      sign_agree=float(((rec > thr) == (lat > thr)).mean()),
                      sat_agree=float(((rec >= 0.999) == (lat >= 0.999)).mean()))
        print(f's{V} K {k}: ' + ', '.join(f'{a} {b:.4f}' for a, b in out[k].items()), flush=True)
    return out


def build(gdir_root, only=None, force=False, shard=None):
    from PIL import Image
    import trimesh
    from safetensors.numpy import save_file
    root = Path(gdir_root)
    dirs = sorted(p for p in root.iterdir() if (p / 'garment.npz').exists())
    if shard:
        i, n = map(int, shard.split('/'))
        dirs = dirs[i::n]
    for d in dirs:
        if only and d.name != only:
            continue
        if (d / 'sample.json').exists() and not force:
            continue
        g = load_garment(d / 'garment.npz')
        cam = g['meta']['camera']
        rgba = np.asarray(Image.open(d / 'render.png').convert('RGBA'))
        alpha = rgba[..., 3]
        v = g['verts'][g['tris']]
        # Spacing in Blender metres for the silhouette check, then a finer pass in voxel units for the targets.
        extent = float((g['verts'].max(0) - g['verts'].min(0)).max())
        p_bl, tri, bary = lattice_sample(v[:, 0], v[:, 1], v[:, 2], extent / 1500)
        keep = alpha_kept(g, tri, bary)
        info = dict(name=d.name, triangles=int(len(g['tris'])), materials=g['meta']['materials'],
                    kept_fraction=float(keep.mean()))
        info['silhouette'] = silhouette_check(p_bl[keep], cam, alpha)
        info['silhouette_no_alpha_cut'] = silhouette_check(p_bl, cam, alpha)
        Image.fromarray(normal_map(d / 'render.exr', alpha, cam)).save(d / 'normal.png')
        yf = blender_to_yupfront(p_bl[keep].astype(np.float64))
        centre, scale = normaliser(yf)
        # Surface for the targets: half a voxel at 1024. The shell's surfaces sit 2 voxels off this mid-surface, where
        # a lattice this fine is within 0.02 voxel of the true distance.
        unit_spacing = 0.5 / 1023 / (scale * 0.5)
        p_bl2, tri2, bary2 = lattice_sample(v[:, 0], v[:, 1], v[:, 2], unit_spacing)
        keep2 = alpha_kept(g, tri2, bary2)
        pts = (blender_to_yupfront(p_bl2[keep2].astype(np.float64)) - centre) * scale * 0.5
        np.save(d / 'points.npy', pts.astype(np.float32))
        tensors = {}
        for V in (512, 1024):
            tok, x0, missing = shell_tokens(pts, V)
            tensors[f's{V}_coords'] = np.concatenate([np.zeros((len(tok), 1), np.int64), tok], 1).astype(np.int32)
            tensors[f's{V}_x0'] = x0.astype(np.float16)
            info[f's{V}'] = dict(tokens=int(len(tok)), tokens_outside_candidates=int(missing),
                                 inside=float((x0 < 0).mean()), saturated_out=float((x0 >= 0.999).mean()),
                                 saturated_in=float((x0 <= -0.999).mean()))
            if V == 512:
                mv, mf = marching_cubes(tok, x0, V)
                trimesh.Trimesh(mv, mf, process=False).export(d / 'shell.glb')
                sub = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 400_000), replace=False)]
                ms = trimesh.Trimesh(mv, mf, process=False).sample(400_000)
                # The shell's surfaces sit SHELL_HALF from the mid-surface: compare within that plus one voxel.
                info['s512']['round_trip'] = fscore(ms, sub, SHELL_HALF + 1.0 / 511)
        save_file(tensors, str(d / 'sample.safetensors'))
        info['normaliser'] = dict(centre_yupfront=centre.tolist(), scale=scale, then='times 0.5 into the unit cube')
        (d / 'sample.json').write_text(json.dumps(info, indent=1))
        s = info['silhouette']
        print(f"{d.name}: tris {info['triangles']} kept {info['kept_fraction']:.3f} silhouette P {s['precision']:.4f} "
              f"R {s['recall']:.4f} IoU {s['iou']:.4f} | s512 {info['s512']['tokens']} tok F "
              f"{info['s512']['round_trip']['f']:.4f} | s1024 {info['s1024']['tokens']} tok "
              f"(miss {info['s1024']['tokens_outside_candidates']})", flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gate-golden':
        gate_golden(sys.argv[2], int(sys.argv[3]))
    elif cmd == 'cutmesh':
        cutmesh(sys.argv[2], sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None)
    elif cmd == 'build':
        build(sys.argv[2], sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None,
              force='--force' in sys.argv, shard=sys.argv[sys.argv.index('--shard') + 1] if '--shard' in sys.argv else None)
