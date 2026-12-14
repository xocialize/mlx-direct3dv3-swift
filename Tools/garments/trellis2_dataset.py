"""Garment folders -> TRELLIS.2 data_toolkit layout, ready for the geometry stages and LoRA training.

    python trellis2_dataset.py GARMENTS_DIR OUT_DIR --avatars LIST.json [--holdout 0.12] [--seed 0] [--dup 0.015]
    python trellis2_dataset.py GARMENTS_DIR OUT_DIR --avatars LIST.json --plan PLAN.json

With --plan (garment_census.py plan), the garments, their groups and the split come from the plan, and no
sample.json is needed: the plan was filtered with the census's cheap stand-ins for the pilot filter (silhouette IoU
>= 0.9, and 1024-stage patches >= 3300, which reproduces tokens >= 5000 on the pilot's 94 exactly). GARMENTS_DIR then
needs, per planned garment, the folder name with garment.npz and cond/ (subdivided, framed on the cut box).

GARMENTS_DIR holds the folders vroid_garments_blender.py wrote (with --views 16) and garment_samples.py built.
OUT_DIR gets what TRELLIS.2's data_toolkit would have produced up to its mesh and render stages, so the remaining
stages (dual_grid.py, encode_shape_latent.py, encode_ss_latent.py) run on it unchanged:

    metadata.csv                 sha256, file_identifier, local_path, aesthetic_score, avatar, kind, group, licences
    mesh_dumps/<sha256>.pickle   {'objects': [{'vertices': float32 [N, 3], 'faces': int32 [F, 3]}]}
    mesh_dumps/metadata.csv      sha256, mesh_dumped
    renders_cond/<sha256>/       000.png .. 015.png and transforms.json
    renders_cond/metadata.csv    sha256, cond_rendered
    holdout.txt, holdout_gt/<sha256>.glb, eval_testlist.txt   the held-out split, as jobs/make_holdout.py writes it
    holdout_nearest.csv          each held-out garment's nearest training garment and their Chamfer distance

Which garments: those passing the pilot's filter (AB-R-1280): 1024-stage tokens >= 5000 and silhouette IoU >= 0.9.
The mesh is the alpha-cut garment (garment_samples.cut_mesh) in Blender world coordinates, normalised with the
condition views' scale and offset: the whole garment's largest extent 1, its bounding box centred, as
data_toolkit/blender_script/dump_mesh.py normalises a scene. The cut mesh can be a little smaller than that box;
dual_grid.py normalises again before voxelising. The id is the
SHA-256 of the garment's folder name, not of a file.

The held-out split is by group, so a held-out garment has no near-copy in training. VRoid garments are often the
same template mesh with another texture, so a group joins any two garments whose shapes match: symmetric Chamfer
distance under --dup (default 0.015) between 5,000 surface points each, normalised to a unit bounding box. On the
pilot's 84 that makes 55 groups, the largest a skirt template worn by 15 avatars. Garments of one avatar are not
joined: a top and a skirt are different targets, and joining them chains half the set into one group. Groups are shuffled with --seed and taken whole, as jobs/make_holdout.py does, while each kind
(tops, bottoms, onepiece) stays within --holdout of its own count (default 0.12, at least one), so the held-out set
has skirts and dresses and not only tops. eval_testlist.txt names the first condition view relative to OUT_DIR, as the
community example dataset (suvadityamuk/gso-footwear-trellis2-latents) does.
"""
import csv
import hashlib
import json
import os
import pickle
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
import garment_samples as gs  # noqa: E402

MIN_TOKENS_1024 = 5000
MIN_SILHOUETTE_IOU = 0.9


CARD = """---
license: other
tags:
- trellis2
- 3d
- garments
---

# VRoid garments for TRELLIS.2 geometry training (private)

{n} garments ({kinds}) cut from {avatars} VRoid avatars, laid out as TRELLIS.2's data_toolkit lays out a dataset
after its mesh and render stages, so the remaining stages (dual grids, shape and sparse-structure latents) and LoRA
training run on it unchanged.

**Private storage, not redistribution.** Every avatar's VRoid licence allows modification; the licence fields of
each garment's avatar are columns of `metadata.csv`. Keep this repo private: making it public, or sharing anything
trained on it, needs its own decision.

| path | what |
|---|---|
| `metadata.csv` | sha256 (of the garment's name), file_identifier, avatar, kind, group, licence columns |
| `mesh_dumps/<sha256>.pickle` | the garment with its texture's alpha cut into the triangles, Catmull-Clark level 2, normalised to the unit cube (Z up) |
| `renders_cond/<sha256>/` | 16 views with the garment's own toon materials, cameras sampled as data_toolkit/render_cond.py samples them, `transforms.json` |
| `holdout.txt`, `holdout_gt/`, `eval_testlist.txt`, `holdout_nearest.csv` | {held} held-out garments: whole groups of template near-copies (Chamfer < {dup}), up to {frac:.0%} of each kind, seed {seed}; {groups} groups in all |

Built with `Tools/garments/` in xocialize/mlx-direct3dv3-swift: `vroid_garments_blender.py --subdivide 2 --views 16`,
`garment_samples.py build` and `cutmesh`, then `trellis2_dataset.py`. The garment filter (1024-stage tokens >= 5000,
silhouette IoU >= 0.9) is the pilot's (AB-R-1280).
"""


def sha_of(name):
    return hashlib.sha256(name.encode()).hexdigest()


def passes(info):
    return info['s1024']['tokens'] >= MIN_TOKENS_1024 and info['silhouette']['iou'] >= MIN_SILHOUETTE_IOU


def groups_of(rows, threshold, n=5000):
    """Union-find over shape near-duplicates (see the module docstring)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    pts = []
    for r in rows:
        p = np.load(r['dir'] / 'points.npy')
        p = p[rng.choice(len(p), min(len(p), n), replace=False)]
        lo, hi = p.min(0), p.max(0)
        p = (p - (lo + hi) / 2) / (hi - lo).max()
        pts.append((p, cKDTree(p)))
    parent = list(range(len(rows)))
    D = np.zeros((len(rows), len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            (pi, ki), (pj, kj) = pts[i], pts[j]
            D[i, j] = D[j, i] = (kj.query(pi)[0].mean() + ki.query(pj)[0].mean()) / 2
            if D[i, j] < threshold:
                parent[find(i)] = find(j)
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(rows))], D


def dump(g, transforms):
    """dump_mesh.py's output for the alpha-cut garment, in the condition views' normalised frame.

    transforms.json's scale and offset come from the whole garment (largest extent 1, centred), so the cut mesh sits
    inside the unit cube and the camera poses apply to it unchanged.
    """
    T = gs.cut_mesh(g)
    m = trimesh.Trimesh(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), process=False)
    m.merge_vertices()
    v = np.asarray(m.vertices, dtype=np.float64) * transforms['scale'] + np.array(transforms['offset'])
    return dict(vertices=v.astype(np.float32), faces=np.asarray(m.faces, dtype=np.int32))


def main():
    a = sys.argv[1:]
    groot, out = Path(a[0]), Path(a[1])
    avatars = {x['id']: x for x in json.loads(Path(a[a.index('--avatars') + 1]).read_text())}
    frac = float(a[a.index('--holdout') + 1]) if '--holdout' in a else 0.12
    seed = int(a[a.index('--seed') + 1]) if '--seed' in a else 0
    dup = float(a[a.index('--dup') + 1]) if '--dup' in a else 0.015

    rows = []
    plan = json.loads(Path(a[a.index('--plan') + 1]).read_text()) if '--plan' in a else None
    planned = [] if plan is None else plan['train'] + plan['heldout']
    for x in planned:
        d = groot / x['name']
        if not (d / 'cond' / 'transforms.json').exists():
            sys.exit(f'{d.name}: no condition views (run vroid_garments_blender.py with --views 16)')
        avatar, kind = d.name.rsplit('_', 1)
        rows.append(dict(name=d.name, dir=d, sha256=sha_of(d.name), avatar=avatar, kind=kind, group=x['group']))
    for d in ([] if plan else sorted(p for p in groot.iterdir() if (p / 'sample.json').exists())):
        info = json.loads((d / 'sample.json').read_text())
        if not passes(info):
            continue
        if not (d / 'cond' / 'transforms.json').exists():
            sys.exit(f'{d.name}: no condition views (run vroid_garments_blender.py with --views 16)')
        avatar, kind = d.name.rsplit('_', 1)
        rows.append(dict(name=d.name, dir=d, sha256=sha_of(d.name), avatar=avatar, kind=kind))

    all_avatars = sorted({r['avatar'] for r in rows})
    if plan is None:
        gids, D = groups_of(rows, dup)
        for r, g in zip(rows, gids):
            r['group'] = g
    members = {}
    for r in rows:
        members.setdefault(r['group'], []).append(r['name'])
    keys = sorted(members)
    random.Random(seed).shuffle(keys)
    kind_of = {r['name']: r['kind'] for r in rows}
    quota = {}
    for r in rows:
        quota[r['kind']] = quota.get(r['kind'], 0) + 1
    quota = {k: max(1, round(frac * v)) for k, v in quota.items()}
    taken = {k: 0 for k in quota}
    held_names = set()
    for k in ([] if plan else keys):                   # whole groups, each kind up to its share
        need = {}
        for n in members[k]:
            need[kind_of[n]] = need.get(kind_of[n], 0) + 1
        if all(taken[c] + v <= quota[c] for c, v in need.items()):
            held_names.update(members[k])
            for c, v in need.items():
                taken[c] += v
    if plan:
        held_names = {x['name'] for x in plan['heldout']}

    for sub in ('mesh_dumps', 'renders_cond', 'holdout_gt'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    lic_keys = sorted({k for x in avatars.values() for k in x.get('license', {})})
    meta, held, tests = [], [], []
    for r in rows:
        sha = r['sha256']
        pk = out / 'mesh_dumps' / f'{sha}.pickle'
        if not pk.exists():
            obj = dump(gs.load_garment(r['dir'] / 'garment.npz'),
                       json.loads((r['dir'] / 'cond' / 'transforms.json').read_text()))
            with open(pk, 'wb') as f:
                pickle.dump({'objects': [obj]}, f)
        rd = out / 'renders_cond' / sha
        rd.mkdir(exist_ok=True)
        for f in sorted((r['dir'] / 'cond').iterdir()):
            if not (rd / f.name).exists():
                shutil.copy2(f, rd / f.name)
        lic = avatars[r['avatar']].get('license', {})
        meta.append(dict(sha256=sha, file_identifier=r['name'], local_path=f'mesh_dumps/{sha}.pickle',
                         aesthetic_score=6.0, avatar=r['avatar'], kind=r['kind'], group=r['group'],
                         **{f'license_{k}': lic.get(k, '') for k in lic_keys}))
        if r['name'] in held_names:
            held.append(sha)
            gt = out / 'holdout_gt' / f'{sha}.glb'
            if not gt.exists():
                o = pickle.load(open(pk, 'rb'))['objects'][0]
                trimesh.Trimesh(o['vertices'], o['faces'], process=False).export(gt)
            frames = json.loads((rd / 'transforms.json').read_text())['frames']
            tests.append(f"{sha} renders_cond/{sha}/{frames[0]['file_path']}")

    def write_csv(path, recs):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            w.writerows(recs)

    write_csv(out / 'metadata.csv', meta)
    write_csv(out / 'mesh_dumps' / 'metadata.csv', [dict(sha256=m['sha256'], mesh_dumped=True) for m in meta])
    write_csv(out / 'renders_cond' / 'metadata.csv', [dict(sha256=m['sha256'], cond_rendered=True) for m in meta])
    (out / 'holdout.txt').write_text('\n'.join(sorted(held)) + '\n')
    near = []                                          # how novel each held-out garment is
    train_idx = [j for j, r in enumerate(rows) if r['name'] not in held_names]
    pnear = {x['name']: x for x in plan['heldout']} if plan else {}
    for i, r in enumerate(rows):
        if r['name'] in pnear:
            x = pnear[r['name']]
            near.append(dict(sha256=r['sha256'], file_identifier=r['name'], kind=r['kind'],
                             nearest_train_sha256=sha_of(x['nearest_train']), nearest_train=x['nearest_train'],
                             chamfer=x['chamfer']))
        elif r['name'] in held_names:
            j = min(train_idx, key=lambda j: D[i, j])
            near.append(dict(sha256=r['sha256'], file_identifier=r['name'], kind=r['kind'],
                             nearest_train_sha256=rows[j]['sha256'], nearest_train=rows[j]['name'],
                             chamfer=round(float(D[i, j]), 4)))
    write_csv(out / 'holdout_nearest.csv', near)
    (out / 'eval_testlist.txt').write_text('\n'.join(tests) + '\n')
    kinds = {}
    for m in meta:
        kinds[m['kind']] = kinds.get(m['kind'], 0) + 1
    card = CARD
    if plan:
        n_old = sum(1 for x in plan['heldout'] if x.get('old'))
        card = card.replace(
            "whole groups of template near-copies (Chamfer < {dup}), up to {frac:.0%} of each kind, seed {seed}; "
            "{groups} groups in all",
            f"the {n_old} of the first release plus {len(plan['heldout']) - n_old} from shape groups it did not have, "
            f"one per group; whole held-out groups and anything within Chamfer {plan['leak']} of a held-out garment "
            f"are kept out of training; training takes at most {plan['cap']} garments per shape group; "
            "{groups} groups in all")
        card = card.replace("`garment_samples.py build` and `cutmesh`, then `trellis2_dataset.py`. The garment filter "
                            "(1024-stage tokens >= 5000,\nsilhouette IoU >= 0.9) is the pilot's (AB-R-1280).",
                            "`garment_samples.py cutmesh`, `garment_census.py measure/group/plan`, then "
                            "`trellis2_dataset.py --plan`. The\ngarment filter is the census's stand-in for the "
                            "pilot's (AB-R-1280): silhouette IoU >= 0.9 and 1024-stage patches >= 3300.")
    (out / 'README.md').write_text(card.format(n=len(meta), avatars=len(all_avatars), held=len(held),
                                                 groups=len(members), kinds=', '.join(f'{v} {k}' for k, v in kinds.items()),
                                                 dup=dup, frac=frac, seed=seed))
    sizes = sorted((len(v) for v in members.values()), reverse=True)
    print(f"{len(meta)} garments from {len(all_avatars)} avatars {kinds}; {len(members)} groups, largest {sizes[:6]}; "
          f"held out {len(held)} garments in {sum(1 for k in members if members[k][0] in held_names)} groups; "
          f"train sees {len(meta) - len(held)}")


if __name__ == '__main__':
    main()
