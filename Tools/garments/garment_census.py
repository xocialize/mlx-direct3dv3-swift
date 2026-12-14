"""Cheap per-garment census for growing the garment set: the pilot filter's two numbers without building targets, and a
shape signature for template grouping.

    python garment_census.py measure GARMENTS_DIR [--shard i/n]     census.json + sig.npy per garment folder
    python garment_census.py group OUT.json DIR [DIR ...] [--dup 0.015] [--holdout HOLDOUT_NAMES.txt]

measure reads vroid_garments_blender.py's garment.npz and render.png (no subdivision or views needed) and writes:
- silhouette IoU of the alpha-kept surface against the render's alpha (garment_samples.build's check, same sampling);
- patches1024: occupied 8^3 patches at stage 1024 of the alpha-kept surface, normalised the way build normalises it.
  build's s1024 token count is this plus upstream's dilation; the ratio is calibrated on the pilot (see group's output);
- kept_fraction, triangle count;
- sig.npy: 5,000 alpha-kept surface points, centred, largest extent 1 (trellis2_dataset.groups_of's normalisation).

group compares every garment to one representative per group (the first garment that founded it, in the given order),
so it scales linearly in groups, not quadratically in garments: a garment joins the nearest group whose
representative is within --dup symmetric Chamfer, else founds a new one. Folders are taken in the order given, so put
the existing set first and its groups keep their representatives. --holdout marks groups that contain a held-out
garment, so new near-copies of held-out garments can be kept out of training.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from garment_samples import (lattice_sample, alpha_kept, load_garment, silhouette_check,  # noqa: E402
                             blender_to_yupfront, normaliser)

PS = 8
N_SIG = 5000


def measure(root, shard=None):
    from PIL import Image
    dirs = sorted(p for p in Path(root).iterdir() if (p / 'garment.npz').exists())
    if shard:
        i, n = map(int, shard.split('/'))
        dirs = dirs[i::n]
    for d in dirs:
        if (d / 'census.json').exists():
            continue
        try:
            g = load_garment(d / 'garment.npz')
            cam = g['meta']['camera']
            alpha = np.asarray(Image.open(d / 'render.png').convert('RGBA'))[..., 3]
            v = g['verts'][g['tris']]
            extent = float((g['verts'].max(0) - g['verts'].min(0)).max())
            p_bl, tri, bary = lattice_sample(v[:, 0], v[:, 1], v[:, 2], extent / 1500)
            keep = alpha_kept(g, tri, bary)
            info = dict(name=d.name, triangles=int(len(g['tris'])), kept_fraction=float(keep.mean()))
            if keep.sum() < 100:
                info.update(iou=0.0, patches1024=0)
            else:
                info['iou'] = silhouette_check(p_bl[keep], cam, alpha)['iou']
                yf = blender_to_yupfront(p_bl[keep].astype(np.float64))
                centre, scale = normaliser(yf)
                # One voxel at 1024 is fine enough to find every 8-voxel patch the surface touches.
                unit_spacing = 1.0 / 1023 / (scale * 0.5)
                p2, t2, b2 = lattice_sample(v[:, 0], v[:, 1], v[:, 2], unit_spacing)
                k2 = alpha_kept(g, t2, b2)
                pts = (blender_to_yupfront(p2[k2].astype(np.float64)) - centre) * scale * 0.5
                q = np.clip(np.floor((pts + 0.5) * 1023 / PS).astype(np.int64), 0, 1024 // PS - 1)
                info['patches1024'] = int(len(np.unique((q[:, 0] * 128 + q[:, 1]) * 128 + q[:, 2])))
                s = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), N_SIG), replace=False)]
                lo, hi = s.min(0), s.max(0)
                np.save(d / 'sig.npy', ((s - (lo + hi) / 2) / (hi - lo).max()).astype(np.float32))
        except Exception as e:                                          # a broken export is a census fact, not a crash
            info = dict(name=d.name, error=repr(e))
        (d / 'census.json').write_text(json.dumps(info))
        print(json.dumps(info), flush=True)


def group(out, dirs, dup=0.015, holdout=None):
    from scipy.spatial import cKDTree
    held = set(open(holdout).read().split()) if holdout else set()
    reps = []                                                            # (points, tree, group id)
    rows = []
    for root in dirs:
        for d in sorted(p for p in Path(root).iterdir() if (p / 'census.json').exists()):
            c = json.loads((d / 'census.json').read_text())
            c['dir'] = str(d)
            if not (d / 'sig.npy').exists():
                c['group'] = None
                rows.append(c)
                continue
            p = np.load(d / 'sig.npy')
            k = cKDTree(p)
            best, bi = 1e9, None
            for rp, rk, gi in reps:
                dist = (rk.query(p)[0].mean() + k.query(rp)[0].mean()) / 2
                if dist < best:
                    best, bi = dist, gi
            if best < dup:
                c['group'], c['rep_dist'] = bi, float(best)
            else:
                c['group'] = len(reps)
                c['rep_dist'] = 0.0
                reps.append((p, k, c['group']))
            rows.append(c)
    held_groups = sorted({r['group'] for r in rows if r['name'] in held and r['group'] is not None})
    # Grouping by representative doesn't chain, so a garment can sit near a held-out garment yet join another group:
    # measure each garment's distance to every held-out garment directly, for the leak rule.
    hsig = [(np.load(Path(r['dir']) / 'sig.npy'),) for r in rows if r['name'] in held and r['group'] is not None]
    hsig = [(p, cKDTree(p)) for (p,) in hsig]
    for r in rows:
        r['heldout_group'] = r['group'] in held_groups
        if r['group'] is not None and hsig and r['name'] not in held:
            p = np.load(Path(r['dir']) / 'sig.npy')
            k = cKDTree(p)
            r['heldout_dist'] = float(min((hk.query(p)[0].mean() + k.query(hp)[0].mean()) / 2 for hp, hk in hsig))
    Path(out).write_text(json.dumps(dict(dup=dup, groups=len(reps), heldout_groups=held_groups, rows=rows), indent=0))
    print(f"{len(rows)} garments, {len(reps)} groups, held-out groups {held_groups}")


def sig_dist(a, b):
    """Symmetric Chamfer between two (points, tree) signatures."""
    return (b[1].query(a[0])[0].mean() + a[1].query(b[0])[0].mean()) / 2


def plan(out, groups_json, keep_names, held_names, new_held=40, cap=3, leak=0.02, seed=0):
    """Choose a dataset from a group run: the old held-out garments stay held out; `new_held` more come one per group
    from groups no kept garment founded (new shapes), each kind in proportion to its share of groups; whole held-out
    groups leave training; any garment within `leak` of a held-out garment leaves training; the rest train, at most
    `cap` per group (garments in `keep_names` first, then distinct avatars)."""
    import random
    from scipy.spatial import cKDTree
    g = json.loads(Path(groups_json).read_text())
    rows = [r for r in g['rows'] if r['group'] is not None]
    keep = set(open(keep_names).read().split())
    old_held = set(open(held_names).read().split())
    kind = lambda r: r['name'].rsplit('_', 1)[1]
    founder = {}
    for r in rows:
        if r['rep_dist'] == 0.0:
            founder[r['group']] = r
    held_groups = {r['group'] for r in rows if r['name'] in old_held}
    cand = [gi for gi, f in founder.items() if f['name'] not in keep and gi not in held_groups]
    random.Random(seed).shuffle(cand)
    share = {}
    for gi in founder:
        share[kind(founder[gi])] = share.get(kind(founder[gi]), 0) + 1
    quota = {k: max(1, round(new_held * v / len(founder))) for k, v in share.items()}
    new_held_rows = []
    for gi in cand:
        k = kind(founder[gi])
        if quota.get(k, 0) > 0:
            new_held_rows.append(founder[gi])
            held_groups.add(gi)
            quota[k] -= 1
    held_rows = [r for r in rows if r['name'] in old_held] + new_held_rows
    sig = {}

    def S(r):
        if r['name'] not in sig:
            p = np.load(Path(r['dir']) / 'sig.npy')
            sig[r['name']] = (p, cKDTree(p))
        return sig[r['name']]
    pool = [r for r in rows if r['group'] not in held_groups and r['name'] not in old_held]
    near = {}
    for r in pool:
        near[r['name']] = min(sig_dist(S(r), S(h)) for h in held_rows)
    pool = [r for r in pool if near[r['name']] >= leak]
    rng = random.Random(seed)
    by_group = {}
    for r in pool:
        by_group.setdefault(r['group'], []).append(r)
    train = []
    for gi, ms in sorted(by_group.items()):
        rng.shuffle(ms)
        ms.sort(key=lambda r: r['name'] not in keep)                      # kept garments first, then shuffled
        avatars, chosen = set(), []
        for r in ms:
            a = r['name'].rsplit('_', 1)[0]
            if len(chosen) < cap and a not in avatars:
                chosen.append(r)
                avatars.add(a)
        train += chosen
    nearest = {}
    for h in held_rows:
        j = min(train, key=lambda t: sig_dist(S(h), S(t)))
        nearest[h['name']] = dict(nearest_train=j['name'], chamfer=round(float(sig_dist(S(h), S(j))), 4))
    rec = lambda r, split: dict(name=r['name'], dir=r['dir'], group=r['group'], kind=kind(r), split=split)
    res = dict(source=str(groups_json), cap=cap, leak=leak, seed=seed, new_held=new_held,
               train=[rec(r, 'train') for r in train],
               heldout=[dict(rec(r, 'heldout'), old=r['name'] in old_held, **nearest[r['name']]) for r in held_rows],
               dropped_leak=sorted(n for n in near if near[n] < leak),
               dropped_keep=sorted(keep - {r['name'] for r in train} - old_held))
    Path(out).write_text(json.dumps(res, indent=1))
    kc = lambda xs: {k: sum(kind(r) == k for r in xs) for k in ('tops', 'bottoms', 'onepiece')}
    print(f"train {len(train)} {kc(train)}; held-out {len(held_rows)} {kc(held_rows)} ({len(new_held_rows)} new); "
          f"dropped for leak {len(res['dropped_leak'])}; kept-set garments not in train {len(res['dropped_keep'])}")


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'measure':
        measure(a[2], a[a.index('--shard') + 1] if '--shard' in a else None)
    elif a[1] == 'group':
        flags = {'--dup', '--holdout'}
        dirs = [x for i, x in enumerate(a[3:], 3) if not x.startswith('--') and a[i - 1] not in flags]
        group(a[2], dirs, float(a[a.index('--dup') + 1]) if '--dup' in a else 0.015,
              a[a.index('--holdout') + 1] if '--holdout' in a else None)
    elif a[1] == 'plan':
        opt = lambda k, d, t=float: t(a[a.index(k) + 1]) if k in a else d
        plan(a[2], a[3], a[a.index('--keep') + 1], a[a.index('--heldout') + 1], opt('--new-held', 40, int),
             opt('--cap', 3, int), opt('--leak', 0.02), opt('--seed', 0, int))
