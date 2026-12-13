"""Blender side of the VRoid garment pilot: per VRM, export each garment (tops, bottoms, one-piece) with its render.

Run headless with the VRM Add-on for Blender installed as a user extension (so not with --factory-startup):

    Blender -b -noaudio --python-exit-code 1 -P vroid_garments_blender.py -- LIST.json OUT_DIR [--res 1024] [--subdivide N]

LIST.json is a list of {"id": ..., "vrm": path}. For each garment it writes OUT_DIR/<id>_<category>/:

- render.png       RGBA render from the front (EEVEE, MToon as imported, no outline), transparent background
- render.exr       the same render as multilayer OpenEXR (Combined + world-space Normal pass), for the normal map
- garment.npz      the evaluated garment mesh in the REST pose, in Blender world coordinates, with per-corner UVs, the
                   material of each triangle, each material's alpha channel and cutoff, and the camera

--subdivide N adds a Catmull-Clark Subdivision Surface modifier (N levels, limit surface, smooth shading) to each
garment before it is rendered and exported. VRoid garments are low-poly and their renders shade them smooth, so the
raw mesh's facets are not what the picture shows; with the modifier the render and the exported mesh are the same
smooth surface. UVs are smoothed with the boundaries kept, so the alpha cut lands where the texture puts it.

The mesh and the render come from the same scene, so the pair agrees by construction; garment_samples.py checks it
again by projecting the mesh through the camera against the render's alpha.
"""
import json
import math
import os
import re
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

CATEGORIES = {'tops': r'_Tops_\d+_CLOTH', 'bottoms': r'_Bottoms_\d+_CLOTH', 'onepiece': r'_One?pi?e?ce_\d+_CLOTH'}
IMPORT_KW = dict(use_addon_preferences=False, extract_textures_into_folder=False, make_new_texture_folder=False,
                 enable_mtoon_outline_preview=False)


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials, bpy.data.images, bpy.data.cameras,
                 bpy.data.lights, bpy.data.node_groups):
        for b in list(coll):
            coll.remove(b)


def setup_scene(res):
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE_NEXT' if bpy.app.version < (5, 0, 0) else 'BLENDER_EEVEE'
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.view_settings.view_transform = 'Standard'
    sc.eevee.taa_render_samples = 16
    sc.view_layers[0].use_pass_normal = True
    if sc.world is None:
        sc.world = bpy.data.worlds.new('World')
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes['Background']
    bg.inputs[0].default_value = (1, 1, 1, 1)
    bg.inputs[1].default_value = 0.5
    sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN'))
    sun.rotation_euler, sun.data.energy = (0.6, 0.0, 0.4), 3.0          # HairDeck's 'key_left'
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam


def frame_front(cam, pts, margin=0.06, fov_deg=30.0):
    """Front camera (looking along +Y at the character, which faces -Y), distance for a fov_deg field of view on the
    garment, then lens + shift so the projected bounding box fills the square frame with `margin` on each side."""
    lo, hi = pts.min(0), pts.max(0)
    target = Vector(((lo + hi) / 2).tolist())
    extent = float((hi - lo).max())
    dist = extent / (2 * math.tan(math.radians(fov_deg) / 2)) + float(hi[1] - lo[1])
    cam.location = target + Vector((0, -dist, 0))
    cam.rotation_euler = (math.pi / 2, 0, 0)                            # looks along +Y, image up = +Z
    cam.data.sensor_fit = 'AUTO'
    cam.data.shift_x = cam.data.shift_y = 0.0
    bpy.context.view_layer.update()
    R = np.array(cam.matrix_world.to_3x3())
    q = (pts - np.array(cam.location)) @ R                            # camera coordinates, looking down -Z
    t = q[:, :2] / -q[:, 2:3]
    tlo, thi = t.min(0), t.max(0)
    c, h = (tlo + thi) / 2, (thi - tlo).max() / 2 * (1 + 2 * margin)
    sw = cam.data.sensor_width
    cam.data.lens = 0.5 * sw / h
    cam.data.shift_x, cam.data.shift_y = (c * (cam.data.lens / sw)).tolist()
    bpy.context.view_layer.update()


def garment_object(body, mat_idx, name):
    """A new object holding only the faces of `mat_idx`, from the evaluated (rest-pose, no outline) body mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(body.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in mat_idx], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.matrix_world = body.matrix_world
    bpy.context.scene.collection.objects.link(ob)
    return ob


def alpha_channel(img):
    """uint8 alpha of an image, rows bottom-up (Blender's order, which matches its UV v axis)."""
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return (px.reshape(h, w, 4)[..., 3] * 255 + 0.5).astype(np.uint8)


def subdivide(ob, levels):
    for poly in ob.data.polygons:
        poly.use_smooth = True
    md = ob.modifiers.new('Subdivision', 'SUBSURF')
    md.levels = md.render_levels = levels
    md.subdivision_type = 'CATMULL_CLARK'
    md.use_limit_surface = True
    md.uv_smooth = 'PRESERVE_BOUNDARIES'
    md.boundary_smooth = 'ALL'
    bpy.context.view_layer.update()


def evaluated_mesh(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)


def export_garment(ob, cam, out):
    me = evaluated_mesh(ob)                                             # with the subdivision, if any
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get('co', co)
    M = np.array(ob.matrix_world)
    verts = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    tris = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get('vertices', tris)
    loops = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get('loops', loops)
    mat = np.empty(nt, dtype=np.int32)
    me.loop_triangles.foreach_get('material_index', mat)
    uvl = me.uv_layers.active
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    uvl.data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)[loops].reshape(nt, 3, 2)
    used = sorted(set(mat.tolist()))
    arrays = dict(verts=verts.astype(np.float32), tris=tris.reshape(nt, 3), uv=uv, mat=mat)
    mats = []
    for k in used:
        m = ob.material_slots[k].material
        ext = m.vrm_addon_extension.mtoon1
        img = ext.pbr_metallic_roughness.base_color_texture.index.source
        mats.append(dict(slot=k, name=m.name, alpha_mode=ext.alpha_mode, cutoff=float(ext.alpha_cutoff),
                         image=img.name if img else None))
        if img is not None:
            arrays[f'alpha_{k}'] = alpha_channel(img)
    camera = dict(matrix_world=np.array(cam.matrix_world).tolist(), lens=cam.data.lens,
                  sensor_width=cam.data.sensor_width, shift=[cam.data.shift_x, cam.data.shift_y],
                  res=bpy.context.scene.render.resolution_x)
    np.savez_compressed(os.path.join(out, 'garment.npz'), **arrays,
                        meta=np.frombuffer(json.dumps(dict(materials=mats, camera=camera)).encode(), dtype=np.uint8))
    bpy.data.meshes.remove(me)


def render(sc, out):
    bpy.ops.render.render()
    rr = bpy.data.images['Render Result']
    if hasattr(sc.render.image_settings, 'media_type'):
        sc.render.image_settings.media_type = 'IMAGE'
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.render.image_settings.color_depth = '8'
    rr.save_render(os.path.join(out, 'render.png'), scene=sc)
    ims = sc.render.image_settings
    if hasattr(ims, 'media_type'):                                       # Blender 5: multilayer is a media type
        ims.media_type = 'MULTI_LAYER_IMAGE'
        ims.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        ims.file_format = 'OPEN_EXR_MULTILAYER'
    ims.color_depth = '32'
    rr.save_render(os.path.join(out, 'render.exr'), scene=sc)


def process(item, out_root, res, subdiv=0):
    clear_scene()
    bpy.ops.import_scene.vrm(filepath=item['vrm'], **IMPORT_KW)
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    arm.data.pose_position = 'REST'
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    for o in meshes:
        for md in list(o.modifiers):
            if md.type == 'NODES':                                        # MToon outline shells
                o.modifiers.remove(md)
    sc, cam = setup_scene(res)
    done = []
    for o in meshes:
        for cat, pat in CATEGORIES.items():
            idx = [i for i, s in enumerate(o.material_slots) if s.material and re.search(pat, s.material.name)]
            if not idx:
                continue
            name = f"{item['id']}_{cat}"
            out = os.path.join(out_root, name)
            if os.path.exists(os.path.join(out, 'garment.npz')):
                done.append(name)
                continue
            os.makedirs(out, exist_ok=True)
            g = garment_object(o, idx, name)
            if subdiv:
                subdivide(g, subdiv)
            for x in bpy.data.objects:
                if x.type == 'MESH':
                    x.hide_render = x is not g
            em = evaluated_mesh(g)
            pts = np.array([g.matrix_world @ v.co for v in em.vertices])
            bpy.data.meshes.remove(em)
            frame_front(cam, pts)
            render(sc, out)
            export_garment(g, cam, out)
            bpy.data.objects.remove(g, do_unlink=True)
            done.append(name)
    return done


def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    items = json.load(open(argv[0]))
    out_root = argv[1]
    res = int(argv[argv.index('--res') + 1]) if '--res' in argv else 1024
    subdiv = int(argv[argv.index('--subdivide') + 1]) if '--subdivide' in argv else 0
    log = open(os.path.join(out_root, '_blender.tsv'), 'a')
    for item in items:
        try:
            names = process(item, out_root, res, subdiv)
            log.write(f"{item['id']}\tok\t{','.join(names)}\n")
        except Exception as e:                                              # one bad VRM must not stop the batch
            log.write(f"{item['id']}\tfail\t{type(e).__name__}: {e}\n")
        log.flush()


main()
