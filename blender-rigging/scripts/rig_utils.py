"""
Reusable high-speed rigging, island-extraction, batched vertex-group writing,
bone-roll alignment, axis inspection, and analytical 2-bone IK utilities for Blender 5.x.
"""

import math
import bpy
import numpy as np
from mathutils import Vector, Matrix


def ensure_object_mode():
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def select_only(obj):
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def extract_mesh_islands(obj, uv_name="FeatherUV"):
    """
    Split a mesh into connected-component islands using Union-Find.
    If `uv_name` exists, extracts monotonic per-vertex root-to-tip parameter `uv_t` in [0, 1]
    (fixing unmapped cap-center vertices via axial projection).

    Returns (co, island_ids_per_vert, uv_t, islands_list).
    Each island dict has: {id, verts, root, mid, tip, length, center, n_verts}.
    """
    mesh = obj.data
    nv = len(mesh.vertices)
    co = np.empty(nv * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape((-1, 3))

    uv_t = np.zeros(nv, dtype=np.float64)
    uv_layer = mesh.uv_layers.get(uv_name) if uv_name else None
    if uv_layer is not None:
        nl = len(mesh.loops)
        l_verts = np.empty(nl, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", l_verts)
        l_uv = np.empty(nl * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", l_uv)
        l_uv = l_uv.reshape((-1, 2))
        acc = np.zeros(nv, dtype=np.float64)
        cnt = np.zeros(nv, dtype=np.float64)
        np.add.at(acc, l_verts, l_uv[:, 0])
        np.add.at(cnt, l_verts, 1.0)
        valid = cnt > 0
        uv_t[valid] = acc[valid] / cnt[valid]

    ev = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", ev)
    ev = ev.reshape((-1, 2))
    parent = np.arange(nv, dtype=np.int32)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in ev:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[rv] = ru
    roots_arr = np.fromiter((find(i) for i in range(nv)), dtype=np.int32, count=nv)
    _, inv = np.unique(roots_arr, return_inverse=True)

    order = np.argsort(inv)
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    groups = np.split(order, splits)

    islands = []
    for iid, g in enumerate(groups):
        pts = co[g]
        t_g = uv_t[g]
        if uv_layer is not None and t_g.max() > 0.5:
            hi = g[t_g >= t_g.max() - 0.08]
            tip_p = co[hi].mean(axis=0)
            d_tip = np.linalg.norm(pts - tip_p, axis=1)
            lo_mask = (t_g <= 0.14) & (d_tip > 0.5 * d_tip.max())
            root_p = pts[lo_mask].mean(axis=0) if np.any(lo_mask) else pts[np.argmax(d_tip)]
            axis = tip_p - root_p
            al = max(np.linalg.norm(axis), 1e-6)
            proj = np.clip(np.einsum("ij,j->i", pts - root_p, axis / al) / al, 0.0, 1.0)
            cap_fix = (t_g < 1e-5) & (proj > 0.80)
            uv_t[g] = np.where(cap_fix, 1.0, proj)
            mid_mask = (proj >= 0.44) & (proj <= 0.58)
            mid_p = pts[mid_mask].mean(axis=0) if np.any(mid_mask) else 0.5 * (root_p + tip_p)
        else:
            ctr = pts.mean(axis=0)
            root_p, mid_p, tip_p = ctr.copy(), ctr.copy(), ctr.copy()

        islands.append({
            "id": iid,
            "verts": g,
            "root": root_p,
            "mid": mid_p,
            "tip": tip_p,
            "length": float(np.linalg.norm(tip_p - root_p)),
            "center": pts.mean(axis=0),
            "n_verts": len(g),
        })

    return co, inv, uv_t, islands


def dist_to_segment(pts, a, b):
    """Vectorized Euclidean distance and projection parameter t in [0, 1] from pts (N,3) to segment AB."""
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-12:
        t = np.zeros(len(pts), dtype=np.float64)
    else:
        t = np.clip(np.einsum("ij,j->i", pts - a, ab) / ab2, 0.0, 1.0)
    cp = a + t[:, None] * ab
    return np.linalg.norm(pts - cp, axis=1), t


def normalize_top_k(weight_matrix, bone_names, k=4, min_weight=0.003):
    """Keep top-k influences per vertex, row-normalize to 1.0, return {bone_name: (indices, weights)}."""
    n_v, n_b = weight_matrix.shape
    w = weight_matrix.copy()
    if n_b > k:
        part = np.argpartition(w, -k, axis=1)[:, :-k]
        w[np.arange(n_v)[:, None], part] = 0.0
    s = w.sum(axis=1, keepdims=True)
    zero = s[:, 0] < 1e-12
    if np.any(zero):
        w[zero, 0] = 1.0
        s[zero, 0] = 1.0
    w /= s
    out = {}
    for bi, bname in enumerate(bone_names):
        col = w[:, bi]
        idx = np.nonzero(col >= min_weight)[0]
        if len(idx) > 0:
            out[bname] = (idx, col[idx])
    return out


def write_vertex_groups_fast(obj, weights_dict, min_weight=0.003, step=0.004):
    """
    Fast batched vertex-group writer using quantized weight buckets (handles 300k+ verts in <1s).
    `weights_dict`: {group_name: (int_indices_1d, float_weights_1d)}.
    """
    obj.vertex_groups.clear()
    for bname, (idxs, ws) in weights_dict.items():
        if len(idxs) == 0:
            continue
        keep = ws >= min_weight
        if not np.any(keep):
            continue
        ki = np.asarray(idxs[keep], dtype=np.int32)
        kw = np.clip(np.asarray(ws[keep], dtype=np.float64), 0.0, 1.0)
        vg = obj.vertex_groups.new(name=bname)
        bins = np.round(kw / step).astype(np.int32)
        order = np.argsort(bins)
        sb = bins[order]
        si = ki[order]
        splits = np.flatnonzero(np.diff(sb)) + 1
        b_groups = np.split(si, splits)
        b_vals = sb[np.concatenate([[0], splits])] * step
        for grp, val in zip(b_groups, b_vals):
            if val >= min_weight:
                vg.add(grp.tolist(), float(min(val, 1.0)), "REPLACE")


def set_armature_modifier(obj, arm_obj, name="Armature", preserve_volume=True):
    """Attach an Armature modifier positioned at the top of the modifier stack."""
    for m in list(obj.modifiers):
        if m.type == "ARMATURE":
            obj.modifiers.remove(m)
    mod = obj.modifiers.new(name=name, type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = preserve_volume
    while obj.modifiers[0] != mod:
        with bpy.context.temp_override(object=obj):
            bpy.ops.object.modifier_move_up(modifier=mod.name)
    return mod


def bone_align_z(edit_bone, target_z_vec):
    """Align EditBone local +Z axis to `target_z_vec` for deterministic bone roll."""
    y_axis = (edit_bone.tail - edit_bone.head).normalized()
    tz = Vector((float(target_z_vec[0]), float(target_z_vec[1]), float(target_z_vec[2])))
    tz = tz - y_axis * tz.dot(y_axis)
    if tz.length >= 1e-6:
        edit_bone.align_roll(tz.normalized())


def add_edit_bone(arm_data, name, head, tail, parent=None, connect=False,
                  z_hint=None, use_deform=True, collection=None, palette=None):
    """Create a cleanly oriented EditBone assigned to an optional Blender 5.x BoneCollection & color palette."""
    eb = arm_data.edit_bones.new(name)
    eb.head = Vector((float(head[0]), float(head[1]), float(head[2])))
    eb.tail = Vector((float(tail[0]), float(tail[1]), float(tail[2])))
    if (eb.tail - eb.head).length < 1e-4:
        eb.tail = eb.head + Vector((0.0, 0.0, 0.02))
    if parent is not None:
        eb.parent = parent
        eb.use_connect = connect
    eb.use_deform = use_deform
    if z_hint is not None:
        bone_align_z(eb, z_hint)
    if collection is not None:
        collection.assign(eb)
    if palette is not None:
        eb.color.palette = palette
    return eb


def rigid_bone_parent(obj, arm_obj, bone_name):
    """
    Parent a rigid mesh object directly to a bone while keeping exact world rest transform.
    Preserves local Object coordinates (prevents swimming on procedural eye/beak shaders).
    """
    for m in list(obj.modifiers):
        if m.type == "ARMATURE":
            obj.modifiers.remove(m)
    obj.vertex_groups.clear()
    obj.parent = arm_obj
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    b = arm_obj.data.bones[bone_name]
    parent_mat = arm_obj.matrix_world @ b.matrix_local @ Matrix.Translation((0.0, b.length, 0.0))
    obj.matrix_parent_inverse = parent_mat.inverted()
    obj.matrix_basis.identity()


def print_bone_axes(arm_obj, bone_names):
    """Print each bone's rest local (X, Y, Z) unit axes in armature space before writing pose rotations."""
    for nm in bone_names:
        b = arm_obj.data.bones.get(nm)
        if b is None:
            continue
        m = np.array(b.matrix_local.to_3x3())
        lx, ly, lz = m[:, 0].round(2).tolist(), m[:, 1].round(2).tolist(), m[:, 2].round(2).tolist()
        print(f"{nm:18s} X={str(lx):20s} Y={str(ly):20s} Z={str(lz)}")


def solve_2bone_ik_plane(root_w, target_w, len_upper, len_lower, pole_hint_w):
    """
    Analytical circle-circle 2-bone IK solver bending the mid-joint toward `pole_hint_w`
    (e.g. +Y for rearward avian reverse-ankle, -Y for forward human knee).
    """
    vec = target_w - root_w
    dist = vec.length
    max_d = (len_upper + len_lower) * 0.996
    min_d = abs(len_upper - len_lower) + 0.01
    d = max(min_d, min(max_d, dist))
    dir_v = vec.normalized() if dist > 1e-6 else Vector((0.0, 0.0, -1.0))
    pole = Vector(pole_hint_w)
    perp = pole - dir_v * dir_v.dot(pole)
    perp = perp.normalized() if perp.length >= 1e-5 else Vector((0.0, 1.0, 0.0))
    a = (len_upper * len_upper - len_lower * len_lower + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, len_upper * len_upper - a * a))
    return root_w + dir_v * a + perp * h


def bone_euler_for_world_dir(arm_obj, bone_name, parent_world_mat, head_world, tail_world, z_world_hint):
    """Compute local XYZ Euler pose rotation aligning `bone_name`'s +Y from `head_world` to `tail_world`."""
    b = arm_obj.data.bones[bone_name]
    y_w = (tail_world - head_world).normalized()
    z_w = Vector(z_world_hint) - y_w * y_w.dot(Vector(z_world_hint))
    z_w = z_w.normalized() if z_w.length >= 1e-6 else Vector((0.0, 0.0, 1.0))
    x_w = y_w.cross(z_w).normalized()
    z_w = x_w.cross(y_w).normalized()
    des_rot_w = Matrix((x_w, y_w, z_w)).transposed().to_3x3()
    par_b = b.parent
    rest_rel = (par_b.matrix_local.to_3x3().inverted() @ b.matrix_local.to_3x3()) if par_b else b.matrix_local.to_3x3()
    base_w = parent_world_mat.to_3x3() @ rest_rel
    pose_rot = base_w.inverted() @ des_rot_w
    return pose_rot.to_euler("XYZ"), Matrix.Translation(head_world) @ des_rot_w.to_4x4()
