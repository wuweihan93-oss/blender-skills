"""
Code-Assisted 3D Sculpting Engine for Blender 5.x (NumPy + bmesh + OpenVDB Voxel Remesh).
Implements volumetric brush kernels matching Blender Sculpt Mode brushes:
Draw, Clay Strips, Inflate, Crease, Pinch, Grab, Flatten/Scrape, Smooth (Taubin),
Cavity/Rim carving, Imbricated Feather Stamping, and Thick 3D Sculpted Feathers.
"""

import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix


# ---------------------------------------------------------------------------
# Fast Vectorized 3D Value Noise (pure NumPy, deterministic)
# ---------------------------------------------------------------------------
def _hash3(ix, iy, iz, seed=17):
    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1597334677) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return n.astype(np.float64) * (1.0 / 4294967295.0)


def noise3d(pts, scale=1.0, seed=17):
    """Smooth 3D noise returning values in [-1, 1] for pts (N, 3)."""
    p = pts * scale
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    # Quintic fade
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    c00 = c000 + (c100 - c000) * ux
    c10 = c010 + (c110 - c010) * ux
    c01 = c001 + (c101 - c001) * ux
    c11 = c011 + (c111 - c011) * ux
    c0 = c00 + (c10 - c00) * uy
    c1 = c01 + (c11 - c01) * uy
    val = c0 + (c1 - c0) * uz
    return val * 2.0 - 1.0


def fbm3d(pts, scale=1.0, octaves=3, lacunarity=2.05, gain=0.5, seed=17):
    total = np.zeros(len(pts), dtype=np.float64)
    amp = 1.0
    freq = scale
    norm = 0.0
    for o in range(octaves):
        total += amp * noise3d(pts, freq, seed=seed + o * 97)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-9)


def ridged_fbm3d(pts, scale=1.0, octaves=3, seed=31):
    total = np.zeros(len(pts), dtype=np.float64)
    amp = 1.0
    freq = scale
    norm = 0.0
    for o in range(octaves):
        n = 1.0 - np.abs(noise3d(pts, freq, seed=seed + o * 131))
        total += amp * (n * n)
        norm += amp
        amp *= 0.5
        freq *= 2.1
    return total / max(norm, 1e-9)


# ---------------------------------------------------------------------------
# Falloff Curves (d = normalized distance in [0, 1])
# ---------------------------------------------------------------------------
def eval_falloff(d, kind="smooth"):
    w = np.clip(1.0 - d, 0.0, 1.0)
    if kind == "smooth":
        return w * w * (3.0 - 2.0 * w)
    elif kind == "cubic":
        return w * w * w
    elif kind == "sharp":
        return w * w * w * w
    elif kind == "dome":
        return np.sqrt(np.clip(1.0 - d * d, 0.0, 1.0))
    elif kind == "clay":
        # Broad flat top with quick bevel drop-off
        t = np.clip((d - 0.55) / 0.45, 0.0, 1.0)
        return np.where(d >= 1.0, 0.0, 1.0 - t * t * (3.0 - 2.0 * t))
    elif kind == "linear":
        return w
    elif kind == "gaussian":
        return np.where(d >= 1.0, 0.0, np.exp(-3.8 * d * d) - np.exp(-3.8)) / (1.0 - np.exp(-3.8))
    return w * w * (3.0 - 2.0 * w)


# ---------------------------------------------------------------------------
# Scene / Object Utilities
# ---------------------------------------------------------------------------
def ensure_object_mode():
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def select_only(obj):
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def set_smooth_shading(obj, smooth=True):
    mesh = obj.data
    n = len(mesh.polygons)
    if n > 0:
        mesh.polygons.foreach_set("use_smooth", np.full(n, smooth, dtype=bool))
    mesh.update()


def join_objects(objs, name):
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = name
    out.data.name = name + "_Mesh"
    return out


def voxel_remesh(obj, voxel_size=0.008, adaptivity=0.0, smooth_shade=True):
    """Apply OpenVDB Voxel Remesh to produce a clean watertight quad sculpting mesh."""
    select_only(obj)
    mod = obj.modifiers.new(name="VoxelRemesh", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = voxel_size
    mod.adaptivity = adaptivity
    mod.use_smooth_shade = smooth_shade
    bpy.ops.object.modifier_apply(modifier=mod.name)
    set_smooth_shading(obj, smooth_shade)
    return obj


def apply_corrective_smooth(obj, factor=0.5, iterations=4, smooth_type="SIMPLE"):
    select_only(obj)
    mod = obj.modifiers.new(name="CSmooth", type="CORRECTIVE_SMOOTH")
    mod.factor = factor
    mod.iterations = iterations
    mod.smooth_type = smooth_type
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def apply_laplacian_smooth(obj, lambda_factor=0.35, iterations=3, preserve_volume=True):
    select_only(obj)
    mod = obj.modifiers.new(name="LapSmooth", type="LAPLACIANSMOOTH")
    mod.lambda_factor = lambda_factor
    mod.iterations = iterations
    mod.use_volume_preserve = preserve_volume
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def apply_sculpt_mesh_filter(obj, filter_type="SMOOTH", strength=0.4, iterations=1):
    """Run native Blender Sculpt Mode mesh filter when a 3D view context is available."""
    select_only(obj)
    area = next((a for a in bpy.context.screen.areas if a.type == "VIEW_3D"), None)
    if area is None:
        apply_laplacian_smooth(obj, lambda_factor=strength * 0.5, iterations=iterations)
        return False
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    try:
        bpy.ops.object.mode_set(mode="SCULPT")
        with bpy.context.temp_override(area=area, region=region):
            for _ in range(iterations):
                bpy.ops.sculpt.mesh_filter(type=filter_type, strength=strength, deform_axis={'X', 'Y', 'Z'})
        bpy.ops.object.mode_set(mode="OBJECT")
        return True
    except Exception:
        ensure_object_mode()
        apply_laplacian_smooth(obj, lambda_factor=strength * 0.5, iterations=iterations)
        return False


def get_or_create_collection(name, parent=None):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


# ---------------------------------------------------------------------------
# Polyline / Spline Helpers
# ---------------------------------------------------------------------------
def catmull_rom_chain(points, samples_per_seg=12):
    """Evaluate smooth centripetal-like Catmull-Rom spline through 3D control points."""
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    if len(pts) < 2:
        return np.array(pts)
    ext = [2 * pts[0] - pts[1]] + pts + [2 * pts[-1] - pts[-2]]
    out = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        n = samples_per_seg if i < len(pts) - 2 else samples_per_seg + 1
        for k in range(n):
            t = k / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            val = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(val)
    return np.array(out, dtype=np.float64)


def make_loft_object(name, rings, cap_ends=True, collection=None):
    """
    Create a closed watertight mesh from a list of 3D rings.
    Each ring is an (M, 3) array of vertices in consistent winding order.
    """
    bm = bmesh.new()
    bm_rings = []
    for r in rings:
        bm_rings.append([bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in r])
    m = len(bm_rings[0])
    for i in range(len(bm_rings) - 1):
        r0, r1 = bm_rings[i], bm_rings[i + 1]
        for j in range(m):
            jn = (j + 1) % m
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    if cap_ends:
        c0 = np.mean(rings[0], axis=0)
        v0 = bm.verts.new((float(c0[0]), float(c0[1]), float(c0[2])))
        for j in range(m):
            jn = (j + 1) % m
            bm.faces.new((bm_rings[0][jn], bm_rings[0][j], v0))
        c1 = np.mean(rings[-1], axis=0)
        v1 = bm.verts.new((float(c1[0]), float(c1[1]), float(c1[2])))
        for j in range(m):
            jn = (j + 1) % m
            bm.faces.new((bm_rings[-1][j], bm_rings[-1][jn], v1))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    if collection is not None:
        collection.objects.link(obj)
    else:
        bpy.context.scene.collection.objects.link(obj)
    set_smooth_shading(obj, True)
    return obj


def make_profile_tube(name, centers, rx_list, ry_list, n_seg=28,
                      up_hint=np.array([0.0, 0.0, 1.0]),
                      shape_fn=None, cap_domes=3, collection=None):
    """
    Build a smooth organic closed tube along `centers` with lateral radius rx and
    vertical/dorsal-ventral radius ry. Optional `shape_fn(t, theta, x_local, y_local)`
    returns modified (x_local, y_local).
    Adds rounded spherical end-caps (cap_domes rings) for clean OpenVDB union.
    """
    centers = np.asarray(centers, dtype=np.float64)
    rx_list = np.asarray(rx_list, dtype=np.float64)
    ry_list = np.asarray(ry_list, dtype=np.float64)
    n = len(centers)

    # Parallel-transport-ish stable frames
    tangents = np.zeros_like(centers)
    tangents[0] = centers[1] - centers[0]
    tangents[-1] = centers[-1] - centers[-2]
    if n > 2:
        tangents[1:-1] = centers[2:] - centers[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)

    # Build right (X-like) and up (perpendicular) frames smoothly
    rights = np.zeros_like(centers)
    ups = np.zeros_like(centers)
    for i in range(n):
        t = tangents[i]
        if i == 0:
            ref = up_hint
            if abs(np.dot(t, ref)) > 0.92:
                ref = np.array([1.0, 0.0, 0.0])
            r = np.cross(t, ref)
            r /= max(np.linalg.norm(r), 1e-9)
            u = np.cross(r, t)
        else:
            # Project previous right onto plane orthogonal to current tangent
            r = rights[i - 1] - np.dot(rights[i - 1], t) * t
            rn = np.linalg.norm(r)
            if rn < 1e-6:
                r = np.cross(t, up_hint)
                rn = np.linalg.norm(r)
            r /= max(rn, 1e-9)
            u = np.cross(r, t)
        rights[i] = r
        ups[i] = u

    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct = np.cos(thetas)
    st = np.sin(thetas)

    def _ring(center, right, up, rx, ry, t_param):
        xl = rx * ct
        yl = ry * st
        if shape_fn is not None:
            xl, yl = shape_fn(t_param, thetas, xl, yl)
        return center[None, :] + xl[:, None] * right[None, :] + yl[:, None] * up[None, :]

    rings = []
    # Start dome cap
    if cap_domes > 0:
        d_len = 0.55 * min(rx_list[0], ry_list[0])
        for k in range(cap_domes, 0, -1):
            ang = (k / (cap_domes + 0.35)) * (0.5 * np.pi)
            sc = np.cos(ang)
            off = -np.sin(ang) * d_len
            rings.append(_ring(centers[0] + off * tangents[0], rights[0], ups[0],
                               rx_list[0] * sc, ry_list[0] * sc, 0.0))

    for i in range(n):
        t_param = i / max(n - 1, 1)
        rings.append(_ring(centers[i], rights[i], ups[i], rx_list[i], ry_list[i], t_param))

    # End dome cap
    if cap_domes > 0:
        d_len = 0.55 * min(rx_list[-1], ry_list[-1])
        for k in range(1, cap_domes + 1):
            ang = (k / (cap_domes + 0.35)) * (0.5 * np.pi)
            sc = np.cos(ang)
            off = np.sin(ang) * d_len
            rings.append(_ring(centers[-1] + off * tangents[-1], rights[-1], ups[-1],
                               rx_list[-1] * sc, ry_list[-1] * sc, 1.0))

    return make_loft_object(name, rings, cap_ends=True, collection=collection)


# ---------------------------------------------------------------------------
# Core 3D Sculpting Canvas (Vectorized Brush Kernels)
# ---------------------------------------------------------------------------
class SculptCanvas:
    """
    Wraps a Blender Mesh object for high-speed vectorized 3D brush sculpting
    directly in world/local coordinates, with automatic X-symmetry support,
    normal updates, and volume-preserving Taubin smoothing.
    """

    def __init__(self, obj):
        self.obj = obj
        self.mesh = obj.data
        self.n_verts = len(self.mesh.vertices)
        co = np.empty(self.n_verts * 3, dtype=np.float64)
        self.mesh.vertices.foreach_get("co", co)
        self.co = co.reshape((-1, 3))
        self.no = np.zeros_like(self.co)
        self._edges = None
        self._adj_counts = None
        self._tris = None
        self._build_tri_cache()
        self.update_normals()

    def _build_tri_cache(self):
        self.mesh.calc_loop_triangles()
        nt = len(self.mesh.loop_triangles)
        tris = np.empty(nt * 3, dtype=np.int32)
        self.mesh.loop_triangles.foreach_get("vertices", tris)
        self._tris = tris.reshape((-1, 3))

    def _build_edge_cache(self):
        if self._edges is not None:
            return
        ne = len(self.mesh.edges)
        ev = np.empty(ne * 2, dtype=np.int32)
        self.mesh.edges.foreach_get("vertices", ev)
        self._edges = ev.reshape((-1, 2))
        counts = np.zeros(self.n_verts, dtype=np.float64)
        np.add.at(counts, self._edges[:, 0], 1.0)
        np.add.at(counts, self._edges[:, 1], 1.0)
        self._adj_counts = np.maximum(counts, 1.0)[:, None]

    def update_normals(self):
        """Fast area-weighted vertex normal calculation in pure NumPy."""
        t = self._tris
        p0 = self.co[t[:, 0]]
        p1 = self.co[t[:, 1]]
        p2 = self.co[t[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        vn = np.zeros_like(self.co)
        np.add.at(vn, t[:, 0], fn)
        np.add.at(vn, t[:, 1], fn)
        np.add.at(vn, t[:, 2], fn)
        lens = np.linalg.norm(vn, axis=1, keepdims=True)
        self.no = vn / np.maximum(lens, 1e-12)

    def commit(self):
        """Write sculpted coordinates back into Blender mesh and update normals."""
        self.mesh.vertices.foreach_set("co", self.co.astype(np.float32).ravel())
        self.mesh.update()

    # -- Helper: closest point & parameter along polyline inside bounding box --
    def _polyline_query(self, pts, radii):
        pts = np.asarray(pts, dtype=np.float64)
        if np.isscalar(radii):
            radii = np.full(len(pts), float(radii), dtype=np.float64)
        else:
            radii = np.asarray(radii, dtype=np.float64)
        max_r = float(np.max(radii))
        bb_min = np.min(pts, axis=0) - max_r
        bb_max = np.max(pts, axis=0) + max_r

        mask = np.all((self.co >= bb_min) & (self.co <= bb_max), axis=1)
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return idx, None, None, None, None

        v = self.co[idx]  # (K, 3)
        if len(pts) == 1:
            closest = np.broadcast_to(pts[0], v.shape).copy()
            dist = np.linalg.norm(v - pts[0], axis=1)
            r_at = np.full(len(idx), radii[0], dtype=np.float64)
            t_glob = np.zeros(len(idx), dtype=np.float64)
            keep = dist < r_at
            return idx[keep], dist[keep] / r_at[keep], closest[keep], t_glob[keep], r_at[keep]

        n_seg = len(pts) - 1
        best_dn = np.full(len(idx), 1e9, dtype=np.float64)
        best_closest = np.empty_like(v)
        best_t = np.zeros(len(idx), dtype=np.float64)
        best_r = np.ones(len(idx), dtype=np.float64)

        for s in range(n_seg):
            a = pts[s]
            b = pts[s + 1]
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 < 1e-14:
                ts = np.zeros(len(idx), dtype=np.float64)
            else:
                ts = np.clip(np.einsum("ij,j->i", v - a, ab) / ab2, 0.0, 1.0)
            cp = a + ts[:, None] * ab
            rs = radii[s] + ts * (radii[s + 1] - radii[s])
            dn = np.linalg.norm(v - cp, axis=1) / np.maximum(rs, 1e-9)
            better = dn < best_dn
            if np.any(better):
                best_dn[better] = dn[better]
                best_closest[better] = cp[better]
                best_t[better] = (s + ts[better]) / n_seg
                best_r[better] = rs[better]

        keep = best_dn < 1.0
        return idx[keep], best_dn[keep], best_closest[keep], best_t[keep], best_r[keep]

    @staticmethod
    def _mirror_pts(pts):
        m = np.asarray(pts, dtype=np.float64).copy()
        m[..., 0] = -m[..., 0]
        return m

    @staticmethod
    def _is_on_midline(pts, tol=1e-4):
        pts = np.asarray(pts, dtype=np.float64)
        return np.all(np.abs(pts[..., 0]) < tol)

    # -- Brush: Draw / Raise / Indent along normal or custom direction --
    def draw_stroke(self, pts, radii, strength, direction=None, falloff="smooth",
                    taper_ends=False, mirror_x=True, recompute_normals=False):
        passes = [(pts, direction)]
        if mirror_x and not self._is_on_midline(pts):
            md = None if direction is None else np.array([-direction[0], direction[1], direction[2]], dtype=np.float64)
            passes.append((self._mirror_pts(pts), md))
        for p_set, dir_vec in passes:
            idx, dn, cp, tg, rs = self._polyline_query(p_set, radii)
            if len(idx) == 0:
                continue
            w = eval_falloff(dn, falloff)
            if taper_ends:
                w *= np.sin(np.clip(tg, 0.0, 1.0) * np.pi) ** 0.65
            if np.isscalar(strength):
                st = strength
            else:
                st = np.interp(tg, np.linspace(0.0, 1.0, len(strength)), strength)
            if dir_vec is None:
                self.co[idx] += (w * st)[:, None] * self.no[idx]
            else:
                dv = np.asarray(dir_vec, dtype=np.float64)
                dv = dv / max(np.linalg.norm(dv), 1e-9)
                self.co[idx] += (w * st)[:, None] * dv[None, :]
        if recompute_normals:
            self.update_normals()

    # -- Brush: Clay Strips (build up flat-topped muscular clay bands) --
    def clay_strip(self, pts, radii, height, flatness=0.55, falloff="clay",
                   taper_ends=True, mirror_x=True, recompute_normals=False):
        passes = [pts]
        if mirror_x and not self._is_on_midline(pts):
            passes.append(self._mirror_pts(pts))
        for p_set in passes:
            idx, dn, cp, tg, rs = self._polyline_query(p_set, radii)
            if len(idx) == 0:
                continue
            w = eval_falloff(dn, falloff)
            if taper_ends:
                w *= np.sin(np.clip(tg, 0.0, 1.0) * np.pi) ** 0.55
            # Average outward normal in stroke neighborhood
            n_avg = np.sum(self.no[idx] * w[:, None], axis=0)
            nl = np.linalg.norm(n_avg)
            if nl < 1e-9:
                continue
            n_avg /= nl
            # Local target surface shifted by height along n_avg
            plane_d = np.einsum("ij,j->i", self.co[idx] - cp, n_avg)
            target_d = np.median(plane_d) + height
            shift = flatness * (target_d - plane_d) + (1.0 - flatness) * height
            self.co[idx] += (w * shift)[:, None] * n_avg[None, :]
        if recompute_normals:
            self.update_normals()

    # -- Brush: Inflate (swell radially away from stroke centerline) --
    def inflate_stroke(self, pts, radii, strength, falloff="smooth",
                       taper_ends=False, mirror_x=True, recompute_normals=False):
        passes = [pts]
        if mirror_x and not self._is_on_midline(pts):
            passes.append(self._mirror_pts(pts))
        for p_set in passes:
            idx, dn, cp, tg, rs = self._polyline_query(p_set, radii)
            if len(idx) == 0:
                continue
            w = eval_falloff(dn, falloff)
            if taper_ends:
                w *= np.sin(np.clip(tg, 0.0, 1.0) * np.pi) ** 0.6
            vec = self.co[idx] - cp
            vl = np.linalg.norm(vec, axis=1, keepdims=True)
            rad_dir = np.where(vl > 1e-9, vec / np.maximum(vl, 1e-9), self.no[idx])
            self.co[idx] += (w * strength)[:, None] * rad_dir
        if recompute_normals:
            self.update_normals()

    # -- Brush: Crease (sharp groove + lateral pinch + subtle side lips) --
    def crease_stroke(self, pts, radii, depth, pinch=0.32, lip=0.18,
                      taper_ends=True, mirror_x=True, recompute_normals=False):
        """
        Positive `depth` carves inward (groove); negative `depth` raises a sharp ridge!
        """
        passes = [pts]
        if mirror_x and not self._is_on_midline(pts):
            passes.append(self._mirror_pts(pts))
        for p_set in passes:
            idx, dn, cp, tg, rs = self._polyline_query(p_set, radii)
            if len(idx) == 0:
                continue
            taper = (np.sin(np.clip(tg, 0.0, 1.0) * np.pi) ** 0.55) if taper_ends else 1.0
            # Sharp inner groove
            w_core = eval_falloff(np.clip(dn / 0.65, 0.0, 1.0), "sharp") * taper
            # Soft shoulder lip around dn ~ 0.62
            w_lip = np.exp(-((dn - 0.62) / 0.22) ** 2) * (1.0 - dn) * taper
            disp = (-w_core * depth + w_lip * depth * lip)
            self.co[idx] += disp[:, None] * self.no[idx]

            # Tangent pinch toward stroke line
            if abs(pinch) > 1e-6:
                to_cp = cp - self.co[idx]
                # Remove component along vertex normal so pinch acts tangentially
                to_cp -= np.einsum("ij,ij->i", to_cp, self.no[idx])[:, None] * self.no[idx]
                w_p = eval_falloff(dn, "smooth") * (1.0 - dn * 0.3) * taper
                self.co[idx] += (w_p * pinch)[:, None] * to_cp
        if recompute_normals:
            self.update_normals()

    # -- Brush: Pinch (sharpen edge/ridge without indenting) --
    def pinch_stroke(self, pts, radii, strength=0.35, mirror_x=True, recompute_normals=False):
        passes = [pts]
        if mirror_x and not self._is_on_midline(pts):
            passes.append(self._mirror_pts(pts))
        for p_set in passes:
            idx, dn, cp, tg, rs = self._polyline_query(p_set, radii)
            if len(idx) == 0:
                continue
            w = eval_falloff(dn, "smooth")
            self.co[idx] += (w * strength)[:, None] * (cp - self.co[idx])
        if recompute_normals:
            self.update_normals()

    # -- Brush: Grab (single point elastic pull) --
    def grab(self, center, delta, radius, falloff="smooth", mirror_x=True, recompute_normals=False):
        c = np.asarray(center, dtype=np.float64)
        d = np.asarray(delta, dtype=np.float64)
        passes = [(c, d)]
        if mirror_x and abs(c[0]) > 1e-4:
            passes.append((np.array([-c[0], c[1], c[2]]), np.array([-d[0], d[1], d[2]])))
        for ci, di in passes:
            diff = self.co - ci
            r2 = np.einsum("ij,ij->i", diff, diff)
            idx = np.nonzero(r2 < radius * radius)[0]
            if len(idx) == 0:
                continue
            dn = np.sqrt(r2[idx]) / radius
            w = eval_falloff(dn, falloff)
            self.co[idx] += w[:, None] * di[None, :]
        if recompute_normals:
            self.update_normals()

    # -- Brush: Flatten / Scrape / Fill --
    def flatten_plane(self, center, normal, radius, strength=0.85, mode="both",
                      falloff="clay", mirror_x=True, recompute_normals=False):
        """
        mode='both': flatten to plane; 'scrape': shave down peaks above plane;
        'fill': raise valleys below plane.
        """
        c = np.asarray(center, dtype=np.float64)
        n = np.asarray(normal, dtype=np.float64)
        n = n / max(np.linalg.norm(n), 1e-9)
        passes = [(c, n)]
        if mirror_x and (abs(c[0]) > 1e-4 or abs(n[0]) > 1e-4):
            passes.append((np.array([-c[0], c[1], c[2]]), np.array([-n[0], n[1], n[2]])))
        for ci, ni in passes:
            diff = self.co - ci
            r2 = np.einsum("ij,ij->i", diff, diff)
            idx = np.nonzero(r2 < radius * radius)[0]
            if len(idx) == 0:
                continue
            dn = np.sqrt(r2[idx]) / radius
            w = eval_falloff(dn, falloff) * strength
            signed = np.einsum("ij,j->i", diff[idx], ni)
            if mode == "scrape":
                shift = -np.maximum(signed, 0.0)
            elif mode == "fill":
                shift = -np.minimum(signed, 0.0)
            else:
                shift = -signed
            self.co[idx] += (w * shift)[:, None] * ni[None, :]
        if recompute_normals:
            self.update_normals()

    # -- Brush: Ellipsoidal Cavity with Optional Raised Rim (eye sockets, nares!) --
    def carve_cavity(self, center, push_dir, u_axis, v_axis, ru, rv, depth_rad,
                     depth, rim_height=0.0, rim_width=0.35, mirror_x=True, recompute_normals=False):
        c = np.asarray(center, dtype=np.float64)
        pd = np.asarray(push_dir, dtype=np.float64)
        pd /= max(np.linalg.norm(pd), 1e-9)
        ua = np.asarray(u_axis, dtype=np.float64)
        ua -= np.dot(ua, pd) * pd
        ua /= max(np.linalg.norm(ua), 1e-9)
        va = np.cross(pd, ua)

        passes = [(c, pd, ua, va)]
        if mirror_x and abs(c[0]) > 1e-4:
            mc = np.array([-c[0], c[1], c[2]])
            mpd = np.array([-pd[0], pd[1], pd[2]])
            mua = np.array([-ua[0], ua[1], ua[2]])
            mva = np.array([-va[0], va[1], va[2]])
            passes.append((mc, mpd, mua, mva))

        max_r = max(ru, rv) * (1.0 + rim_width + 0.1)
        max_r = max(max_r, depth_rad)
        for ci, pdi, uai, vai in passes:
            diff = self.co - ci
            r2 = np.einsum("ij,ij->i", diff, diff)
            idx = np.nonzero(r2 < max_r * max_r)[0]
            if len(idx) == 0:
                continue
            d = diff[idx]
            u = np.einsum("ij,j->i", d, uai) / ru
            v = np.einsum("ij,j->i", d, vai) / rv
            z = np.einsum("ij,j->i", d, pdi) / depth_rad
            # Only affect vertices roughly on the facing side near the cavity
            zw = eval_falloff(np.abs(z), "smooth")
            rho = np.sqrt(u * u + v * v)
            # Cavity interior indentation
            in_w = eval_falloff(np.clip(rho, 0.0, 1.0), "dome")
            disp = -depth * in_w * zw
            # Optional raised lip right around rho ~ 1.05
            if abs(rim_height) > 1e-7:
                rc = 1.0 + rim_width * 0.35
                rw = max(rim_width * 0.45, 0.1)
                rim_w = np.exp(-((rho - rc) / rw) ** 2) * zw
                rim_w *= np.where(rho < 1.0 + rim_width * 1.4, 1.0, 0.0)
                disp += rim_height * rim_w
            self.co[idx] += disp[:, None] * pdi[None, :]
        if recompute_normals:
            self.update_normals()

    # -- Brush: Local/Global Volume-Preserving Taubin Smooth --
    def taubin_smooth(self, iterations=4, lam=0.48, mu=-0.51, mask=None):
        """Smooth high-frequency noise while preserving sculpted silhouette & volume."""
        self._build_edge_cache()
        e0 = self._edges[:, 0]
        e1 = self._edges[:, 1]
        inv_c = 1.0 / self._adj_counts
        w = None if mask is None else np.clip(mask, 0.0, 1.0)[:, None]
        for _ in range(iterations):
            for factor in (lam, mu):
                acc = np.zeros_like(self.co)
                np.add.at(acc, e0, self.co[e1])
                np.add.at(acc, e1, self.co[e0])
                avg = acc * inv_c
                delta = (avg - self.co) * factor
                if w is not None:
                    delta *= w
                self.co += delta
        self.update_normals()

    def smooth_region(self, center, radius, iterations=4, strength=0.6, mirror_x=True):
        c = np.asarray(center, dtype=np.float64)
        mask = np.zeros(self.n_verts, dtype=np.float64)
        centers = [c]
        if mirror_x and abs(c[0]) > 1e-4:
            centers.append(np.array([-c[0], c[1], c[2]]))
        for ci in centers:
            d = np.linalg.norm(self.co - ci, axis=1) / radius
            mask = np.maximum(mask, eval_falloff(np.clip(d, 0.0, 1.0), "smooth"))
        self.taubin_smooth(iterations=iterations, lam=0.48 * strength, mu=-0.50 * strength, mask=mask)

    # -- Displace along normals with procedural mask --
    def displace_normal(self, amount, mask=None, recompute_normals=True):
        if mask is None:
            self.co += amount[:, None] * self.no
        else:
            self.co += (amount * mask)[:, None] * self.no
        if recompute_normals:
            self.update_normals()


# ---------------------------------------------------------------------------
# Sculpted 3D Watertight Airfoil Feather Builder
# ---------------------------------------------------------------------------
def build_sculpted_feather_bm(
    bm,
    root,
    direction,
    up_normal,
    length=0.40,
    width_outer=0.024,
    width_inner=0.042,
    thickness_base=0.011,
    thickness_tip=0.0024,
    arch_camber=0.045,
    tip_curl=0.0,
    lateral_curve=0.02,
    twist_deg=0.0,
    n_len=20,
    n_prof=14,
    rachis_height=0.0042,
    barb_amp=0.0014,
    barb_freq=28.0,
    emargination=None,
    notches=None,
    tip_sharpness=0.55,
    seed=1,
    side_sign=1.0,
    layer_uv=None,
):
    """
    Append ONE thick, watertight, richly sculpted 3D feather directly into `bm`.
    - `direction`: longitudinal axis from root toward tip
    - `up_normal`: dorsal (+outward) normal of the feather
    - `side_sign`: +1 for +X wing (outer edge toward leading side), -1 for mirrored
    - `emargination`: optional tuple (t_start, outer_factor, inner_factor) for slotted eagle primary fingers!
    - `notches`: optional list of (t_pos, edge_side [+1/-1], depth_frac, width_t) V-splits along edges
    """
    root = np.asarray(root, dtype=np.float64)
    fwd = np.asarray(direction, dtype=np.float64)
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    up = np.asarray(up_normal, dtype=np.float64)
    up -= np.dot(up, fwd) * fwd
    up /= max(np.linalg.norm(up), 1e-9)
    # Leading / outer-vane axis
    right = np.cross(fwd, up) * side_sign
    right /= max(np.linalg.norm(right), 1e-9)

    rng = np.random.default_rng(seed)
    phase_o = rng.uniform(0.0, 2.0 * np.pi)
    phase_i = rng.uniform(0.0, 2.0 * np.pi)
    twist_rad = math.radians(twist_deg)

    # Profile angles around closed airfoil cross-section (0 = outer edge, pi/2 = dorsal shaft,
    # pi = inner edge, 3pi/2 = ventral shaft)
    # Parameterize cross-section using u_lat in [-1, 1] on top (dorsal) and bottom (ventral)
    n_half = max(n_prof // 2, 4)
    # Dense sampling near center (for crisp rachis shaft!) and edges
    s_vals = np.linspace(-1.0, 1.0, n_half + 1)
    # Blend linear & cosine spacing so edges are bevel-smooth and shaft is crisp
    u_top = 0.65 * s_vals + 0.35 * np.sin(0.5 * np.pi * s_vals)
    u_bot = u_top[-2:0:-1]  # reverse excluding endpoints to form closed loop
    u_loop = np.concatenate([u_top, u_bot])
    is_top = np.concatenate([np.ones(len(u_top), dtype=bool), np.zeros(len(u_bot), dtype=bool)])
    is_edge = np.zeros(len(u_loop), dtype=bool)
    is_edge[0] = True
    is_edge[len(u_top) - 1] = True
    m = len(u_loop)

    rings = []
    t_vals = np.linspace(0.0, 1.0, n_len)

    # Smooth centerline spline with arch camber, tip curl, and lateral sweep
    pts_c = np.zeros((n_len, 3), dtype=np.float64)
    for i, t in enumerate(t_vals):
        # Arch curves dorsal in middle, droops gracefully along length (concave ventral!)
        z_arch = arch_camber * math.sin(t * math.pi)
        # Slotted primary upward aerodynamic tip curl
        z_curl = tip_curl * (max(0.0, (t - 0.42) / 0.58) ** 2.3)
        lat = lateral_curve * (t ** 1.65)
        pts_c[i] = root + fwd * (t * length) + up * (z_arch + z_curl) + right * lat

    tangs = np.zeros_like(pts_c)
    tangs[0] = pts_c[1] - pts_c[0]
    tangs[-1] = pts_c[-1] - pts_c[-2]
    tangs[1:-1] = pts_c[2:] - pts_c[:-2]
    tangs /= np.maximum(np.linalg.norm(tangs, axis=1, keepdims=True), 1e-9)

    for i, t in enumerate(t_vals):
        tg = tangs[i]
        # Base frame along curved centerline
        ri = right - np.dot(right, tg) * tg
        ri /= max(np.linalg.norm(ri), 1e-9)
        ui = np.cross(ri, tg) * side_sign
        ui /= max(np.linalg.norm(ui), 1e-9)

        # Twist smoothly toward tip
        ang = twist_rad * (t ** 1.15)
        ca, sa = math.cos(ang), math.sin(ang)
        r_tw = ca * ri + sa * ui
        u_tw = -sa * ri + ca * ui

        # Vane envelope: widens swiftly after root, stays full, rounds cleanly to tip
        root_env = min(1.0, (t / 0.14) ** 0.55) if t < 0.14 else 1.0
        # Slight belly fullness around t=0.38
        belly = 1.0 + 0.12 * math.sin(t * math.pi)
        tip_t = max(0.0, 1.0 - t)
        if t > 0.72:
            s_tip = (t - 0.72) / 0.28
            tip_env = max(0.025, (1.0 - s_tip ** (1.75 - 0.55 * tip_sharpness)) ** 0.62)
        else:
            tip_env = 1.0

        wo = width_outer * root_env * belly * tip_env
        wi = width_inner * root_env * belly * tip_env

        # Optional eagle primary emargination step (creates iconic separated wingtip fingers!)
        if emargination is not None:
            t_em, f_out, f_in = emargination
            if t > t_em - 0.08:
                se = np.clip((t - (t_em - 0.08)) / 0.16, 0.0, 1.0)
                se = se * se * (3.0 - 2.0 * se)
                wo *= (1.0 - se) + se * f_out
                wi *= (1.0 - se) + se * f_in

        # Optional V-notches (weathered parted barbs along margin)
        if notches:
            for (nt, nside, ndepth, nw) in notches:
                dt = abs(t - nt)
                if dt < nw:
                    cut = (1.0 - dt / nw) ** 1.4 * ndepth
                    if nside > 0:
                        wo *= (1.0 - cut)
                    else:
                        wi *= (1.0 - cut)

        # Prevent degenerate endpoints
        scale_end = 0.22 if i == 0 else (0.14 if i == n_len - 1 else 1.0)
        wo *= scale_end
        wi *= scale_end

        th = thickness_base * ((1.0 - t) ** 0.75) + thickness_tip * (t ** 0.75)
        if i == n_len - 1:
            th *= 0.35

        rh = rachis_height * ((1.0 - 0.85 * t) ** 1.1)
        # Subtle cross-sectional pillow cup (convex dorsal, gently concave ventral!)
        cup = 0.11 * (wo + wi) * math.sin(max(0.05, t) * math.pi * 0.88)

        bm_ring = []
        for k in range(m):
            u = u_loop[k]  # -1 = inner vane edge, 0 = shaft, +1 = outer vane edge
            au = abs(u)
            lat_pos = u * wo if u >= 0.0 else u * wi

            # Airfoil thickness profile (full near shaft, crisp beveled edge)
            vane_th = th * math.sqrt(max(0.0, 1.0 - (au ** 2.6)))
            # Central sculpted rachis (quill shaft) ridge
            shaft_w = math.exp(-((au / 0.16) ** 2))
            # Diagonal barb striations sweeping outward-toward-tip at ~32 degrees
            ph = phase_o if u >= 0.0 else phase_i
            barb_coord = barb_freq * (t * 1.15 - 0.32 * au) + ph
            barb_wave = (0.65 * math.sin(barb_coord) + 0.35 * math.sin(2.0 * barb_coord + 0.8))
            barb_env = math.sin(min(1.0, max(0.0, (au - 0.08) / 0.86)) * math.pi) * math.sin(t * math.pi)
            barb_d = barb_amp * barb_wave * barb_env

            # Subtle cup profile across width
            cup_z = -cup * (au ** 1.8)

            if is_edge[k]:
                z_off = cup_z
            elif is_top[k]:
                z_off = cup_z + 0.55 * vane_th + rh * shaft_w + barb_d
            else:
                # Ventral side: slightly indented shaft sulcus flanked by soft cushions
                z_off = cup_z - 0.45 * vane_th - 0.22 * rh * shaft_w - 0.55 * barb_d

            # Tiny organic micro-ripple so feather isn't machine-perfect
            micro = 0.0009 * math.sin(t * 17.0 + seed * 2.3) * (au ** 1.2)
            p = pts_c[i] + r_tw * lat_pos + u_tw * (z_off + micro)
            bm_ring.append(bm.verts.new((float(p[0]), float(p[1]), float(p[2]))))
        rings.append(bm_ring)

    # Create quad faces
    new_faces = []
    for i in range(n_len - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(m):
            kn = (k + 1) % m
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.smooth = True
            new_faces.append(f)

    # Close root & tip cleanly
    c0 = np.mean([[v.co.x, v.co.y, v.co.z] for v in rings[0]], axis=0)
    v0 = bm.verts.new((float(c0[0]), float(c0[1]), float(c0[2])))
    for k in range(m):
        kn = (k + 1) % m
        f = bm.faces.new((rings[0][kn], rings[0][k], v0))
        f.smooth = True
        new_faces.append(f)

    c1 = np.mean([[v.co.x, v.co.y, v.co.z] for v in rings[-1]], axis=0)
    v1 = bm.verts.new((float(c1[0]), float(c1[1]), float(c1[2])))
    for k in range(m):
        kn = (k + 1) % m
        f = bm.faces.new((rings[-1][k], rings[-1][kn], v1))
        f.smooth = True
        new_faces.append(f)

    if layer_uv is not None:
        # Store (t_along_feather, abs_u_lateral) in UV map for subtle base-to-tip shading
        for i in range(n_len - 1):
            t0, t1 = float(t_vals[i]), float(t_vals[i + 1])
            for k in range(m):
                kn = (k + 1) % m
                f = new_faces[i * m + k]
                uvs = [(t0, abs(float(u_loop[k]))),
                       (t0, abs(float(u_loop[kn]))),
                       (t1, abs(float(u_loop[kn]))),
                       (t1, abs(float(u_loop[k])))]
                for lp, uv in zip(f.loops, uvs):
                    lp[layer_uv].uv = uv

    return new_faces
