---
name: blender-code-sculpt
description: >-
  Code-assisted high-resolution 3D sculpting and lightweight lookdev workflow for
  Blender via Blender MCP. Use ONLY when the user asks to model or sculpt a 3D
  creature, character, statue, organic asset, or detailed prop in Blender. Handles
  modeling, sculpting, surface cavity shading, and lightweight viewport/EEVEE setup
  only — do NOT add armatures/rigging, animation, or export videos unless explicitly
  requested.
---

# Blender Code-Assisted Sculpting

Use a high-resolution voxel-sculpting workflow driven by vectorized NumPy 3D brush kernels instead of stacking raw primitives (cubes, spheres, cylinders, cones).

## Scope Guardrails

* **Modeling & lookdev only**: Do NOT create armatures, skin weights, or animation automatically. Leave the asset cleanly structured for optional future rigging.
* **No video export**: Do NOT render or export animation videos/MP4 unless the user explicitly asks.
* **Real geometry first**: Primary silhouette and fine relief (feather barbs, scales, brow creases, eyelids, nostrils, wrinkles, rock fractures) must come from actual 3D geometry — never fake heavy detail with Bump maps alone.

## Reusable Helper Engine

Import [sculpt_engine.py](./scripts/sculpt_engine.py) directly inside `execute_blender_code` (add its parent directory to `sys.path`) instead of rewriting brush math:

* **Noise & curves**: `noise3d`, `fbm3d`, `ridged_fbm3d`, `catmull_rom_chain`
* **Organic loft blockout**: `make_loft_object`, `make_profile_tube` (supports custom radial `shape_fn` and rounded `cap_domes` for clean VDB union)
* **Remesh & smooth**: `voxel_remesh` (OpenVDB `VOXEL`), `apply_corrective_smooth`, `apply_laplacian_smooth`, `apply_sculpt_mesh_filter` (native Blender Sculpt Mode filter)
* **3D brush canvas (`SculptCanvas`)**: `draw_stroke`, `clay_strip`, `inflate_stroke`, `crease_stroke`, `pinch_stroke`, `grab`, `flatten_plane` (`both`/`scrape`/`fill`), `carve_cavity`, `taubin_smooth` (volume-preserving), `smooth_region`, `displace_normal` — all vectorized with optional `mirror_x=True`
* **Thick 3D feather/blade builder**: `build_sculpted_feather_bm` (watertight double-sided airfoil blades with rachis shaft, diagonal barbs, emargination notches, V-splits, and root-to-tip `FeatherUV`)

## Workflow

### 1. Plan & Check Live Blender
* Call `get_addon_status` and `get_scene_info` once at the start.
* Inspect Blender enums dynamically (never hardcode localized node names or unverified enum values). On Blender 5.x, use `mesh.attributes` instead of removed `mesh.color_attributes`.
* Define a shared coordinate system (`+X` left/viewer-right, `-Y` front, `+Z` up), canonical skeleton/armature splines, and contact anchors so separate parts align seamlessly.

### 2. Split into Anatomical Subtools
* Separate crisp material/anatomical boundaries into distinct objects (e.g., head/neck, upper beak, lower mandible, eyeballs, torso/limbs, layered wings, tail, legs, claws/talons, base rock).
* For high-detail overlapping parts (feathers, scales, fur tufts, collar hackles, armor plates), build **thick, watertight, double-sided 3D islands** (never zero-thickness planes).
* Write a normalized root-to-tip parameter (`t` in `[0, 1]`, `0` = root, `1` = tip) into a UV map (e.g., `FeatherUV`) on every island so shading and any future rigging stay clean.
* Recalculate outward normals (`bmesh.ops.recalc_face_normals`) after assembling multi-island `bmesh` objects.

### 3. Two-Stage Voxel Sculpting
* **Stage A (Primary forms)**: Build smooth spline-lofted anatomical volumes, join, run `voxel_remesh` at medium density + `apply_corrective_smooth`, then sculpt major planes, cavities, bony ridges, and muscle flow with `SculptCanvas`.
* **Stage B (Fine detail)**: Run a finer `voxel_remesh` (allocate tightest voxel size to focal parts like the head/face/beak/hands/claws, coarser to large torso/base), run a light native Sculpt Smooth pass, then carve layered imbricated plumage/scales/wrinkles/strata + subtle organic noise, finishing with 1 light `taubin_smooth` iteration.
* Keep overall scene vertex budget responsive (typically 150k–450k verts total unless the user asks for higher).
* Watch displacement masks carefully so height cutoffs (e.g., masking a neck insertion plug) do not accidentally zero out raised limbs/wings above that `Z` level; check side/pocket islands so tips do not poke through adjacent folds.

### 4. Exact Grounding & Contact
* Finalize the base/ground object first with a strictly flat bottom seated at `Z = 0.0`.
* Use `base_obj.ray_cast()` to conform feet, toes, claws, or resting props directly onto the finalized surface (slightly compressing soft contact pads inward to guarantee zero floating gaps).

### 5. Solid White-Model Verification Loop
* After each major subtool (head → torso → appendages/wings → feet & base), deselect all objects (to avoid orange selection outlines hiding seams) and inspect with `look(mode='angles', shading='solid')` from multiple sides plus tight close-ups.
* Fix proportion, seam, overlap, and contact issues in pure `solid` mode before creating materials.

### 6. Cavity-Enhanced Materials & Lightweight Lighting
* Look up shader nodes by `type` (e.g., `next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")`), never by name.
* Bake a true per-vertex geometric curvature `FLOAT` `POINT` attribute (`SculptCavity`: `0` = groove, `0.5` = flat, `1` = ridge) using `(co - laplacian_smooth_co) · vertex_normal / mean_edge` through `0.5 + 0.5 * tanh(x * gain)`. Drive color/roughness with `SculptCavity` blended with `ShaderNodeAmbientOcclusion` (`samples = 4`).
* For realistic glossy eyes, avoid low-poly face-index pupil circles; drive iris, limbal ring, and jet-black pupil via a sharp `ShaderNodeValToRGB` on `dot(normalize(Object - eye_center), gaze_dir)`.
* Keep organic matte surfaces (feathers, fur, skin, stone) natural: low tinted `Sheen` (default white sheen washes out dark colors) and low/zero `Coat` to avoid plastic specular dots.
* Always include a standby unpainted clay material (`Mat_SculptClay_Studio`, `use_fake_user = True`).
* Use **lightweight `BLENDER_EEVEE`** by default to avoid lagging the user's machine: `use_raytracing = False`, 2–3 clean area lights with **shadow casting enabled only on the primary key light**, `taa_render_samples = 12–16` for previews, and leave the idle viewport in `SOLID` or `MATERIAL` mode.
* Parent all sculpted objects under one root Empty (`<Subject>_Sculpt_Root`), verify in `look(shading='rendered')` (checking exposure so whites don't clip and darks stay readable), and save the `.blend` file cleanly.
