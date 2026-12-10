---
name: blender-rigging
description: >-
  Full anatomical multi-bone armature rigging, fast vectorized skin weighting, and
  natural physics-driven posing/animation for Blender via Blender MCP. Use ONLY when
  the user explicitly asks to rig, add bones/skeleton, weight-paint, or animate an
  existing Blender model. Do NOT activate for static modeling/sculpting requests,
  and do NOT render or export videos/MP4 unless explicitly requested.
---

# Blender Anatomical Rigging & Secondary Motion

Build real, layered anatomical skeletons with exact zero-shear skin weights — **never** lazy 2–3 bone toy rigs.

## Scope Guardrails

* **Explicit requests only**: Only run rigging when the user asks to bind bones/skeleton, pose, or animate. Never rig automatically during a pure modeling task.
* **No video export**: Do NOT render or export animation videos/MP4 unless the user explicitly asks.

## Reusable Helper Utilities

Import [rig_utils.py](./scripts/rig_utils.py) inside `execute_blender_code` (add its parent directory to `sys.path`):

* `extract_mesh_islands(obj, uv_name)` — fast Union-Find connected-component extraction + normalized root-to-tip `uv_t` in `[0, 1]`
* `dist_to_segment`, `normalize_top_k`, `write_vertex_groups_fast` (quantized `0.004` buckets; binds 300k+ verts in `<1s`)
* `add_edit_bone`, `bone_align_z`, `set_armature_modifier`, `rigid_bone_parent`
* `print_bone_axes` — verifies world-space local `(X, Y, Z)` axes before posing
* `solve_2bone_ik_plane`, `bone_euler_for_world_dir` — analytical foot/hand pinning IK

## Workflow

### 1. Inspect Meshes & Rest Pose First
* Check vertex counts, existing root-to-tip UV maps (e.g., `FeatherUV`), connected islands, and bounding boxes.
* If the sculpted rest pose already has an asymmetric turn/tilt (e.g., a pre-turned head), align those bones' rest local frames (`head`, `tail`, `z_hint`) to match the baked orientation exactly so hinges (like `Jaw`) open cleanly along their true midline.

### 2. Build a Complete, Layered Anatomical Armature
* Include full functional anatomy appropriate to the subject:
  * **Controls**: `Root`, `COG` (`use_deform = False`)
  * **Core & Head**: segmented `Spine_*`, breathing/muscle accent bone (e.g., `Chest_Keel`), multi-segment `Neck_01..03`, `Head`, `Jaw`, `Eye_L/R`, collar/ruff/ear/mane secondary bones
  * **Limbs & Extremities**: girdle (`Clavicle`/`Shoulder`), upper, lower, wrist/hand/tip, multi-segment fingers/toes (e.g., 2+ phalanges per toe)
  * **Secondary Articulated Chains** (for birds/creatures): individual 2-bone (`Base` + `Tip`) chains aligned directly to major flight feathers, tail feathers, fins, horns/tassels, or wing flaps (e.g., `Alula`)
* Organize bones into color-coded Blender 5.x `arm_data.collections` (`eb.color.palette = "THEME01".."THEME10"`), set `display_type = "STICK"` (or `"OCTAHEDRAL"`), `show_in_front = False` by default, and set every pose bone's `rotation_mode = "XYZ"`.
* Always set deterministic bone roll via `bone_align_z()` aligned to the anatomical bend plane (e.g., dorsal normal `N_dorsal` on wings/feathers so `+rot_x` consistently bends upward on both `L` and `R`).

### 3. Exact Vectorized Skin Weighting (Skip Fragile `ARMATURE_AUTO` on Multi-Island Sculpts)
* **Rigid parts** (eyes, upper beak, lower mandible, tongue, teeth, solid armor): use `rigid_bone_parent()` (`parent_type = 'BONE'`). Crucial for eyes with `TexCoord.Object` procedural shaders so irises/pupils never swim.
* **Disconnected overlapping islands** (feathers, scales, hair locks, claws): use `extract_mesh_islands()` and assign rigid-cross-section, axial root-to-tip weights (`t` in `[0, 1]`) so overlapping pieces never shear or fuse like taffy. Bind claws/talons 100% rigidly to their distal tip bone.
* **Continuous body meshes**: assign domain-separated, side-isolated (`x * side > 0`) Gaussian capsule weights (`dist_to_segment` + `normalize_top_k(..., k=4)`), so opposite limbs never cross-pull.
* Always enable `use_deform_preserve_volume = True` on every `ARMATURE` modifier and keep it at the **top** of the modifier stack.
* Verify health immediately via `get_scene_info(fields=['weights'])` (confirm **0 unweighted vertices** on every deforming mesh) and visually inspect bone alignment with `look(shading='xray')`.

### 4. Mandatory Axis Audit (Before Posing or Animating)
* Always call `print_bone_axes(arm, representative_bones)` before writing any Euler rotations.
* **Vertical-bone trap**: Bones growing vertically (like `Neck_01..03` or upright spines) twist/yaw around **local `Y`**, while **local `Z` is lateral roll/tilt**. Never write yaw into a vertical bone's `Z` axis (that cocks the head sideways!).
* For horizon-level head stabilization (gimbal gaze), solve `Head`'s rotation matrix in world space directly against the forward-kinematics rotation of its parent neck bone, and verify printed `head_yaw`, `body_yaw`, `head_roll`, and lateral neck shift across sampled frames.
* On curved travel paths, derive `COG` yaw and banking roll directly from the trajectory's true velocity tangent and curvature (`atan2(dx, dfwd)`) so the body never crabs sideways.

### 5. Natural Secondary Motion & Wind Flutter (When Animation Is Requested)
* On Blender 5.x, `action.fcurves` is replaced by layered/slotted actions; insert animation cleanly with `keyframe_insert(...)`.
* Include anticipation (crouch/lean before launch), asymmetric power vs. recovery stroke waveforms, progressive kinematic phase lag (`root → mid → tip → feather base → feather tip`), subtle left/right asymmetry, and per-feather independent turbulence.
* **Grounded foot pinning**: Use `solve_2bone_ik_plane()` during grounded idle/crouch/push-off (keep idle breathing `ΔZ <= 0` so nearly straight legs don't lift off the ground), and print millimeter drift to confirm sub-millimeter pinning (`< 1 mm`).
* **Mesh-level wind flutter on thin double-sided geometry** (feathers, fur cards, leaves, cloth):
  * Write a `Wind_Flutter` vertex group (`t ** 1.8..2.1`, strictly `0.0` at roots so nothing detaches).
  * Stack `DISPLACE` modifiers **after** `ARMATURE`, driven by a moving `Wind_Field_Empty` with a 3D `CLOUDS` texture set to **`cloud_type = 'COLOR'`**, **`direction = 'RGB_TO_XYZ'`**, **`space = 'GLOBAL'`** (never `direction = 'NORMAL'`, which inflates/deflates double-sided meshes).
  * Modulate strength dynamically with airspeed and stroke downwash gusts.

### 6. Verification
* Test extreme poses and check multi-frame strips + close-ups via `look` (verify zero tearing, zero ground/base clipping, zero seam pokes, clean eye gaze, and symmetric level head alignment).
* Reset to Frame 1 (or rest pose for static rigs) and save the `.blend` file.
