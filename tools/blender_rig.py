"""Process video, stage 3: the calibrated rig in 3D (run inside Blender; Cycles, no text).

The three phones at their calibrated poses, each one's dot board (its background plane, the image's footprint on it), the
reconstruction box, the speaker (visual hull -> smooth mesh), and rays: a grid of each camera's pixels that cross the box,
drawn from the phone to its board (growing), the part inside the box brightening (that is where the breath bends them).
The view eases from a wide shot behind the phones to a 3/4 view of the box.

  blender -b -P tools/blender_rig.py -- CAMERAS_JSON HULL_VDB HULL_META OUT_PREFIX [--frames 0 1 ...] [--n_frames 180]
          [--size 1920 1080] [--samples 48] [--device CPU|GPU] [--gpu 0] [--threads 16] [--grid 9]

HULL_VDB / HULL_META: a vdb_frame.py export's hull_####.vdb and its meta.json (for the grid origin, Blender frame).
World (calib, y down) -> Blender (X, Y, Z) = (x, z, -y).
"""
import json, math, os, sys, time
import bpy, numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("cameras"); ap.add_argument("hull_vdb"); ap.add_argument("hull_meta")
ap.add_argument("out"); ap.add_argument("--frames", type=int, nargs="*", default=None)
ap.add_argument("--n_frames", type=int, default=180); ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
ap.add_argument("--samples", type=int, default=48); ap.add_argument("--device", default="CPU")
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--grid", type=int, default=7, help="rays per camera = grid x grid")
ap.add_argument("--box_center", type=float, nargs=3, default=[0.0, -0.146, 6.065])
ap.add_argument("--box_size", type=float, nargs=3, default=[1.0, 1.2, 1.0])
ap.add_argument("--mouth", type=float, nargs=3, default=[0.018, 0.073, 5.741])
a = ap.parse_args(argv)
NF = a.n_frames
TINT = {"L": (1.0, 0.66, 0.56), "C": (1.0, 0.93, 0.82), "R": (0.70, 0.66, 1.0)}
START = {"L": 0.08, "C": 0.14, "R": 0.20}                      # ray growth start (fraction of the clip), per camera


def B(p):                                                       # world (y down) -> Blender (Z up)
    return Vector((p[0], p[2], -p[1]))


# ---------------------------------------------------------------- geometry from the calibration
C = json.load(open(a.cameras))["cameras"]
lo_b = np.array(a.box_center) - 0.5 * np.array(a.box_size); hi_b = np.array(a.box_center) + 0.5 * np.array(a.box_size)
rig = {}
for n, c in C.items():
    R = np.array(c["R"]); t = np.array(c["t"]); o = -R.T @ t
    W, H = c["image_size"]; fx, fy, cx, cy = c["fx"], c["fy"], c["cx"], c["cy"]
    bp = c["background_plane"]; p0 = np.array(bp["point_world_m"]); nn = np.array(bp["normal_world"])

    def ray(u, v):
        d = R.T @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0]); d /= np.linalg.norm(d)
        s = (p0 - o) @ nn / (d @ nn)
        return d, o + s * d
    corners = [ray(u, v)[1] for u, v in ((0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1))]
    # pixel grid over the box's image footprint
    P = np.array([[x, y, z] for x in (lo_b[0], hi_b[0]) for y in (lo_b[1], hi_b[1]) for z in (lo_b[2], hi_b[2])])
    q = (R @ P.T).T + t; uu = fx * q[:, 0] / q[:, 2] + cx; vv = fy * q[:, 1] / q[:, 2] + cy
    u0, u1 = max(0, uu.min()), min(W - 1, uu.max()); v0, v1 = max(0, vv.min()), min(H - 1, vv.max())
    rays = []
    for u in np.linspace(u0 + 0.06 * (u1 - u0), u1 - 0.06 * (u1 - u0), a.grid):
        for v in np.linspace(v0 + 0.06 * (v1 - v0), v1 - 0.06 * (v1 - v0), a.grid):
            d, end = ray(u, v)
            inv = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d); t1, t2 = (lo_b - o) * inv, (hi_b - o) * inv
            tn, tf = np.minimum(t1, t2).max(), np.maximum(t1, t2).min()
            if tf > tn > 0:
                rays.append((o, end, o + tn * d, o + tf * d))
    rig[n] = dict(o=o, corners=corners, rays=rays)
    print(n, len(rays), "rays", flush=True)

# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = "CYCLES"
if a.device == "GPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "HIP"; prefs.get_devices()
    hips = [d for d in prefs.devices if d.type == "HIP" and "Radeon" in d.name]
    for d in prefs.devices:
        d.use = False
    hips[a.gpu].use = True; S.cycles.device = "GPU"
else:
    S.cycles.device = "CPU"; S.render.threads_mode = "FIXED"; S.render.threads = a.threads
S.cycles.samples = a.samples; S.cycles.use_denoising = True; S.cycles.denoiser = "OPENIMAGEDENOISE"
S.cycles.max_bounces = 4
S.render.resolution_x, S.render.resolution_y = a.size; S.render.resolution_percentage = 100
S.view_settings.view_transform = "Standard"
S.render.image_settings.file_format = "PNG"; S.render.image_settings.color_depth = "8"
world = bpy.data.worlds.new("w"); world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
S.world = world
S.frame_start, S.frame_end = 0, NF - 1


def emission(name, color, keys):
    """Emission material whose strength follows keys [(frame, strength), ...]."""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1); nt.links.new(e.outputs[0], out.inputs["Surface"])
    for f, s in keys:
        e.inputs["Strength"].default_value = s; e.inputs["Strength"].keyframe_insert("default_value", frame=f)
    return m


def polyline(name, segs, radius, mat):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 2
    cu.use_fill_caps = True
    for p, q in segs:
        sp = cu.splines.new("POLY"); sp.points.add(1)
        sp.points[0].co = (*B(p), 1); sp.points[1].co = (*B(q), 1)
    ob = bpy.data.objects.new(name, cu); S.collection.objects.link(ob); cu.materials.append(mat)
    return ob


def ease(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)


F = lambda x: int(round(x * (NF - 1)))
for n, r in rig.items():
    col = TINT[n]; s0 = START[n]
    # phone: a small glowing dot; board: faint plane + outline; frustum: faint edges to the board corners
    sph = bpy.data.objects.new(f"phone_{n}", bpy.data.meshes.new(f"phone_{n}"))
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.035); bm.to_mesh(sph.data); bm.free()
    sph.location = B(r["o"]); S.collection.objects.link(sph)
    sph.data.materials.append(emission(f"phone_m_{n}", col, [(0, 0.0), (F(0.05), 6.0)]))
    me = bpy.data.meshes.new(f"board_{n}"); me.from_pydata([tuple(B(p)) for p in r["corners"]], [], [(0, 1, 2, 3)])
    bo = bpy.data.objects.new(f"board_{n}", me); S.collection.objects.link(bo)
    bo.data.materials.append(emission(f"board_m_{n}", (0.55, 0.55, 0.58), [(0, 0.0), (F(0.06), 0.025)]))
    cs = r["corners"]
    polyline(f"board_edge_{n}", [(cs[i], cs[(i + 1) % 4]) for i in range(4)], 0.004,
             emission(f"edge_m_{n}", col, [(0, 0.0), (F(0.06), 0.8)]))
    fr = polyline(f"frustum_{n}", [(r["o"], p) for p in cs], 0.0025, emission(f"fr_m_{n}", col, [(0, 0.0), (F(0.06), 0.35)]))
    # rays: grow from the phone to the board, then dim a little once the box segments light up
    ro = polyline(f"rays_{n}", [(o, e) for o, e, _, _ in r["rays"]], 0.0028,
                  emission(f"ray_m_{n}", col, [(F(s0), 1.2), (F(0.55), 1.2), (F(0.70), 0.45)]))
    cu = ro.data
    cu.bevel_factor_mapping_end = "SPLINE"
    for f, v in ((0, 0.0), (F(s0), 0.0), (F(s0 + 0.32), 1.0)):
        cu.bevel_factor_end = v; cu.keyframe_insert("bevel_factor_end", frame=f)
    for fc in (cu.animation_data.action.fcurves if hasattr(cu.animation_data.action, "fcurves") else []):
        for k in fc.keyframe_points:
            k.interpolation = "SINE"
    polyline(f"inbox_{n}", [(i0, i1) for _, _, i0, i1 in r["rays"]], 0.0035,
             emission(f"inbox_m_{n}", col, [(0, 0.0), (F(0.50), 0.0), (F(0.68), 1.3)]))

# reconstruction box (wireframe)
cn = [np.array([x, y, z]) for x in (lo_b[0], hi_b[0]) for y in (lo_b[1], hi_b[1]) for z in (lo_b[2], hi_b[2])]
edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(cn[i] - cn[j]) > 1e-6) == 1]
polyline("box", [(cn[i], cn[j]) for i, j in edges], 0.003, emission("box_m", (1.0, 0.95, 0.88), [(0, 0.0), (F(0.40), 0.0), (F(0.55), 1.0)]))

# speaker: hull -> smooth matte mesh, softly lit
HM = json.load(open(a.hull_meta))
hv = bpy.data.volumes.new("hull"); hv.filepath = a.hull_vdb; hv.grids.load()
hvo = bpy.data.objects.new("hull_vol", hv); S.collection.objects.link(hvo); hvo.hide_render = True; hvo.hide_viewport = True
head = bpy.data.objects.new("head", bpy.data.meshes.new("head")); S.collection.objects.link(head)
mod = head.modifiers.new("mesh", "VOLUME_TO_MESH"); mod.object = hvo; mod.grid_name = "hull"; mod.threshold = 0.5
mod.use_smooth_shade = True
sm = head.modifiers.new("smooth", "SMOOTH"); sm.factor = 1.0; sm.iterations = 40
hm = bpy.data.materials.new("skin"); hm.use_nodes = True
bsdf = hm.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Base Color"].default_value = (0.22, 0.22, 0.24, 1)
bsdf.inputs["Roughness"].default_value = 0.8; bsdf.inputs["Specular IOR Level"].default_value = 0.1
head.data.materials.append(hm); hv.materials.append(hm)
head.material_slots[0].link = "OBJECT"; head.material_slots[0].material = hm
mouth = B(a.mouth)
ld = bpy.data.lights.new("key", "AREA"); ld.energy = 400; ld.size = 1.5; ld.color = (1.0, 0.95, 0.9)
lo_ = bpy.data.objects.new("key", ld); S.collection.objects.link(lo_)
lo_.location = mouth + Vector((-1.2, -1.6, 1.8)); lo_.rotation_euler = (mouth - lo_.location).to_track_quat("-Z", "Y").to_euler()

# camera path: wide behind the phones -> 3/4 front-left of the box
cam_d = bpy.data.cameras.new("cam"); cam_d.sensor_fit = "VERTICAL"; cam_d.lens_unit = "FOV"; cam_d.clip_start = 0.05
cam_d.clip_end = 50
cam = bpy.data.objects.new("cam", cam_d); S.collection.objects.link(cam); S.camera = cam
E0, T0, V0 = B([-4.3, -4.6, 0.3]), B([0.25, 0.0, 3.3]), 44.0          # high, front-left: the whole triangle
bc = B(a.box_center)
E1, T1, V1 = bc + Vector((-2.5, -3.4, 0.75)), bc + Vector((0, 0, -0.12)), 31.0


def view(k):
    u = ease((k / (NF - 1) - 0.30) / 0.70)
    eye = E0.lerp(E1, u); tgt = T0.lerp(T1, u)
    eye = eye + Vector((0, 0, 0.6 * math.sin(math.pi * u)))           # a gentle arc
    f = (tgt - eye).normalized(); r = f.cross(Vector((0, 0, 1))).normalized(); up = r.cross(f)
    cam.matrix_world = Matrix.Translation(eye) @ Matrix(((r.x, up.x, -f.x), (r.y, up.y, -f.y), (r.z, up.z, -f.z))).to_4x4()
    cam_d.angle_y = math.radians(V0 + (V1 - V0) * u)


frames = a.frames if a.frames is not None else list(range(NF))
os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
for k in frames:
    t0 = time.time()
    S.frame_set(k); view(k)
    S.render.filepath = f"{a.out}_{k:04d}.png"
    bpy.ops.render.render(write_still=True)
    print(f"frame {k} {time.time() - t0:.1f} s", flush=True)
