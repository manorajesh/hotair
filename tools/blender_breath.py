"""Path-traced breath in Blender Cycles from vdb_frame.py's export (run inside Blender):

  blender -b -P tools/blender_breath.py -- EXPORT_DIR OUT_PREFIX [--frames 0 1 ...] [--samples 256] [--gpu 0]
          [--density 60] [--aniso 0.4] [--color 1 0.9 0.84] [--key 600] [--rim 900] [--fill 40] [--bounces 16]

Each frame's breath density becomes an OpenVDB grid (written next to the export, `breath_####.vdb`) rendered as a
Principled Volume (white-ish scattering medium, Henyey-Greenstein anisotropy) with full multiple scattering
(volume bounces), lit by area lights: a warm key from above-front, a cool rim from behind (forward scattering gives the
bright edges of steam), a weak fill. The speaker is the visual hull turned into a smooth mesh (Volume to Mesh), dark
matte. Background black. Denoised with OpenImageDenoise.
"""
import json, math, os, sys
import bpy, numpy as np
import openvdb as vdb
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("export"); ap.add_argument("out")
ap.add_argument("--frames", type=int, nargs="*", default=None); ap.add_argument("--samples", type=int, default=256)
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--density", type=float, default=60.0)
ap.add_argument("--aniso", type=float, default=0.4); ap.add_argument("--color", type=float, nargs=3, default=[1.0, 0.9, 0.84])
ap.add_argument("--key", type=float, default=600.0); ap.add_argument("--rim", type=float, default=900.0)
ap.add_argument("--fill", type=float, default=40.0); ap.add_argument("--bounces", type=int, default=16)
ap.add_argument("--exposure", type=float, default=-2.0); ap.add_argument("--step", type=float, default=1.0)
ap.add_argument("--stereo", action="store_true", help="red/cyan anaglyph (Blender stereo: off-axis cameras 65 mm apart, "
                "converging on the view target)")
ap.add_argument("--size", type=int, nargs=2, default=None, help="override the export's image size (e.g. 1920 1080)")
ap.add_argument("--vfov", type=float, default=None, help="override the export's vertical field of view (deg)")
ap.add_argument("--video", action="store_true", help="also encode OUT_PREFIX.mp4 from the frames (ffmpeg)")
a = ap.parse_args(argv)
M = json.load(open(os.path.join(a.export, "meta.json")))
frames = a.frames if a.frames is not None else list(range(M["frames"]))


def write_vdb(arr, meta, path, name):
    g = vdb.FloatGrid(); g.name = name
    g.copyFromArray(np.ascontiguousarray(arr.astype(np.float32)), tolerance=1e-3)
    v = meta["vox"]; o = meta["origin"]
    g.transform = vdb.createLinearTransform([[v, 0, 0, 0], [0, v, 0, 0], [0, 0, v, 0], [o[0], o[1], o[2], 1]])
    tmp = f"{path[:-4]}.{os.getpid()}.tmp.vdb"; vdb.write(tmp, grids=[g]); os.replace(tmp, path)   # atomic (parallel jobs)


# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "HIP"; prefs.get_devices()
hips = [d for d in prefs.devices if d.type == "HIP" and "Radeon" in d.name]
for d in prefs.devices:
    d.use = False
hips[a.gpu].use = True
S.cycles.device = "GPU"
S.cycles.samples = a.samples; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = 0.01
S.cycles.use_denoising = True; S.cycles.denoiser = "OPENIMAGEDENOISE"
S.cycles.max_bounces = a.bounces; S.cycles.volume_bounces = a.bounces; S.cycles.diffuse_bounces = 4
S.cycles.transparent_max_bounces = 16; S.cycles.volume_step_rate = a.step
S.render.resolution_x, S.render.resolution_y = a.size or M["size"]; S.render.resolution_percentage = 100
S.render.film_transparent = False
S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Base Contrast"; S.view_settings.exposure = a.exposure
S.render.image_settings.file_format = "PNG"; S.render.image_settings.color_depth = "8"
world = bpy.data.worlds.new("w"); world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
S.world = world

# breath volume + material
vol = bpy.data.volumes.new("breath"); breath = bpy.data.objects.new("breath", vol); S.collection.objects.link(breath)
mat = bpy.data.materials.new("gas"); mat.use_nodes = True
nt = mat.node_tree; nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial"); pv = nt.nodes.new("ShaderNodeVolumePrincipled")
pv.inputs["Color"].default_value = (*a.color, 1); pv.inputs["Density"].default_value = a.density
pv.inputs["Anisotropy"].default_value = a.aniso; pv.inputs["Density Attribute"].default_value = "density"
nt.links.new(pv.outputs["Volume"], out.inputs["Volume"]); vol.materials.append(mat)

# speaker: hull volume -> smooth mesh
hv = bpy.data.volumes.new("hull"); hvo = bpy.data.objects.new("hull_vol", hv); S.collection.objects.link(hvo)
hvo.hide_render = True; hvo.hide_viewport = True
head = bpy.data.objects.new("head", bpy.data.meshes.new("head")); S.collection.objects.link(head)
mod = head.modifiers.new("mesh", "VOLUME_TO_MESH"); mod.object = hvo; mod.grid_name = "hull"; mod.threshold = 0.5
mod.adaptivity = 0.0; mod.use_smooth_shade = True
sm = head.modifiers.new("smooth", "SMOOTH"); sm.factor = 1.0; sm.iterations = 40
hm = bpy.data.materials.new("skin"); hm.use_nodes = True
bsdf = hm.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Base Color"].default_value = (0.012, 0.012, 0.014, 1)
bsdf.inputs["Roughness"].default_value = 0.7; bsdf.inputs["Specular IOR Level"].default_value = 0.08   # matte: the lights are strong (the gas needs them)
head.data.materials.append(hm); hv.materials.append(hm)
head.material_slots[0].link = "OBJECT"; head.material_slots[0].material = hm      # applies to the generated mesh

# camera
cam_d = bpy.data.cameras.new("cam"); cam_d.sensor_fit = "VERTICAL"; cam_d.lens_unit = "FOV"
cam_d.angle_y = math.radians(a.vfov or M["vfov"])
if a.stereo:
    S.render.use_multiview = True; S.render.views_format = "STEREO_3D"
    cam_d.stereo.convergence_mode = "OFFAXIS"; cam_d.stereo.interocular_distance = 0.065
    S.render.image_settings.views_format = "STEREO_3D"
    S.render.image_settings.stereo_3d_format.display_mode = "ANAGLYPH"
    S.render.image_settings.stereo_3d_format.anaglyph_type = "RED_CYAN"
cam_d.clip_start = 0.05; cam_d.clip_end = 20
cam = bpy.data.objects.new("cam", cam_d); S.collection.objects.link(cam); S.camera = cam


def place_camera(c):
    eye, tgt, up = Vector(c["eye"]), Vector(c["target"]), Vector(c["up"])
    f = (tgt - eye).normalized(); r = f.cross(up).normalized(); u = r.cross(f)
    R = Matrix(((r.x, u.x, -f.x), (r.y, u.y, -f.y), (r.z, u.z, -f.z)))
    cam.matrix_world = Matrix.Translation(eye) @ R.to_4x4()
    cam_d.stereo.convergence_distance = (tgt - eye).length              # zero parallax at the view target
    return eye, tgt, f, r, u


def area(name, power, color, size, loc, aim):
    ld = bpy.data.lights.new(name, "AREA"); ld.energy = power; ld.color = color; ld.size = size
    lo = bpy.data.objects.new(name, ld); S.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return lo


eye, tgt, f, r, u = place_camera(M["cams"][frames[0]])
up_w = Vector((0, 0, 1))
key = area("key", a.key, (1.0, 0.93, 0.85), 0.8, tgt + 1.6 * up_w - 1.2 * f + 0.9 * r, tgt)        # above, camera side
rim = area("rim", a.rim, (0.80, 0.86, 1.0), 1.0, tgt + 0.9 * up_w + 1.8 * f - 0.6 * r, tgt)        # behind: rim light
fill = area("fill", a.fill, (0.9, 0.9, 1.0), 2.0, tgt - 0.3 * up_w - 2.0 * f - 1.0 * r, tgt)        # low front fill
lights = [(key, 1.6 * up_w - 1.2 * f + 0.9 * r), (rim, 0.9 * up_w + 1.8 * f - 0.6 * r), (fill, -0.3 * up_w - 2.0 * f - 1.0 * r)]

# ---------------------------------------------------------------- frames
os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
import time
for k in frames:
    t0 = time.time()
    dp = os.path.join(a.export, f"breath_{k:04d}.vdb"); hp = os.path.join(a.export, f"hull_{k:04d}.vdb")
    if not os.path.exists(dp):
        write_vdb(np.load(os.path.join(a.export, f"density_{k:04d}.npz"))["a"], M["density"], dp, "density")
    if not os.path.exists(hp):
        write_vdb(np.load(os.path.join(a.export, f"hull_{k:04d}.npz"))["a"].astype(np.float32), M["hull"], hp, "hull")
    vol.filepath = dp; hv.filepath = hp
    vol.grids.load(); hv.grids.load()
    eye, tgt, f, r, u = place_camera(M["cams"][k])
    for lo, off in lights:                                                   # lights follow the target
        lo.location = tgt + off
        lo.rotation_euler = (tgt - lo.location).to_track_quat("-Z", "Y").to_euler()
    S.render.filepath = f"{a.out}_{k:04d}.png" if len(frames) > 1 or a.video else f"{a.out}.png"
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {S.render.filepath} t={M['cams'][k]['t']:.3f} in {time.time() - t0:.1f} s", flush=True)
if a.video:
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(M["fps"]), "-i", f"{a.out}_%04d.png", "-c:v", "libx264",
                    "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{a.out}.mp4"], check=True)
    print("VIDEO", f"{a.out}.mp4")
