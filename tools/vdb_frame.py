"""Export one or more frames of a breath volume for path tracing in Blender (tools/blender_breath.py).

Same scene as hifi_render / gas_render (Scene.frame -> breath B, cleaned as there), converted to a scattering density:
  x = clip((B - lo) / (hi - lo)) with a soft fade at the box faces,  density = x^1.2 + haze * blur(x_low)
and the speaker's visual hull on its own 8 mm grid (the whole head, not clipped to the breath box).
Everything is written in Blender's frame (Z up): blender (X, Y, Z) = world (x, z, -y)  (world: calib frame, y down).

Out (per frame k): OUT/density_####.npz (float16, Blender axis order), OUT/hull_####.npz (uint8; compressed), OUT/meta.json (grid
origins + voxel sizes, camera eye/target/up/vfov, frame times).

usage: vdb_frame.py WINDOW OUT --vol_dir DIR (--t S | --t0 S --t1 S [--fps 30]) [--az --el --dist --vfov --size W H]
       [--lo --hi --haze --keep_m --raw] [--track mouth_track.json] [--target x y z]
"""
import argparse, json, math, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(__file__))
import hifi_render as HR


def to_bl(v):
    v = np.asarray(v, float)
    return [float(v[0]), float(v[2]), float(-v[1])]


def to_bl_array(A):
    """(x, y, z) world array -> Blender axis order (X=x, Y=z, Z=-y)."""
    return np.ascontiguousarray(A.transpose(0, 2, 1)[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("window"); ap.add_argument("out")
    ap.add_argument("--vol_dir", default=None); ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--t0", type=float, default=None); ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--az", type=float, default=90.0); ap.add_argument("--el", type=float, default=8.0)
    ap.add_argument("--dist", type=float, default=1.4); ap.add_argument("--vfov", type=float, default=34.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1080, 1440])
    ap.add_argument("--lo", type=float, default=1.5); ap.add_argument("--hi", type=float, default=5.0)
    ap.add_argument("--haze", type=float, default=0.5); ap.add_argument("--keep_m", type=float, default=0.3)
    ap.add_argument("--raw", action="store_true"); ap.add_argument("--track", default=None)
    ap.add_argument("--target", type=float, nargs=3, default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); dev = a.device
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    sc = HR.Scene(a.window, dev, 0.8, 4.0, a.keep_m, a.vol_dir, a.raw)
    times = [a.t] if a.t is not None else list(np.arange(a.t0, a.t1, 1 / a.fps))
    frames = [int(np.argmin(np.abs(sc.t - tt))) for tt in times]
    lo_w, hi_w = np.asarray(sc.lo_w, float), np.asarray(sc.hi_w, float)
    fade = 0.025
    W = []
    for k in range(3):
        d = torch.as_tensor(np.minimum(sc.ax[k] - lo_w[k], hi_w[k] - sc.ax[k]), dtype=torch.float32, device=dev)
        w = (d / fade).clamp(0, 1); w = w * w * (3 - 2 * w); sh = [1, 1, 1]; sh[k] = -1
        W.append(w.view(sh))
    trk = json.load(open(a.track)) if a.track else None
    fwd, right, up = HR.camera_basis(a.az, a.el)
    cams, hull_meta = [], None
    for n, i in enumerate(frames):
        B, P = sc.frame(i)
        x = ((B - a.lo) / (a.hi - a.lo)).clamp(0, 1.5) * W[0] * W[1] * W[2]
        dens = x ** 1.2
        if a.haze > 0:
            xl = ((B - 0.5 * a.lo) / (a.hi - 0.5 * a.lo)).clamp(0, 1.5) * W[0] * W[1] * W[2]
            dens = dens + a.haze * HR.gblur(xl, 0.006 / sc.vox)
        D = dens.half().cpu().numpy()
        np.savez_compressed(f"{a.out}/density_{n:04d}.npz", a=to_bl_array(D))    # mostly zeros: ~10x smaller
        h8 = sc.hull(sc.t[i])
        np.savez_compressed(f"{a.out}/hull_{n:04d}.npz", a=to_bl_array(h8).astype(np.uint8))
        if hull_meta is None:
            ax8 = [np.linspace(sc.lo_web[k], sc.hi_web[k], h8.shape[k]) for k in range(3)]
            v8 = float(ax8[0][1] - ax8[0][0])
            hull_meta = dict(origin=[float(ax8[0][0]), float(ax8[2][0]), float(-ax8[1][-1])], vox=v8, shape=list(to_bl_array(h8).shape))
        if a.target is not None:
            target = np.asarray(a.target, float)
        elif trk is not None:
            target = np.array([np.interp(sc.t[i], trk["t"], np.asarray(trk["mouth"])[:, k]) for k in range(3)]) + np.array([0, -0.03, 0.03])
        else:
            target = sc.mouth(sc.t[i]) + np.array([0, -0.03, 0.03])
        eye = target - fwd * a.dist
        cams.append(dict(eye=to_bl(eye), target=to_bl(target), up=to_bl(up), t=float(sc.t[i])))
        print(f"  frame {n + 1}/{len(frames)} t={sc.t[i]:.3f}: density max {float(D.max()):.2f}, "
              f"{float((D > 0.02).mean()) * 100:.1f}% of voxels", flush=True)
    vox = float(sc.ax[0][1] - sc.ax[0][0])
    json.dump(dict(window=a.window, vol_dir=a.vol_dir, frames=len(frames), fps=a.fps, vfov=a.vfov, size=a.size,
                   density=dict(origin=[float(sc.ax[0][0]), float(sc.ax[2][0]), float(-sc.ax[1][-1])], vox=vox,
                                shape=list(to_bl_array(np.zeros([len(x_) for x_ in sc.ax], np.uint8)).shape)),
                   hull=hull_meta, cams=cams, look=dict(lo=a.lo, hi=a.hi, haze=a.haze, keep_m=a.keep_m, raw=a.raw),
                   note=__doc__), open(f"{a.out}/meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
