"""Apparent air motion in each camera from its BOS video (schlieren image velocimetry, 2D; CPU only).

The breath's schlieren texture is turbulent and is carried by the air, so tracking it between frames measures the air's
velocity projected onto each camera's image. Per camera and frame pair (i, i + lag):
  signal  s = |(dx, dy)| of the BOS displacement minus its 1.5 s running median (static refraction removed), smoothed
  flow    Farneback optical flow s(i) -> s(i + lag), and back (s(i + lag) -> s(i)); kept where forward + backward agree
          (< 0.5 px) and the signal is > 3x the camera's noise
  out     per camera: t (midpoint), u, v in native px/s on a grid (every `stride` flow pixels), weight (0 where not
          trusted). Unusable (damaged) frames give weight 0; nothing is interpolated across them.
Converting to m/s needs the depth along each ray: done in the 3D step (velocity fit), not here.

usage: bos_motion.py --pkg PKG --window W --out OUT.npz [--cams L C R] [--lag 2] [--stride 4] [--every 2]
"""
import argparse, os, sys, time
import numpy as np, cv2
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hotair_lib.package import Package


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", required=True); ap.add_argument("--window", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--cams", nargs="+", default=["L", "C", "R"])
    ap.add_argument("--lag", type=int, default=2); ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--every", type=int, default=2, help="measure every n-th frame pair (2: 30 per second)")
    ap.add_argument("--median_s", type=float, default=1.5)
    ap.add_argument("--down", type=int, default=2, help="downsample the flow field first (memory: full 4K is ~33 GB/camera)")
    a = ap.parse_args()
    P = Package(a.pkg); res = {}
    for cam in a.cams:
        F = P.flow(a.window, cams=[cam])[cam]
        T, H, W = len(F.t), F.H // a.down, F.W // a.down
        fps = 1 / float(np.median(np.diff(F.t))); sc = F.scale_xy[0] * a.down
        noise = float(np.mean(np.ravel(F.noise_px))) if F.noise_px is not None else 0.05
        t0 = time.time()
        mag = np.zeros((T, H, W), np.float32); ok = np.zeros(T, bool)
        for i in range(T):
            if F.usable[i]:
                dx, dy, conf, val = F.frame(i)
                m = np.hypot(dx, dy) * val
                if a.down > 1:
                    m = cv2.resize(m[:H * a.down, :W * a.down], (W, H), interpolation=cv2.INTER_AREA)
                mag[i] = m; ok[i] = True
        # remove static refraction (room, board): running median over median_s (usable frames only)
        hw = max(1, int(a.median_s * fps / 2)); base = np.zeros_like(mag)
        for i in range(0, T, 4):
            j = [k for k in range(max(0, i - hw), min(T, i + hw + 1), 3) if ok[k]]
            base[i:i + 4] = np.median(mag[j], 0) if j else 0
        np.subtract(mag, base, out=mag); np.clip(mag, 0, None, out=mag); del base
        sig = mag
        for i in range(T):
            sig[i] = cv2.GaussianBlur(sig[i], (0, 0), 1.0)
        gy, gx = np.mgrid[0:H:a.stride, 0:W:a.stride]
        U, V, Wt, Tm = [], [], [], []
        scale8 = 255.0 / max(1e-6, float(np.percentile(sig[ok], 99.7)))
        for i in range(0, T - a.lag, a.every):
            k = i + a.lag
            if not (ok[i] and ok[k] and all(ok[i:k + 1])):              # never bridge a damaged frame
                U.append(np.zeros(gy.shape, np.float16)); V.append(np.zeros(gy.shape, np.float16))
                Wt.append(np.zeros(gy.shape, np.float16)); Tm.append(0.5 * (F.t[i] + F.t[k])); continue
            A = np.clip(sig[i] * scale8, 0, 255).astype(np.uint8); B = np.clip(sig[k] * scale8, 0, 255).astype(np.uint8)
            fw = cv2.calcOpticalFlowFarneback(A, B, None, 0.5, 3, 15, 3, 5, 1.1, 0)
            bw = cv2.calcOpticalFlowFarneback(B, A, None, 0.5, 3, 15, 3, 5, 1.1, 0)
            # forward-backward check: bw sampled at the forward-displaced position should cancel fw
            mx = (np.arange(W)[None] + fw[..., 0]).astype(np.float32); my = (np.arange(H)[:, None] + fw[..., 1]).astype(np.float32)
            bws = cv2.remap(bw, mx, my, cv2.INTER_LINEAR)
            fb = np.hypot(fw[..., 0] + bws[..., 0], fw[..., 1] + bws[..., 1])
            strong = (0.5 * (sig[i] + sig[k])) > 3 * noise
            w = (strong & (fb < 0.5)).astype(np.float32) * np.clip(0.5 * (sig[i] + sig[k]) / (6 * noise), 0, 1)
            w = ndimage.uniform_filter(w, a.stride)[gy, gx]
            f = ndimage.uniform_filter(fw, (a.stride, a.stride, 1))[gy, gx]
            per_s = fps / a.lag * sc                                      # flow px per lag -> native px per second
            U.append((f[..., 0] * per_s).astype(np.float16)); V.append((f[..., 1] * per_s).astype(np.float16))
            Wt.append(w.astype(np.float16)); Tm.append(0.5 * (F.t[i] + F.t[k]))
        U, V, Wt = np.stack(U), np.stack(V), np.stack(Wt)
        res[cam] = dict(t=np.asarray(Tm), u=U, v=V, w=Wt, grid_x=(gx[0] * sc).astype(np.float32), grid_y=(gy[:, 0] * sc).astype(np.float32))
        good = Wt.astype(np.float32) > 0.2
        sp = np.hypot(U.astype(np.float32), V.astype(np.float32))[good]
        print(f"{cam}: {T} frames {W}x{H} (x{sc:.2f} native), {len(Tm)} pairs; trusted {good.mean() * 100:.1f}% of grid; "
              f"speed median {np.median(sp) if sp.size else 0:.0f} native px/s, p90 {np.percentile(sp, 90) if sp.size else 0:.0f}; "
              f"mean image-up motion {float(-np.average(V.astype(np.float32), weights=Wt.astype(np.float32) + 1e-9)):.0f} px/s; "
              f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(a.out, **{f"{c}_{k}": v for c, d in res.items() for k, v in d.items()}, cams=np.array(list(res)),
                        note=__doc__)


if __name__ == "__main__":
    main()
