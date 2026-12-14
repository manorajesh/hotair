"""Looking Glass quilts (multi-view videos) of the web volumes, rendered like the website/hot-air/breath's
density view: fire colours, a haze cut (default 1 K), the speaker in grey.

  python garage/scripts/3d/quilt.py VOL_DIR hero4 --preview            # 4 sides, one frame, to pick the angle
  python garage/scripts/3d/quilt.py VOL_DIR hero4 --az 90 --out DIR    # quilt video + first-frame quilt png

VOL_DIR is the site's public/hotair/breath/vol (index.json, heroN/vol.json, heroN/NNN.gz: uint8 (nz, ny, nx),
x fastest; 0 below 0.3 K, 1-250 dT in kelvin_per_step, 255 the speaker). Coordinates are camera C's frame
(x right, y down, z away from C).

Quilt: views x rows tiles (default 8 x 6 = 48 views of 420 x 560, the Looking Glass Portrait), view 0 the
leftmost camera, tiles from the bottom left, left to right, then upward. Off-axis cameras on a line, all sharing
one focal plane through the volume centre (the head). The file name carries the quilt settings
(_qs8x6a0.75) so Looking Glass Studio / Bridge read it as a quilt.
"""
import argparse
import gzip
import json
import math
import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F


def fire(x):
    x = x.clamp(0, 1)
    return torch.stack([(1.5 * x + 0.22).clamp(0, 1), (1.7 * x - 0.35).clamp(0, 1),
                        (2.4 * x - 1.4).clamp(0, 1) * 0.9 + 0.06], -1)


class Volume:
    def __init__(self, vol_dir, win, dev):
        self.d = os.path.join(vol_dir, win)
        self.m = json.load(open(os.path.join(self.d, "vol.json")))
        self.dev = dev
        self.lo = torch.tensor(self.m["min"], device=dev, dtype=torch.float32)
        self.hi = torch.tensor(self.m["max"], device=dev, dtype=torch.float32)

    def frame(self, i, light):
        m = self.m
        raw = np.frombuffer(gzip.decompress(open(os.path.join(self.d, f"{i:03d}.gz"), "rb").read()), np.uint8)
        v = torch.from_numpy(raw.reshape(m["nz"], m["ny"], m["nx"]).copy()).to(self.dev)
        p = (v == 255).float()
        k = torch.where(v == 255, torch.zeros_like(v), v).float() * m["kelvin_per_step"]
        # speaker shading: fixed light (from the viewer, a little above), normal from the blurred hull
        ps = F.avg_pool3d(F.avg_pool3d(p[None, None], 3, 1, 1), 3, 1, 1)[0, 0]
        gz, gy, gx = torch.gradient(ps)
        n = -torch.stack([gx, gy, gz])
        n = n / (n.norm(dim=0, keepdim=True) + 1e-6)
        shade = 0.3 + 0.7 * (n * light[:, None, None, None]).sum(0).abs()
        return k, p, shade

    def rgba(self, i, light, thr, top, gain):
        """Per voxel: air density (per m) above the haze cut, the air's emission (density x fire colour,
        premultiplied so empty voxels don't bleed colour), the speaker (smoothed 0-1) and its shading."""
        k, p, shade = self.frame(i, light)
        x = (k - thr) / max(top - thr, 0.1)
        sig = torch.where(k > thr, x.clamp(0, 1.5) * gain, torch.zeros_like(k))
        em = sig[None] * fire(x).permute(3, 0, 1, 2)
        ps = F.avg_pool3d(p[None, None], 3, 1, 1)[0]
        return torch.cat([sig[None], em, ps, shade[None]])[None]           # (1, 6, nz, ny, nx)


def head(vol):
    """Focus on the speaker's head: centroid of the speaker voxels in the top 25 cm of the speaker (middle
    frame); the box centre if there is no speaker."""
    m = vol.m
    V = vol.frame(m["frames"] // 2, torch.tensor([0.0, 0.0, 1.0], device=vol.dev))[1]
    idx = torch.nonzero(V > 0.5).float()                                      # (n, 3) as z, y, x
    if len(idx) < 100:
        return (vol.lo + vol.hi) / 2
    size = torch.tensor([m["nz"], m["ny"], m["nx"]], device=vol.dev).float()
    pos = vol.lo.flip(0) + (idx + 0.5) / size * (vol.hi - vol.lo).flip(0)      # z, y, x in metres
    top = pos[:, 1].min()
    h = pos[pos[:, 1] < top + 0.25].mean(0)
    return h.flip(0)                                                          # x, y, z


def cameras(vol, az_deg, el_deg, dist, cone_deg, nviews, plane_h, aspect, focus):
    """Per view: origin (3,) and the focal plane (centre, right, up half-extents)."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    c = focus
    # direction from the camera to the focus; az 0 = looking along +z (camera C's view), az 90 = from +x
    fwd = torch.tensor([-math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)],
                       device=c.device, dtype=torch.float32)
    up0 = torch.tensor([0.0, -1.0, 0.0], device=c.device)                # y is down in camera C's frame
    right = torch.linalg.cross(fwd, up0)
    right = right / right.norm()
    up = torch.linalg.cross(right, fwd)
    half_w, half_h = plane_h * aspect / 2, plane_h / 2
    out = []
    for i in range(nviews):
        a = math.radians(-cone_deg / 2 + cone_deg * i / max(nviews - 1, 1))
        o = c - fwd * dist + right * dist * math.tan(a)
        out.append(o)
    return torch.stack(out), c, right * half_w, up * half_h, fwd


def render(vol, V, origins, c, R, U, W, H, step, dev, chunk=48):
    """Ray-march every view through V (1, 4, nz, ny, nx: density per m, rgb): (nviews, H, W, 3) in 0-1."""
    ys = (1 - (torch.arange(H, device=dev) + 0.5) / H * 2)
    xs = (torch.arange(W, device=dev) + 0.5) / W * 2 - 1
    plane = c + xs[None, :, None] * R + ys[:, None, None] * U              # (H, W, 3)
    out = []
    lo, hi = vol.lo, vol.hi
    for s in range(0, len(origins), chunk):
        O = origins[s:s + chunk][:, None, None, :].expand(-1, H, W, 3).reshape(-1, 3)
        D = plane[None].expand(len(origins[s:s + chunk]), -1, -1, -1).reshape(-1, 3) - O
        D = D / D.norm(dim=1, keepdim=True)
        inv = 1 / D
        t0, t1 = (lo - O) * inv, (hi - O) * inv
        a = torch.minimum(t0, t1).max(1).values.clamp(min=0)
        b = torch.maximum(t0, t1).min(1).values
        L = (b - a).clamp(min=0)
        n = max(1, int(math.ceil(float(L.max()) / step)))
        dt = L / n                                                          # 0 for rays that miss
        jit = torch.rand(len(O), device=dev)
        span = hi - lo
        g0 = ((O + D * (a + jit * dt)[:, None] - lo) / span * 2 - 1)
        gd = (D * dt[:, None]) / span * 2
        col = torch.zeros(len(O), 3, device=dev)
        T = torch.ones(len(O), device=dev)
        grey = torch.tensor([0.40, 0.40, 0.42], device=dev)[:, None]
        for j in range(n):
            smp = F.grid_sample(V, (g0 + j * gd)[None, None, None], align_corners=False)[0, :, 0, 0]   # (6, N)
            sig = smp[0]
            al = 1 - torch.exp(-sig * dt)
            hitp = (smp[4] > 0.5).float() * (dt > 0)
            # air: T * alpha * colour, colour = emission / density; the speaker: an opaque grey surface
            col += (T * (al / sig.clamp(min=1e-4) * (1 - hitp))[None] * smp[1:4] +
                    (T * hitp * smp[5])[None] * grey).T
            T = T * (1 - al) * (1 - hitp)
        out.append(col.reshape(-1, H, W, 3))
    return torch.cat(out).clamp(0, 1)


def quilt(views, cols, rows):
    n, H, W, _ = views.shape
    q = torch.zeros(rows * H, cols * W, 3, device=views.device)
    for i in range(n):
        r, cc = i // cols, i % cols
        y0 = (rows - 1 - r) * H                                              # bottom row first
        q[y0:y0 + H, cc * W:(cc + 1) * W] = views[i]
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vol_dir")
    ap.add_argument("window")
    ap.add_argument("--az", type=float, default=90.0, help="viewing direction around the vertical, deg")
    ap.add_argument("--el", type=float, default=8.0, help="looking down by this much, deg")
    ap.add_argument("--dist", type=float, default=2.2, help="camera distance to the focal plane, m")
    ap.add_argument("--cone", type=float, default=30.0, help="view cone, deg (smaller = flatter)")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--view", default="420x560", help="one view, W x H px")
    ap.add_argument("--plane-h", type=float, default=0.95, help="height of the focal plane shown, m")
    ap.add_argument("--focus", type=float, nargs=3, help="focal point (camera C frame, m); default box centre")
    ap.add_argument("--thr", type=float, default=1.0, help="haze cut, K")
    ap.add_argument("--top", type=float, default=6.0)
    ap.add_argument("--gain", type=float, default=70.0)
    ap.add_argument("--step", type=float, default=1.2, help="ray step, voxels")
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames")
    ap.add_argument("--preview", action="store_true", help="one frame, central view from 4 sides")
    ap.add_argument("--preview-az", type=float, nargs="+", default=[0, 90, 180, 270])
    ap.add_argument("--preview-thr", type=float, nargs="+", default=[1.0])
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    vol = Volume(a.vol_dir, a.window, dev)
    m = vol.m
    W, H = map(int, a.view.split("x"))
    focus = torch.tensor(a.focus, device=dev) if a.focus else head(vol)
    step = a.step * m["vox_mm"] / 1000
    os.makedirs(a.out, exist_ok=True)
    if a.preview:
        tiles = []
        for az in a.preview_az:
            for thr in a.preview_thr:
                o, c, R, U, fwd = cameras(vol, az, a.el, a.dist, 0, 1, a.plane_h, W / H, focus)
                V = vol.rgba(m["frames"] // 2, -fwd, thr, a.top, a.gain)
                tiles.append(render(vol, V, o, c, R, U, W, H, step, dev)[0])
        img = (torch.cat(tiles, 1) * 255).byte().cpu().numpy()
        p = os.path.join(a.out, f"{a.window}_preview.png")
        import cv2
        cv2.imwrite(p, img[..., ::-1])
        print(p)
        return
    n = len(range(a.cols * a.rows))
    o, c, R, U, fwd = cameras(vol, a.az, a.el, a.dist, a.cone, n, a.plane_h, W / H, focus)
    tag = f"_qs{a.cols}x{a.rows}a{W / H:.2f}".rstrip("0").rstrip(".")
    base = os.path.join(a.out, f"hotair_{a.window}_az{a.az:g}{tag}")
    QW, QH = a.cols * W, a.rows * H
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{QW}x{QH}",
                            "-r", f"{m['fps']:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", base + ".mp4"], stdin=subprocess.PIPE)
    nf = m["frames"] if not a.frames else min(a.frames, m["frames"])
    import time
    t0 = time.time()
    for i in range(nf):
        V = vol.rgba(i, -fwd, a.thr, a.top, a.gain)
        q = quilt(render(vol, V, o, c, R, U, W, H, step, dev), a.cols, a.rows)
        img = (q * 255).byte().cpu().numpy()
        if i == 0:
            import cv2
            cv2.imwrite(base + ".png", img[..., ::-1])
        enc.stdin.write(img.tobytes())
        print(f"{a.window} frame {i + 1}/{nf}  {(time.time() - t0) / (i + 1):.1f} s/frame", flush=True)
    enc.stdin.close()
    enc.wait()
    print(base + ".mp4")


if __name__ == "__main__":
    main()
