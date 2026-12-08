"""Presentation renders of a v3 window: breath and speech air only (room drift, haze and the slow body plume removed),
glowing on black, with the speaker as a dim grey surface. Modes:

  quilt     Looking Glass Portrait quilt video: 48 views (8 x 6, 420 x 560 each, 3360 x 3360), view cone 40 deg,
            off-axis (shifted) cameras sharing one focal plane at the mouth; view 0 = leftmost, bottom-left of the quilt.
            File names carry the _qs8x6a0.75 suffix the Looking Glass software reads.
  anaglyph  red-cyan stereo video (1920 x 1080), 6.5 cm eye separation, converged at the mouth.
  mono      plain video from the centre view (1080 x 1440, portrait), for screens.

Air shown = dT minus its 1.5 s running mean per voxel (removes drift and the slow plume), only cells above lo_K that
are connected to the space within keep_m of the speaker (drops separate room currents). The speaker = the Mac's visual
hull (sil.npy, 8 mm) at the nearest time.

usage: hifi_render.py WINDOW MODE OUT_PREFIX [--t0 S --t1 S] [--fps 30] [--az DEG] [--el DEG] [--lo K] [--hi K]
"""
import argparse, json, math, os, subprocess, time
import numpy as np
import torch
import torch.nn.functional as Fn
from scipy import ndimage

# inputs per window; HOTAIR_V3 / HOTAIR_SIL / HOTAIR_WEB point them elsewhere (e.g. runs/long)
V3 = os.environ.get("HOTAIR_V3", "/home/bogo/hotair_work/runs/v3")
SIL = os.environ.get("HOTAIR_SIL", "/home/bogo/hotair_work/mac_extras_2026-12-03/3d")
WEB = os.environ.get("HOTAIR_WEB", "/home/bogo/code/mano.raje.sh/public/hotair/breath/vol")


PALETTE = "pastel"                                                     # set by --palette
HULL_T = None                                                          # --hull_t: speaker hull frozen at this time
HEAD_GAIN = 0.35                                                       # --head_gain: brightness of the speaker (1 = old grey)
FRONT, BACK = (1.0, 0.66, 0.56), (0.70, 0.66, 1.0)                  # brochure: peach (nearest) -> lavender (farthest)
_KX = (0.0, 0.15, 0.5, 0.8, 1.0)


def palette_pastel(x, depth, dev):
    """Brochure pastel: per sample tint = peach..lavender by depth (0 near, 1 far along the marched span), ramp
    black -> dim tint -> tint -> light tint -> near-white tint with breath level x (0..1)."""
    f = torch.tensor(FRONT, device=dev); b = torch.tensor(BACK, device=dev)
    tint = f + (b - f) * depth.clamp(0, 1)[:, None]
    knots = [torch.zeros_like(tint), 0.5 * tint, tint, 0.75 * tint + 0.25, 0.5 * tint + 0.5]
    x = x.clamp(0, 1)[:, None]
    out = knots[0]
    for i in range(4):
        x0, x1 = _KX[i], _KX[i + 1]
        w = ((x - x0) / (x1 - x0)).clamp(0, 1)
        seg = knots[i] + (knots[i + 1] - knots[i]) * w
        out = torch.where(x >= x0, seg, out)
    return out


def palette(x, dev):
    c0 = torch.tensor([0.05, 0.15, 0.55], device=dev); c1 = torch.tensor([0.25, 0.75, 1.0], device=dev)
    c2 = torch.tensor([1.0, 1.0, 1.0], device=dev)
    x = x.clamp(0, 1)[:, None]
    return torch.where(x < 0.5, c0 + (c1 - c0) * (x / 0.5), c1 + (c2 - c1) * ((x - 0.5) / 0.5))


class Scene:
    def __init__(s, window, dev, lo_K, hi_K, keep_m, vol_dir=None, raw=False, look="density"):
        s.dev, s.raw, s.look = dev, raw, look
        s.taper_m = 0.06 if vol_dir else 0.0
        if vol_dir:                                                      # a detail_sim output (sub-box, finer grid)
            meta = json.load(open(f"{vol_dir}/dT_detail.json"))
            s.vol = np.load(f"{vol_dir}/dT_detail.npy", mmap_mode="r")
            s.kind = meta.get("kind")
        else:
            meta = json.load(open(f"{V3}/{window}/full/s2/dT_volume.json"))
            s.vol = np.load(f"{V3}/{window}/full/s2/dT_volume.npy", mmap_mode="r")
        s.t = np.asarray(meta["times_s"]); s.ax = [np.asarray(x) for x in meta["axes_m"]]
        s.fps_v = 1 / np.median(np.diff(s.t)); s.half = int(round(0.75 * s.fps_v))
        wm = json.load(open(f"{WEB}/{window}/vol.json")); s.wm = wm
        s.sil = np.load(f"{SIL}/{window}/sil.npy")
        s.lo_w = np.array([a[0] for a in s.ax]); s.hi_w = np.array([a[-1] for a in s.ax])
        s.lo_web, s.hi_web = np.asarray(wm["min"], float), np.asarray(wm["max"], float)
        s.vox = float(np.median(np.diff(s.ax[0])))
        G = torch.stack(torch.meshgrid(*[torch.tensor(x, dtype=torch.float32, device=dev) for x in s.ax], indexing="ij"), -1)
        lo_t = torch.tensor(s.lo_web, dtype=torch.float32, device=dev); hi_t = torch.tensor(s.hi_web, dtype=torch.float32, device=dev)
        s._gh = (2 * (G - lo_t) / (hi_t - lo_t) - 1)[..., [2, 1, 0]][None]
        s.lo_K, s.hi_K, s.keep_m = lo_K, hi_K, keep_m
        s._cache_i = None
        X, Y, Z = np.meshgrid(*s.ax, indexing="ij"); s.XYZ = (X, Y, Z)

    def hull(s, tt):
        if HULL_T is not None:
            tt = HULL_T
        wm = s.wm; nx, ny, nz = wm["nx"], wm["ny"], wm["nz"]
        k = int(np.argmin(np.abs(np.asarray(wm["t"]) - tt)))
        p8 = np.unpackbits(s.sil[k], count=nx * ny * nz).reshape(nz, ny, nx).transpose(2, 1, 0)
        lab, nl = ndimage.label(p8)
        if nl > 1:
            p8 = lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, nl + 1))))
        return p8.astype(np.float32)                                     # (x, y, z) at 8 mm

    def mouth(s, tt):
        p8 = s.hull(tt) > 0.5
        ax8 = [np.linspace(s.lo_web[i], s.hi_web[i], p8.shape[i]) for i in range(3)]
        X, Y, Z = np.meshgrid(*ax8, indexing="ij")
        top = Y[p8].min(); hm = p8 & (Y < top + 0.2); hx = X[hm].mean(); my = top + 0.14
        ring = p8 & (np.abs(Y - my) < 0.02) & (np.abs(X - hx) < 0.08)
        return np.array([hx, my, Z[ring].min() - 0.01])

    def running_mean(s, i):
        """1.5 s per-voxel mean around frame i (edge frames repeated), incrementally when stepping forward."""
        n_t = len(s.t)
        idx = np.clip(np.arange(i - s.half, i + s.half + 1), 0, n_t - 1)
        if s._cache_i is not None and 0 < i - s._cache_i <= 4:
            old = np.clip(np.arange(s._cache_i - s.half, s._cache_i + s.half + 1), 0, n_t - 1)
            for j in old[: i - s._cache_i]:
                s._acc -= torch.as_tensor(np.asarray(s.vol[j]), device=s.dev).float()
            for j in idx[-(i - s._cache_i):]:
                s._acc += torch.as_tensor(np.asarray(s.vol[j]), device=s.dev).float()
        else:
            s._acc = torch.zeros(s.vol.shape[1:], device=s.dev)
            for j in idx:
                s._acc += torch.as_tensor(np.asarray(s.vol[j]), device=s.dev).float()
        s._cache_i = i
        return s._acc / len(idx)

    def frame(s, i):
        """Breath/speech air at frame i (x, y, z) torch on dev, and the hull (8 mm, x, y, z) smoothed."""
        cur = torch.as_tensor(np.asarray(s.vol[i]), device=s.dev).float()
        hp = cur if s.raw else cur - s.running_mean(i)
        if s.look == "grad":
            # |grad dT| in K/mm (what BOS responds to): thin filaments and sheets glow, smooth warmth doesn't
            sm = torch.as_tensor(ndimage.gaussian_filter(hp.cpu().numpy(), 0.7), device=s.dev)
            gx = (sm.roll(-1, 0) - sm.roll(1, 0)); gy = (sm.roll(-1, 1) - sm.roll(1, 1)); gz = (sm.roll(-1, 2) - sm.roll(1, 2))
            hp = torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2) / (2 * s.vox * 1000)
        p8 = torch.tensor(s.hull(s.t[i]), device=s.dev)[None, None]
        pg = Fn.grid_sample(p8, s._gh, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]   # on the volume grid
        pm = pg > 0.5
        warm = (hp > s.lo_K) & ~pm
        # keep components connected to the speaker's neighbourhood
        r = max(1, int(round(s.keep_m / 0.008)))
        near8 = Fn.max_pool3d(p8, 2 * r + 1, 1, r)
        near = Fn.grid_sample(near8, s._gh, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
        w = warm.cpu().numpy()
        lab, nl = ndimage.label(w)
        ids = np.unique(lab[(near & warm).cpu().numpy()]); ids = ids[ids > 0]
        keep = torch.as_tensor(np.isin(lab, ids), device=s.dev)
        B = torch.where(keep, hp, torch.zeros_like(hp))
        B = gblur(B, 0.6)
        if s.taper_m > 0:                                                  # fade out at the volume's faces
            if not hasattr(s, "_taper"):
                w = torch.ones(B.shape, device=s.dev)
                for k in range(3):
                    n = B.shape[k]; d = torch.minimum(torch.arange(n, device=s.dev), torch.arange(n, device=s.dev).flip(0)).float() * s.vox
                    r = (d / s.taper_m).clamp(0, 1); r = 0.5 - 0.5 * torch.cos(math.pi * r)
                    sh = [1, 1, 1]; sh[k] = n; w = w * r.view(sh)
                s._taper = w
            B = B * s._taper
        P = gblur(pg, 0.008 / s.vox)
        return B, P


def gblur(V, sigma):
    """Separable Gaussian blur of a 3D torch volume (on its device) as weighted sums of shifted slices (no conv
    kernels to tune); edges replicated (as ndimage.gaussian_filter mode='nearest')."""
    if sigma <= 0:
        return V
    r = max(1, int(4 * sigma + 0.5)); x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2); k = (k / k.sum()).tolist()
    out = V
    for ax in range(3):
        n = out.shape[ax]
        idx = torch.arange(-r, n + r, device=V.device).clamp(0, n - 1)
        Pd = out.index_select(ax, idx)
        acc = torch.zeros_like(out)
        for j, w in enumerate(k):
            acc += w * Pd.narrow(ax, j, n)
        out = acc
    return out


def occupied_box(sc, B, P, lo_K, pad=0.01):
    """World bounds of what can be seen (breath above lo_K, or the speaker), padded; None if nothing."""
    m = (B > lo_K) | (P > 0.3)
    if not bool(m.any()):
        return None
    lo, hi = [], []
    for k in range(3):
        ax = m.any(dim=tuple(j for j in range(3) if j != k)).nonzero()[:, 0]
        lo.append(sc.ax[k][int(ax[0])] - pad); hi.append(sc.ax[k][int(ax[-1])] + pad)
    return np.maximum(np.array(lo), sc.lo_w), np.minimum(np.array(hi), sc.hi_w)


def render_rays(sc, B, P, eyes, dirs, lo_K, hi_K, ns=520, chunk=1 << 20, gain=1.0, tight=False):
    """Emission-absorption march of rays (N, 3) eyes / dirs through the breath volume B and the hull P -> (N, 3).
    tight: march only the rays that cross the box around what is visible (occupied_box), over that box (ns samples)."""
    dev = sc.dev
    lo_t = torch.tensor(sc.lo_w, dtype=torch.float32, device=dev); hi_t = torch.tensor(sc.hi_w, dtype=torch.float32, device=dev)
    if tight is True:
        ob = occupied_box(sc, B, P, lo_K)
        out = torch.zeros(len(dirs), 3, device=dev)
        if ob is None:
            return out
        blo = torch.tensor(ob[0], dtype=torch.float32, device=dev); bhi = torch.tensor(ob[1], dtype=torch.float32, device=dev)
        inv = 1 / torch.where(dirs.abs() < 1e-9, torch.full_like(dirs, 1e-9), dirs)
        t1, t2 = (blo - eyes) * inv, (bhi - eyes) * inv
        tn = torch.minimum(t1, t2).amax(-1).clamp(min=0); tf = torch.maximum(t1, t2).amin(-1)
        idx = (tf > tn).nonzero()[:, 0]
        if len(idx):
            out[idx] = render_rays(sc, B, P, eyes[idx], dirs[idx], lo_K, hi_K, ns, chunk, gain, tight=ob)
        return out
    box_lo, box_hi = (lo_t, hi_t) if tight is False else (torch.tensor(tight[0], dtype=torch.float32, device=dev),
                                                          torch.tensor(tight[1], dtype=torch.float32, device=dev))
    Pt = P.permute(2, 1, 0)[None, None]
    BPt = torch.stack([B, P]).permute(0, 3, 2, 1)[None].contiguous()     # (1, 2, z, y, x)
    up = torch.tensor([0, -1.0, 0], device=dev)
    out = torch.zeros(len(dirs), 3, device=dev)

    def samp(V, pts):
        g = (2 * (pts - lo_t) / (hi_t - lo_t) - 1)
        return Fn.grid_sample(V, g.view(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros").view(-1)
    for a in range(0, len(dirs), chunk):
        o, d = eyes[a:a + chunk], dirs[a:a + chunk]
        inv = 1 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
        t1, t2 = (box_lo - o) * inv, (box_hi - o) * inv
        tn = torch.minimum(t1, t2).amax(-1).clamp(min=0); tf = torch.maximum(torch.maximum(t1, t2).amin(-1), tn)
        dt = (tf - tn) / ns
        n = len(d)
        T = torch.ones(n, device=dev); col = torch.zeros(n, 3, device=dev); hit = torch.zeros(n, dtype=torch.bool, device=dev)
        live = tf > tn
        for k in range(ns):
            pts = o + d * (tn + (k + 0.5) * dt)[:, None]
            g = (2 * (pts - lo_t) / (hi_t - lo_t) - 1)
            bp = Fn.grid_sample(BPt, g.view(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros").view(2, -1)
            b, ps = bp[0], bp[1]                                         # air and hull in one lookup
            x = ((b - lo_K) / (hi_K - lo_K)).clamp(min=0)
            sig = gain * 60.0 * x.clamp(max=1.5) ** 1.3
            al = (1 - torch.exp(-sig * dt)) * (~hit) * live
            pc = (palette_pastel(x, torch.full_like(x, (k + 0.5) / ns), dev) * 1.6 if PALETTE == "pastel" else palette(x, dev))
            col += (T * al)[:, None] * pc * (0.6 + 0.8 * x.clamp(max=1))[:, None]
            T = T * (1 - al)
            new = (ps > 0.5) & ~hit & live
            if bool(new.any()):
                e = 0.006; q = pts[new]
                grad = torch.stack([samp(Pt, q + torch.tensor(v, device=dev) * e) - samp(Pt, q - torch.tensor(v, device=dev) * e)
                                    for v in ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])], -1)
                nrm = -grad / (grad.norm(dim=-1, keepdim=True) + 1e-9)
                L = -d[new] + up * 0.6; L = L / L.norm(dim=-1, keepdim=True)
                shade = HEAD_GAIN * (0.10 + 0.22 * (nrm * L).sum(-1).clamp(min=0))
                col[new] += (T[new] * shade)[:, None] * torch.tensor([0.85, 0.85, 0.88], device=dev)
                hit |= new
                T = torch.where(new, torch.zeros_like(T), T)
            if k % 32 == 31 and bool((T < 0.003).all()):
                break
        out[a:a + chunk] = col
    return out


def tone(img):
    """(H, W, 3) linear -> uint8 RGB with a soft glow."""
    g = img.permute(2, 0, 1)[None]
    blur = Fn.avg_pool2d(Fn.avg_pool2d(g, 9, 1, 4), 9, 1, 4)
    o = img + 0.35 * blur[0].permute(1, 2, 0)
    o = 1 - torch.exp(-1.6 * o)
    return (o.clamp(0, 1) ** (1 / 1.1) * 255).round().byte()


def camera_basis(az, el):
    azr, elr = math.radians(az), math.radians(el)
    fwd = -np.array([math.sin(azr) * math.cos(elr), -math.sin(elr), math.cos(azr) * math.cos(elr)])
    right = np.cross(fwd, np.array([0, -1.0, 0])); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def view_rays(target, fwd, right, up, dist, W, H, vfov, shift, dev):
    """Off-axis view: eye shifted by `shift` m along right, rays through the shared focal plane at `target`
    (window of height 2 dist tan(vfov/2), centred on target, facing -fwd)."""
    hh = dist * math.tan(math.radians(vfov) / 2); hw = hh * W / H
    jj, ii = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    px = ((ii + 0.5) / W * 2 - 1) * hw; py = (1 - (jj + 0.5) / H * 2) * hh
    T = torch.tensor(target, dtype=torch.float32, device=dev)
    R = torch.tensor(right, dtype=torch.float32, device=dev); U = torch.tensor(up, dtype=torch.float32, device=dev)
    F = torch.tensor(fwd, dtype=torch.float32, device=dev)
    P = T + R * px.reshape(-1, 1) + U * py.reshape(-1, 1)
    E = T - F * dist + R * shift
    d = P - E; d = d / d.norm(dim=-1, keepdim=True)
    return E.expand_as(d).contiguous(), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window"); ap.add_argument("mode", help="quilt | anaglyph | mono, or several comma-separated (one pass)")
    ap.add_argument("out")
    ap.add_argument("--t0", type=float, default=None); ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0, help="output frame rate = volume frames used per second (real time)")
    ap.add_argument("--az", type=float, default=None, help="deg around +y; default: profile, face to the right")
    ap.add_argument("--el", type=float, default=8.0)
    ap.add_argument("--lo", type=float, default=1.0); ap.add_argument("--hi", type=float, default=4.0)
    ap.add_argument("--keep_m", type=float, default=0.10)
    ap.add_argument("--dist", type=float, default=1.4); ap.add_argument("--vfov", type=float, default=34.0)
    ap.add_argument("--cone", type=float, default=40.0); ap.add_argument("--ns", type=int, default=520)
    ap.add_argument("--orbit", type=float, nargs=2, default=None, help="AZ0 AZ1: camera azimuth eased from AZ0 to AZ1 over the clip")
    ap.add_argument("--orbit_el", type=float, nargs=2, default=None, help="EL0 EL1: elevation eased over the clip (with --orbit)")
    ap.add_argument("--head_gain", type=float, default=0.35, help="speaker brightness (1 = the earlier grey; dimmer is less "
                    "distracting)")
    ap.add_argument("--hull_t", type=float, default=None, help="use the speaker hull of this time for every frame")
    ap.add_argument("--track", default=None, help="json {t, mouth}: the view target follows this mouth track (+ --dy/--dz/--dr)")
    ap.add_argument("--target", type=float, nargs=3, default=None, help="fixed view target (world m), instead of the mouth")
    ap.add_argument("--palette", default="pastel", choices=["pastel", "blue"], help="pastel (brochure, depth-tinted; default) or "
                    "the old blue")
    ap.add_argument("--tight", action="store_true", help="march only rays crossing the visible region's box (faster)")
    ap.add_argument("--max_frames", type=int, default=None); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vol_dir", default=None, help="render a detail_sim output instead of the v3 volume")
    ap.add_argument("--raw", action="store_true", help="no running-mean removal (show dT itself)")
    ap.add_argument("--gain", type=float, default=1.0, help="opacity/emission per metre x gain (thin detail: > 1)")
    ap.add_argument("--size", type=int, nargs=2, default=None, help="mono: output W H (default 1080 1440)")
    ap.add_argument("--dy", type=float, default=0.0, help="shift the view target vertically, m (negative = up)")
    ap.add_argument("--dr", type=float, default=0.0, help="shift the view target along the screen's right, m")
    ap.add_argument("--dz", type=float, default=0.0, help="shift the view target along z, m (+ = toward the back of the head)")
    ap.add_argument("--label", default=None, help="small grey caption burned into each view (bottom left)")
    ap.add_argument("--look", default="density", choices=["density", "grad"], help="grad: |grad dT| (K/mm; set --lo/--hi)")
    a = ap.parse_args()
    global PALETTE, HULL_T, HEAD_GAIN
    PALETTE = a.palette; HULL_T = a.hull_t; HEAD_GAIN = a.head_gain
    dev = a.device
    sc = Scene(a.window, dev, a.lo, a.hi, a.keep_m, a.vol_dir, a.raw, a.look)
    t0 = a.t0 if a.t0 is not None else sc.t[0] + 0.75
    t1 = a.t1 if a.t1 is not None else sc.t[-1] - 0.75
    out_t = np.arange(t0, t1, 1 / a.fps)
    frames = [int(np.argmin(np.abs(sc.t - tt))) for tt in out_t]
    if a.max_frames:
        frames = frames[:a.max_frames]
    mouth = sc.mouth(sc.t[frames[len(frames) // 2]])
    target = mouth + np.array([0, -0.03 + a.dy, 0.03 + a.dz])               # in front of the mouth, a little above
    az = a.az if a.az is not None else 90.0                            # camera on +x: profile
    fwd, right, up = camera_basis(az, a.el)
    target = target + a.dr * right
    if a.target is not None:
        target = np.asarray(a.target, float)
    modes = a.mode.split(",")
    assert all(m in ("quilt", "anaglyph", "mono") for m in modes), modes
    V = {}
    for mode in modes:
        cols = rows = 1
        if mode == "quilt":
            cols, rows, W, H = 8, 6, 420, 560
            nview = cols * rows
            half = a.dist * math.tan(math.radians(a.cone / 2))
            shifts = [(-half + 2 * half * v / (nview - 1)) for v in range(nview)]
            QW, QH = cols * W, rows * H
            name = f"{a.out}_qs{cols}x{rows}a0.75"
        elif mode == "anaglyph":
            W, H = 1920, 1080; shifts = [-0.0325, 0.0325]; QW, QH = W, H; name = f"{a.out}_anaglyph"
        else:
            W, H = a.size if a.size else (1080, 1440); shifts = [0.0]; QW, QH = W, H; name = f"{a.out}_mono"
        vf = a.vfov if mode != "anaglyph" else a.vfov * 0.75
        rays = [view_rays(target, fwd, right, up, a.dist, W, H, vf, s_, dev) for s_ in shifts]
        E = torch.cat([r[0] for r in rays]); D = torch.cat([r[1] for r in rays])
        os.makedirs(os.path.dirname(os.path.abspath(name)), exist_ok=True)
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{QW}x{QH}",
                               "-r", f"{a.fps}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{name}.mp4"], stdin=subprocess.PIPE)
        V[mode] = dict(W=W, H=H, QW=QW, QH=QH, cols=cols, rows=rows, shifts=shifts, name=name, E=E, D=D, ff=ff, vf=vf)
    trk = json.load(open(a.track)) if a.track else None
    offs = np.array([0, -0.03 + a.dy, 0.03 + a.dz]) + a.dr * right
    targets = []
    t_start = time.time(); still_at = len(frames) // 2
    for n, i in enumerate(frames):
        B, P = sc.frame(i)
        if trk is not None or a.orbit is not None:                      # follow the speaker and/or orbit: new rays per frame
            if a.orbit is not None:
                u_ = n / max(1, len(frames) - 1); u_ = u_ * u_ * (3 - 2 * u_)                     # ease in/out
                el_ = a.el if a.orbit_el is None else a.orbit_el[0] + (a.orbit_el[1] - a.orbit_el[0]) * u_
                fwd, right, up = camera_basis(a.orbit[0] + (a.orbit[1] - a.orbit[0]) * u_, el_)
            if trk is not None:
                tgt = np.array([np.interp(sc.t[i], trk["t"], np.asarray(trk["mouth"])[:, k]) for k in range(3)]) + \
                    np.array([0, -0.03 + a.dy, 0.03 + a.dz]) + a.dr * right
            else:
                tgt = target
            targets.append(tgt.tolist())
            for c in V.values():
                rr = [view_rays(tgt, fwd, right, up, a.dist, c["W"], c["H"], c["vf"], s_, dev) for s_ in c["shifts"]]
                c["E"] = torch.cat([r[0] for r in rr]); c["D"] = torch.cat([r[1] for r in rr])
        for mode, c in V.items():
            W, H, QW, QH, shifts = c["W"], c["H"], c["QW"], c["QH"], c["shifts"]
            col = render_rays(sc, B, P, c["E"], c["D"], a.lo, a.hi, ns=a.ns, gain=a.gain, tight=a.tight)
            imgs = [tone(col[v * W * H:(v + 1) * W * H].view(H, W, 3)) for v in range(len(shifts))]
            if mode == "quilt":
                cols, rows = c["cols"], c["rows"]
                Q = torch.zeros(QH, QW, 3, dtype=torch.uint8, device=dev)
                for v, im in enumerate(imgs):
                    r_, c_ = rows - 1 - v // cols, v % cols             # view 0 bottom-left, row by row upward
                    Q[r_ * H:(r_ + 1) * H, c_ * W:(c_ + 1) * W] = im
                frame = Q
            elif mode == "anaglyph":
                Lm, Rm = imgs[0].float(), imgs[1].float()
                gl = (0.3 * Lm[..., 0] + 0.6 * Lm[..., 1] + 0.1 * Lm[..., 2])
                # half-colour anaglyph: red from the left eye's luminance, green/blue from the right eye's colour
                frame = torch.stack([gl, Rm[..., 1], Rm[..., 2]], -1).clamp(0, 255).byte()
            else:
                frame = imgs[0]
            arr = frame.cpu().numpy()
            if a.label:
                import cv2
                arr = np.ascontiguousarray(arr)
                sc_ = 0.36 if mode == "quilt" else (0.75 if mode == "mono" else 0.85)
                th = 1 if mode == "quilt" else 2
                for y0 in range(0, QH, H):
                    for x0 in range(0, QW, W):
                        cv2.putText(arr, a.label, (x0 + int(0.03 * W), y0 + H - int(0.03 * H)), cv2.FONT_HERSHEY_SIMPLEX, sc_,
                                    (140, 140, 140), th, cv2.LINE_AA)
            c["ff"].stdin.write(arr.tobytes())
            if n == still_at:
                import cv2
                cv2.imwrite(f"{c['name']}.png", arr[..., ::-1])
        if n % 10 == 0:
            el = time.time() - t_start
            print(f"  frame {n + 1}/{len(frames)} (t={sc.t[i]:.2f} s) {el / (n + 1):.1f} s/frame, ETA {el / (n + 1) * (len(frames) - n - 1) / 60:.0f} min",
                  flush=True)
    for mode, c in V.items():
        c["ff"].stdin.close(); c["ff"].wait()
        json.dump(dict(window=a.window, mode=mode, frames=[int(f) for f in frames], times=[float(sc.t[f]) for f in frames],
                       fps=a.fps, az=az, el=a.el, lo_K=a.lo, hi_K=a.hi, keep_m=a.keep_m, dist=a.dist, vfov=c["vf"], cone=a.cone,
                       ns=a.ns, mouth=mouth.tolist(), target=target.tolist(), track=a.track, targets=targets or None, view_size=[c["W"], c["H"]], label=a.label, raw=a.raw,
                       look=a.look, gain=a.gain, vol_dir=a.vol_dir, volume_kind=getattr(sc, 'kind', None), method=__doc__),
                  open(f"{c['name']}.json", "w"), indent=1)
        print("wrote", f"{c['name']}.mp4", f"{c['name']}.png", f"in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
