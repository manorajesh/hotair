"""Brochure image v2: hero3 t = 331.58 s, three views, no text, 6000 x 3000 (2:1).

  [ 1 capture  ][                      ]
  [------------][   3 fine detail, 3D  ]
  [ 2 measured ][  (sliced volume)     ]

1 capture: camera L's raw 4K frame (L_takes.MP4 frame 18817), native pixels.
2 measured: camera L's 2D BOS at the same frame (the bos2d_video.py field: 3-frame mean, 2 px blur, clip noise sigma,
  2.5..9 sigma), pastel palette, speaker silhouette dimmed.
3 fine detail: the simulated detail volume (detail_sim.py, hero3 with fitted velocity) at the same instant, cut into
  slabs perpendicular to camera L's line of sight; each slab's breath (frame minus running mean, as hifi_render's
  density look) drawn on a translucent sheet with a dim cross-section of the speaker's head; the stack seen
  obliquely in perspective. Same pastel palette.

usage: brochure3.py DIR [--yaw 38] [--pitch 12] [--n 11]   (DIR has L_raw_f18817.png and sim_vel/)
writes DIR/hotair_brochure3_2to1.jpg (+ panel PNGs)
"""
import argparse, json, math, os, sys
import numpy as np, cv2, torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(__file__))
import hifi_render as HR

FLOW = "/home/bogo/hotair_work/capture/hotair_capture_2026-12-02/flow/hero3/L.npz"
V2D = "/home/bogo/hotair_work/runs/present/video2d/hero3/hero3_L.json"
PREP = "/home/bogo/hotair_work/runs/v3/hero3/full/prep/prep.pt"
T_BURST, I_FLOW = 331.58, 64
SIM = "sim_vel"
X0, Y0, LW, LH = 900, 400, 2400, 1500
W, H = 6000, 3000

# pastel palette, x in 0..1: dusky rose -> peach -> cream
PAL = np.array([[0.0, 0.0, 0.0], [0.55, 0.26, 0.42], [0.98, 0.55, 0.52], [1.0, 0.76, 0.60], [1.0, 0.93, 0.85]], np.float32)
PAL_X = np.array([0.0, 0.15, 0.45, 0.75, 1.0], np.float32)


def tinted(x, tint):
    """Pastel ramp toward `tint` (RGB 0..1): black -> dim tint -> tint -> near-white tint."""
    tint = np.asarray(tint, np.float32)
    P = np.stack([np.zeros(3, np.float32), 0.5 * tint, tint, 0.75 * tint + 0.25, 0.5 * tint + 0.5])
    X = np.array([0.0, 0.15, 0.5, 0.8, 1.0], np.float32)
    x = np.clip(x, 0, 1).astype(np.float32)
    return np.stack([np.interp(x, X, P[:, c]) for c in range(3)], -1)


FRONT, BACK = (1.0, 0.66, 0.56), (0.70, 0.66, 1.0)                  # peach (nearest) -> lavender (farthest)


def pastel(x):
    x = np.clip(x, 0, 1).astype(np.float32)
    return np.stack([np.interp(x, PAL_X, PAL[:, c]) for c in range(3)], -1)


def panel_measured(dim_sil):
    m = json.load(open(V2D)); noise_b, avg, blur, lo, hi = m["noise_blurred_px"], m["avg"], m["blur_px"], m["lo_sigma"], m["hi_sigma"]
    f = np.load(FLOW); usable = f["usable"].astype(bool)
    print("loading flow ...", flush=True)
    DX, DY, VA = f["dx"], f["dy"], f["valid"]
    T, Hh, Ww = DX.shape
    anyv = np.zeros((Hh, Ww), bool)
    for j in range(0, T, 4):
        anyv |= VA[j].astype(bool)
    board_u8 = np.zeros((Hh, Ww), np.uint8)
    cv2.fillPoly(board_u8, [cv2.convexHull(cv2.findNonZero(anyv.astype(np.uint8)))], 1)
    inner = cv2.erode(board_u8, np.ones((121, 121), np.uint8)) > 0
    board = board_u8 > 0
    d_hull = cv2.distanceTransform(board_u8, cv2.DIST_L2, 5)
    i = I_FLOW; half = avg // 2
    idx = [j for j in range(i - half, i + half + 1) if 0 <= j < T and usable[j]]
    dx = np.mean([DX[j].astype(np.float32) for j in idx], 0); dy = np.mean([DY[j].astype(np.float32) for j in idx], 0)
    valid = np.all([VA[j].astype(bool) for j in idx], 0)
    w = valid.astype(np.float32); den = cv2.GaussianBlur(w, (0, 0), blur)
    mx = cv2.GaussianBlur(dx * w, (0, 0), blur) / np.maximum(den, 1e-3)
    my = cv2.GaussianBlur(dy * w, (0, 0), blur) / np.maximum(den, 1e-3)
    mx -= np.median(mx[valid][::17]); my -= np.median(my[valid][::17])
    x = np.clip((np.hypot(mx, my) / noise_b - lo) / (hi - lo), 0, 1) * valid
    head = (~valid) & (d_hull > 150)
    d_head = cv2.distanceTransform((~head).astype(np.uint8), cv2.DIST_L2, 3)
    d_inv = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    x = x * ((d_inv > 60) | (d_head < 400)) * inner
    glow = tinted(x ** 0.7, FRONT) * (x ** 0.6)[..., None]
    img = glow + 0.35 * cv2.GaussianBlur(glow, (0, 0), 6)
    sil = cv2.GaussianBlur((board & ~valid & inner).astype(np.float32), (0, 0), 4)
    img = img + (dim_sil * sil)[..., None] * np.array([1.0, 1.0, 1.03], np.float32)
    img = 1 - np.exp(-1.8 * img)
    out = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)            # RGB
    return out[Y0:Y0 + LH, X0:X0 + LW]


def panel_volume(d, PW, PH, yaw, pitch, n_sl, spread=1.0, dev="cuda:0", crop=None, thick=None, a_floor=0.12):
    sc = HR.Scene("hero3", dev, 0.8, 4.0, 0.3, vol_dir=f"{d}/{SIM}")
    i = int(np.argmin(np.abs(sc.t - T_BURST)))
    B, P = sc.frame(i)                                                  # (x, y, z) on the volume grid
    lo_t = torch.tensor(sc.lo_w, dtype=torch.float32, device=dev); hi_t = torch.tensor(sc.hi_w, dtype=torch.float32, device=dev)
    BPt = torch.stack([B, P]).permute(0, 3, 2, 1)[None].contiguous()
    prep = torch.load(PREP, weights_only=False, mmap=True); R = np.asarray(prep["cams"]["L"]["R"], float)
    rL, dnL, dL = R[0], R[1], R[2]; uL = -dnL                          # camera L's right, up, forward (world)
    mouth = sc.mouth(sc.t[i])
    corners = np.array([[sc.lo_w[0] if a else sc.hi_w[0], sc.lo_w[1] if b else sc.hi_w[1], sc.lo_w[2] if c else sc.hi_w[2]]
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)]) - mouth
    pa, pb, pd = corners @ rL, corners @ uL, corners @ dL
    a0, a1 = pa.min() * 0.92, pa.max() * 0.92; b0, b1 = pb.min() * 0.95, pb.max() * 0.95; d0, d1 = pd.min() * 0.85, pd.max() * 0.85
    if crop is not None:
        a0, a1, b0, b1, d0, d1 = crop
    px = 0.0004                                                         # texture pixel 0.4 mm
    tw, th = int((a1 - a0) / px), int((b1 - b0) / px)
    edges = np.linspace(d0, d1, n_sl + 1)
    if thick:                                                           # thin cross-sections at the slab centres
        cen = 0.5 * (edges[:-1] + edges[1:])
        slab_r = [(c_ - thick / 2, c_ + thick / 2) for c_ in cen]
    else:
        slab_r = [(edges[k], edges[k + 1]) for k in range(n_sl)]
    aa = torch.linspace(a0, a1, tw, device=dev); bb = torch.linspace(b1, b0, th, device=dev)
    A, Bv = torch.meshgrid(aa, bb, indexing="xy")                       # (th, tw)
    base = torch.tensor(mouth, dtype=torch.float32, device=dev) + A[..., None] * torch.tensor(rL, dtype=torch.float32, device=dev) \
        + Bv[..., None] * torch.tensor(uL, dtype=torch.float32, device=dev)
    dLt = torch.tensor(dL, dtype=torch.float32, device=dev)

    def samp(pts):
        g = 2 * (pts - lo_t) / (hi_t - lo_t) - 1
        return Fn.grid_sample(BPt, g.view(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros").view(2, *pts.shape[:-1])
    slabs, heads = [], []
    for k in range(n_sl):
        ts = np.linspace(*slab_r[k], 12 if thick else 24)
        acc = torch.zeros(th, tw, device=dev)
        for t_ in ts:
            acc += samp(base + float(t_) * dLt)[0]
        slabs.append((acc / len(ts)).cpu().numpy())                     # mean dT across the slice (K)
        heads.append((samp(base + float(0.5 * (edges[k] + edges[k + 1])) * dLt)[1] > 0.5).float().cpu().numpy())
    allv = np.concatenate([s_.ravel() for s_ in slabs]); hi_v = np.quantile(allv[allv > 0], 0.985)
    print(f"slices {n_sl} x {tw}x{th} px, slab {1000 * (edges[1] - edges[0]):.0f} mm, hi {hi_v:.3f} K m", flush=True)
    if crop is None and False:                                          # (auto bbox: unused, the window is given): bbox of the breath, then redo
        tot = np.sum(slabs, 0); m_ = tot > 0.08 * np.quantile(tot[tot > 0], 0.99)
        jj, ii = np.nonzero(m_); A_ = np.linspace(a0, a1, tw)[ii]; B_ = np.linspace(b1, b0, th)[jj]
        per = np.array([s_[m_].sum() for s_ in slabs]); cum = np.cumsum(per) / per.sum()
        k0 = int(np.searchsorted(cum, 0.01)); k1 = int(np.searchsorted(cum, 0.99))
        mg = 0.035
        c = (np.quantile(A_, 0.003) - mg, np.quantile(A_, 0.997) + mg, np.quantile(B_, 0.003) - mg, np.quantile(B_, 0.997) + mg,
             edges[k0], edges[k1 + 1])
        print("breath bbox (a0 a1 b0 b1 d0 d1, m):", np.round(c, 3), flush=True)
        return panel_volume(d, PW, PH, yaw, pitch, n_sl, spread, dev, crop=c, thick=thick)

    # viewer: camera L's direction turned by yaw about the vertical, pitched down
    up = np.array([0, -1.0, 0])
    def rot(v, axis, ang):
        axis = axis / np.linalg.norm(axis); c, s_ = math.cos(ang), math.sin(ang)
        return v * c + np.cross(axis, v) * s_ + axis * (axis @ v) * (1 - c)
    fwd = rot(dL, up, math.radians(yaw)); fwd = rot(fwd, np.cross(fwd, up), math.radians(-pitch)); fwd /= np.linalg.norm(fwd)
    centre = mouth + 0.5 * (a0 + a1) * rL + 0.5 * (b0 + b1) * uL + 0.5 * (d0 + d1) * dL
    E = centre - fwd * 1.6
    right = np.cross(fwd, up); right /= np.linalg.norm(right); vup = np.cross(right, fwd)

    def proj(Pw):
        v = Pw - E; z = v @ fwd
        return np.stack([(v @ right) / z, -(v @ vup) / z], -1), z
    quads = []
    for k in range(n_sl):
        dc = 0.5 * (d0 + d1) + spread * (0.5 * (edges[k] + edges[k + 1]) - 0.5 * (d0 + d1))   # exploded spacing
        cw = [mouth + a * rL + b * uL + dc * dL for a, b in ((a0, b1), (a1, b1), (a1, b0), (a0, b0))]   # tl tr br bl
        q, z = proj(np.array(cw)); quads.append((q, z.mean()))
    allq = np.concatenate([q for q, _ in quads])
    mn, mx = allq.min(0), allq.max(0); sc_ = min(PW * 0.86 / (mx[0] - mn[0]), PH * 0.86 / (mx[1] - mn[1]))
    off = np.array([PW, PH]) / 2 - sc_ * (mn + mx) / 2
    out = np.zeros((PH, PW, 3), np.float32)
    src = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    sheet = np.array([0.85, 0.85, 0.90], np.float32); headc = np.array([0.17, 0.17, 0.19], np.float32)
    order = sorted(range(n_sl), key=lambda k: -quads[k][1])           # back to front
    for r_, k in enumerate(order):
        f_ = r_ / max(1, n_sl - 1)                                      # 0 = farthest, 1 = nearest
        tint = np.array(BACK) * (1 - f_) + np.array(FRONT) * f_
        dst = np.float32(quads[k][0] * sc_ + off)
        Hm = cv2.getPerspectiveTransform(src, dst)
        x = np.clip((slabs[k] / hi_v - a_floor) / (1 - a_floor), 0, 1) ** 0.65
        col = tinted(x, tint) * (0.6 + 0.55 * x)[..., None]
        a_b = np.clip(1.5 * x, 0, 1) ** 1.1 * 0.94
        hd = cv2.GaussianBlur(heads[k], (0, 0), 2)
        a_h = 0.7 * hd * (1 - a_b)
        a_s = 0.012 * np.ones_like(x)                                   # the sheet itself: faint glass
        a = np.clip(a_b + a_h + a_s, 0, 1)
        c = (col * a_b[..., None] + headc * a_h[..., None] + sheet * a_s[..., None]) / np.maximum(a, 1e-6)[..., None]
        cw_ = cv2.warpPerspective(np.dstack([c * a[..., None], a]).astype(np.float32), Hm, (PW, PH), flags=cv2.INTER_LINEAR)
        out = out * (1 - cw_[..., 3:4]) + cw_[..., :3]
        edge = np.zeros((PH, PW), np.float32)
        cv2.polylines(edge, [np.round(dst * 16).astype(np.int32)], True, 1.0, 2, cv2.LINE_AA, shift=4)
        out = out * (1 - 0.22 * edge[..., None]) + 0.22 * edge[..., None] * sheet
    glow = cv2.GaussianBlur(out, (0, 0), 10)
    out = 1 - np.exp(-1.7 * (out + 0.25 * glow))
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir")
    ap.add_argument("--yaw", type=float, default=48); ap.add_argument("--pitch", type=float, default=14)
    ap.add_argument("--n", type=int, default=7); ap.add_argument("--spread", type=float, default=2.6)
    ap.add_argument("--floor", type=float, default=0.08, help="fraction of the top level shown as transparent")
    ap.add_argument("--thick", type=float, default=0.025, help="slice thickness, m (0 = full slabs)")
    ap.add_argument("--win", type=float, nargs=6, default=[-0.10, 0.24, -0.09, 0.26, -0.15, 0.15],
                    help="sheet window around the mouth in camera L axes: right a0 a1, up b0 b1, depth d0 d1 (m)"); ap.add_argument("--dim_sil", type=float, default=0.045)
    ap.add_argument("--raw_gain", type=float, default=0.8)
    ap.add_argument("--sim", default="sim_vel125", help="detail_sim output folder inside DIR")
    ap.add_argument("--only3", action="store_true"); ap.add_argument("--out", default="hotair_brochure3_2to1")
    a = ap.parse_args(); d = a.dir
    global SIM; SIM = a.sim
    p3 = panel_volume(d, W - LW, H, a.yaw, a.pitch, a.n, a.spread, crop=a.win, thick=a.thick or None, a_floor=a.floor)
    cv2.imwrite(f"{d}/{a.out}_p3.png", p3[..., ::-1])
    if a.only3:
        return
    p1 = cv2.imread(f"{d}/L_raw_f18817.png")[Y0:Y0 + LH, X0:X0 + LW, ::-1]
    p1 = (255 * (p1 / 255.0) ** 1.15 * a.raw_gain).clip(0, 255).astype(np.uint8)   # tone the bright board down
    p2 = panel_measured(a.dim_sil)
    cv2.imwrite(f"{d}/{a.out}_p2.png", p2[..., ::-1])
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:LH, :LW] = p1; canvas[LH:, :LW] = p2; canvas[:, LW:] = p3
    g = 3; canvas[LH - g:LH + g, :LW] = 24; canvas[:, LW - g:LW + g] = 24
    from PIL import Image
    p = f"{d}/{a.out}.jpg"
    Image.fromarray(canvas).save(p, quality=97, subsampling=0, optimize=True, dpi=(300, 300))
    print(p, f"{os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
