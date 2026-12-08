"""Measured 2D detail placed in 3D: camera L's BOS wisp image back-projected into the v3 envelope.

For every voxel x of a box around the head (default 2.5 mm):
    rho(x) = I(pi(x)) * E(x) / S(pi(x))
  I   = camera L's measured wisp image (|flow|, 3-frame mean, 2 px blur, in noise sigmas mapped to 0..1, as in
        bos2d_video.py), at x's projection pi(x) into L
  E   = envelope: v3 dT (>= 0, 6 mm blur), zero inside the speaker, plus a faint slab through the mouth facing L
        (where v3 has no warm air on a ray, the measured detail goes to the mouth's depth)
  S   = integral of E along L's ray through pi(x), at least half a slab crossing (rays that only graze it go dim)
  E is raised to --sharpen (3) before use, so along each ray the detail concentrates where the envelope peaks.
  E fades to zero over the last 4 cm inside the box faces.
So the integral of rho along any ray of L equals I: seen from L, the volume shows exactly what L measured; from
other directions the detail sits at the depth where v3 puts the warm air. The fine structure is measured (in 2D); its
depth is the reconstruction's. Output as a detail volume (dT_detail.npy/json) for hifi_render.py --vol_dir.

usage: backproject.py WINDOW OUT_DIR [--cam L] [--h_mm 2.5] [--t0 S --t1 S]
"""
import argparse, json, math, os, sys, time
import numpy as np, cv2
import torch
import torch.nn.functional as Fn
from scipy import ndimage

# inputs per window; HOTAIR_V3 / HOTAIR_SIL / HOTAIR_WEB point them elsewhere (e.g. runs/long)
V3 = os.environ.get("HOTAIR_V3", "/home/bogo/hotair_work/runs/v3")
SIL = os.environ.get("HOTAIR_SIL", "/home/bogo/hotair_work/mac_extras_2026-12-03/3d")
WEB = os.environ.get("HOTAIR_WEB", "/home/bogo/code/mano.raje.sh/public/hotair/breath/vol")
FLOW = "/home/bogo/hotair_work/capture/hotair_capture_2026-12-02/flow"
PKG = os.environ.get("HOTAIR_PKG")      # a package whose flow/<window> is read with hotair_lib.package instead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window"); ap.add_argument("out"); ap.add_argument("--cam", default="L")
    ap.add_argument("--h_mm", type=float, default=2.5)
    ap.add_argument("--t0", type=float, default=None); ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--avg", type=int, default=3); ap.add_argument("--blur", type=float, default=2.0)
    ap.add_argument("--lo", type=float, default=2.5); ap.add_argument("--hi", type=float, default=9.0)
    ap.add_argument("--env_blur_mm", type=float, default=6.0); ap.add_argument("--slab_sigma_m", type=float, default=0.04)
    ap.add_argument("--slab_K", type=float, default=0.05)
    ap.add_argument("--sharpen", type=float, default=3.0, help="depth weight = envelope ** sharpen (normalised)"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--every", type=int, default=1, help="write every n-th v3 frame (2: 30 fps from 60)")
    a = ap.parse_args()
    dev = a.device; h = a.h_mm / 1000
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    # ---- v3 volume, hull, camera
    meta = json.load(open(f"{V3}/{a.window}/full/s2/dT_volume.json"))
    tv = np.asarray(meta["times_s"]); axv = [np.asarray(x) for x in meta["axes_m"]]
    vol = np.load(f"{V3}/{a.window}/full/s2/dT_volume.npy", mmap_mode="r")
    lo_v = np.array([x[0] for x in axv]); hi_v = np.array([x[-1] for x in axv])
    prep = torch.load(f"{V3}/{a.window}/full/prep/prep.pt", weights_only=False, mmap=True)
    cam = prep["cams"][a.cam]
    K = np.asarray(cam["K"], float); R = np.asarray(cam["R"], float); tvec = np.asarray(cam["tvec"], float)
    Cc = -R.T @ tvec
    wm = json.load(open(f"{WEB}/{a.window}/vol.json")); sil = np.load(f"{SIL}/{a.window}/sil.npy")
    nx8, ny8, nz8 = wm["nx"], wm["ny"], wm["nz"]; t8 = np.asarray(wm["t"])
    lo_web, hi_web = np.asarray(wm["min"], float), np.asarray(wm["max"], float)

    def hull8(tt):
        k = int(np.argmin(np.abs(t8 - tt)))
        p = np.unpackbits(sil[k], count=nx8 * ny8 * nz8).reshape(nz8, ny8, nx8).transpose(2, 1, 0)
        lab, nl = ndimage.label(p)
        if nl > 1:
            p = lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, nl + 1))))
        return p.astype(np.float32)

    # ---- the flow of this camera
    if PKG:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from functools import lru_cache
        from hotair_lib.package import Package
        cf = Package(PKG).flow(a.window, cams=[a.cam])[a.cam]
        tf = cf.t; usable = cf.usable.astype(bool)
        fr = lru_cache(maxsize=8)(cf.frame)

        class _Ix:
            def __init__(s, k): s.k = k
            def __getitem__(s, j): return fr(int(j))[s.k]
        DX, DY, VA = _Ix(0), _Ix(1), _Ix(3)
        T, H, W = cf.T, cf.H, cf.W
    else:
        f = np.load(f"{FLOW}/{a.window}/{a.cam}.npz")
        tf = f["t"]; usable = f["usable"].astype(bool)
        print(f"loading {a.cam} flow ...", flush=True)
        DX, DY, VA = f["dx"], f["dy"], f["valid"]
        T, H, W = DX.shape
    print(f"  {T} frames {W}x{H}, loaded in {time.time() - t_start:.0f} s", flush=True)
    half = a.avg // 2
    anyv = np.zeros((H, W), bool)
    for j in range(0, T, 4):
        anyv |= VA[j].astype(bool)
    board_u8 = np.zeros((H, W), np.uint8)
    cv2.fillPoly(board_u8, [cv2.convexHull(cv2.findNonZero(anyv.astype(np.uint8)))], 1)
    inner = cv2.erode(board_u8, np.ones((121, 121), np.uint8)) > 0
    d_hull = cv2.distanceTransform(board_u8, cv2.DIST_L2, 5)

    def field(i):
        idx = [j for j in range(i - half, i + half + 1) if 0 <= j < T and usable[j]]
        dx = np.mean([DX[j].astype(np.float32) for j in idx], 0); dy = np.mean([DY[j].astype(np.float32) for j in idx], 0)
        valid = np.all([VA[j].astype(bool) for j in idx], 0)
        w = valid.astype(np.float32); den = cv2.GaussianBlur(w, (0, 0), a.blur)
        mx = cv2.GaussianBlur(dx * w, (0, 0), a.blur) / np.maximum(den, 1e-3)
        my = cv2.GaussianBlur(dy * w, (0, 0), a.blur) / np.maximum(den, 1e-3)
        mx -= np.median(mx[valid][::17]); my -= np.median(my[valid][::17])
        return mx, my, valid
    nz = []
    for i in range(0, T, 6):
        if usable[i]:
            mx, my, valid = field(i)
            nz.append(np.mean([1.4826 * np.median(np.abs(v[valid][::7] - np.median(v[valid][::7]))) for v in (mx, my)]))
    noise_b = float(np.median(nz))

    def image(i):
        mx, my, valid = field(i)
        x = np.clip((np.hypot(mx, my) / noise_b - a.lo) / (a.hi - a.lo), 0, 1) * valid
        head = (~valid) & (d_hull > 150)
        d_head = cv2.distanceTransform((~head).astype(np.uint8), cv2.DIST_L2, 3)
        d_inv = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
        return (x * ((d_inv > 60) | (d_head < 400)) * inner).astype(np.float32)

    # ---- box around the head (as detail_sim)
    i_mid = int(np.argmin(np.abs(tv - 0.5 * (tv[0] + tv[-1]))))
    p8 = hull8(tv[i_mid]) > 0.5
    ax8 = [np.linspace(lo_web[i], hi_web[i], p8.shape[i]) for i in range(3)]
    X8, Y8, Z8 = np.meshgrid(*ax8, indexing="ij")
    top = Y8[p8].min(); hm = p8 & (Y8 < top + 0.2); hx = X8[hm].mean(); my_ = top + 0.14
    ring = p8 & (np.abs(Y8 - my_) < 0.02) & (np.abs(X8 - hx) < 0.08)
    mouth = np.array([hx, my_, Z8[ring].min() - 0.01])
    lo = np.maximum(np.array([hx - 0.22, my_ - 0.50, mouth[2] - 0.30]), lo_v)
    hi = np.minimum(np.array([hx + 0.22, my_ + 0.18, mouth[2] + 0.24]), hi_v)
    n = [int(round((hi[i] - lo[i]) / h)) for i in range(3)]
    ax = [lo[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
    G = torch.stack(torch.meshgrid(*[torch.tensor(x, dtype=torch.float32, device=dev) for x in ax], indexing="ij"), -1)
    lo_t = torch.tensor(lo_v, dtype=torch.float32, device=dev); hi_t = torch.tensor(hi_v, dtype=torch.float32, device=dev)
    gv = (2 * (G - lo_t) / (hi_t - lo_t) - 1)[..., [2, 1, 0]][None]
    lw_t = torch.tensor(lo_web, dtype=torch.float32, device=dev); hw_t = torch.tensor(hi_web, dtype=torch.float32, device=dev)
    gh = (2 * (G - lw_t) / (hw_t - lw_t) - 1)[..., [2, 1, 0]][None]
    # projection of every voxel into the camera (native px), and its distance along the ray
    Rt = torch.tensor(R, dtype=torch.float32, device=dev); tt_ = torch.tensor(tvec, dtype=torch.float32, device=dev)
    Xc = G.view(-1, 3) @ Rt.T + tt_
    u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]; v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
    guv = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1).view(1, -1, 1, 2)
    # S(u, v): ray integral of E through each pixel of a 1/4-resolution image grid
    sW, sH = W // 4, H // 4
    jj, ii = torch.meshgrid(torch.arange(sH, device=dev, dtype=torch.float32), torch.arange(sW, device=dev, dtype=torch.float32), indexing="ij")
    pu, pv = (ii + 0.5) * 4 - 0.5, (jj + 0.5) * 4 - 0.5
    dc = torch.stack([(pu - K[0, 2]) / K[0, 0], (pv - K[1, 2]) / K[1, 1], torch.ones_like(pu)], -1).view(-1, 3)
    dw = dc @ Rt; dw = dw / dw.norm(dim=-1, keepdim=True)
    Ct = torch.tensor(Cc, dtype=torch.float32, device=dev)
    lo_b = torch.tensor(lo, dtype=torch.float32, device=dev); hi_b = torch.tensor(hi, dtype=torch.float32, device=dev)
    inv = 1 / torch.where(dw.abs() < 1e-9, torch.full_like(dw, 1e-9), dw)
    t1_, t2_ = (lo_b - Ct) * inv, (hi_b - Ct) * inv
    tn = torch.minimum(t1_, t2_).amax(-1).clamp(min=0); tf_ = torch.maximum(torch.maximum(t1_, t2_).amin(-1), tn)
    ns = int(math.ceil(float((tf_ - tn).max()) / h)) + 1
    # the slab: plane through the mouth, normal = the camera's viewing direction there
    vdir = (mouth - Cc) / np.linalg.norm(mouth - Cc)
    lo_b0 = torch.tensor(lo, dtype=torch.float32, device=dev); hi_b0 = torch.tensor(hi, dtype=torch.float32, device=dev)
    dist_plane = ((G - torch.tensor(mouth, dtype=torch.float32, device=dev)) @ torch.tensor(vdir, dtype=torch.float32, device=dev))
    slab = a.slab_K * torch.exp(-0.5 * (dist_plane / a.slab_sigma_m) ** 2)
    # fade the envelope to zero over the last 4 cm inside the box faces (no bright streaks where rays graze the box)
    dface = torch.minimum((G - lo_b0).amin(-1), (hi_b0 - G).amin(-1))
    edge = (0.5 - 0.5 * torch.cos(math.pi * (dface / 0.04).clamp(0, 1)))
    S_min = 0.5 * a.slab_K * a.slab_sigma_m * math.sqrt(2 * math.pi / a.sharpen)   # half a full slab crossing
    print(f"{a.window} cam {a.cam}: box {np.round(lo, 3)} - {np.round(hi, 3)}, grid {n} ({a.h_mm} mm); noise {noise_b:.4f} px; "
          f"{ns} samples per ray", flush=True)

    i0 = int(np.argmin(np.abs(tv - (a.t0 if a.t0 is not None else tv[0]))))
    i1 = int(np.argmin(np.abs(tv - (a.t1 if a.t1 is not None else tv[-1])))) + 1
    if a.max_frames:
        i1 = min(i1, i0 + a.max_frames)
    fr_i = list(range(i0, i1, a.every))
    out = np.lib.format.open_memmap(os.path.join(a.out, "dT_detail.npy"), mode="w+", dtype=np.float16, shape=(len(fr_i), *n))
    sig_e = a.env_blur_mm / 1000 / h
    t_loop = time.time()
    for k, i in enumerate(fr_i):
        fi = int(np.argmin(np.abs(tf - tv[i])))
        # envelope
        V = torch.as_tensor(np.asarray(vol[i]), device=dev).float()[None, None]
        E = Fn.grid_sample(V, gv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].clamp(min=0)
        E = torch.as_tensor(ndimage.gaussian_filter(E.cpu().numpy(), sig_e), device=dev)
        P = Fn.grid_sample(torch.tensor(hull8(tv[i]), device=dev)[None, None], gh, mode="bilinear", padding_mode="zeros",
                           align_corners=True)[0, 0]
        E = (E + slab) * (P < 0.5) * edge
        E = (E / a.slab_K) ** a.sharpen * a.slab_K                     # concentrate each ray's mass at the envelope's peak
        # S on the 1/4-res image grid
        Et = E.permute(2, 1, 0)[None, None]
        S = torch.zeros(len(dw), device=dev)
        for s_ in range(ns):
            tt = tn + (s_ + 0.5) * (tf_ - tn) / ns
            pts = Ct + dw * tt[:, None]
            g = (2 * (pts - lo_b) / (hi_b - lo_b) - 1)
            S += Fn.grid_sample(Et, g.view(1, -1, 1, 1, 3), align_corners=False, padding_mode="zeros").view(-1) * (tf_ - tn) / ns
        S = S.view(1, 1, sH, sW)
        # rho
        if usable[fi]:
            I = torch.as_tensor(image(fi), device=dev)[None, None]
        else:
            I = torch.zeros(1, 1, H, W, device=dev)
        Iv = Fn.grid_sample(I, guv, mode="bilinear", padding_mode="zeros", align_corners=True).view(*n)
        Sv = Fn.grid_sample(S, guv, mode="bilinear", padding_mode="border", align_corners=True).view(*n)
        rho = Iv * E / Sv.clamp(min=S_min)
        out[k] = rho.half().cpu().numpy()
        if k % 30 == 0:
            el = time.time() - t_loop
            print(f"  frame {k + 1}/{i1 - i0} t={tv[i]:.2f}: rho p99.9 {float(torch.quantile(rho.flatten()[::97], 0.999)):.1f} /m, "
                  f"lit pixels {float((I > 0).float().mean()) * 100:.1f}%; {el / (k + 1):.2f} s/frame", flush=True)
    out.flush()
    json.dump(dict(window=a.window, kind=f"MEASURED 2D DETAIL (camera {a.cam}) placed at the v3 envelope's depth",
                   units="1/m: the integral along camera rays equals the camera's wisp image (0..1)",
                   times_s=tv[fr_i].tolist(), axes_m=[x.tolist() for x in ax], vox_mm=a.h_mm, lo=lo.tolist(), hi=hi.tolist(),
                   mouth=mouth.tolist(), camera_center=Cc.tolist(), args=vars(a), noise_blurred_px=noise_b, method=__doc__),
              open(os.path.join(a.out, "dT_detail.json"), "w"), indent=1)
    print(f"wrote {a.out}/dT_detail.npy in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
