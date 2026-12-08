"""3D/4D background-oriented schlieren: a K-Planes field of the air's temperature excess dT(x, y, z, t), fitted to
every camera's BOS flow through a ray-deflection forward model.

Physics (first order in the deflection, i.e. along the undeflected ray; deflections here are ~1e-5 rad):
  * refractive index of air (Gladstone-Dale): n - 1 = K_GD * rho = n0' * T0 / T, so for a temperature excess dT
        dn = -(n0 - 1) * dT / (T0 + dT)                 (warm air has lower n)
  * a ray leaving camera pixel p along d bends by d(direction)/ds = grad_perp(n), so the point where it meets the
    background board moves by   Delta_B = integral (s_B - s) grad_perp n(C + s d) ds    (s_B: camera->board along ray)
  * Delta_B is moved into the board plane (along d), then through the projection's Jacobian at the board point:
        D(p) = J(B) . P_board . Delta_B     (pixels; D is where the pattern seen at p now sits in the reference image,
                                             i.e. I_frame(p) = I_ref(p + D): "frame -> reference" flow)
    For a board square to the ray this is the textbook f * eps * Z_D / (Z_A + Z_D).
  * grad_perp n at each sample is taken with a 3-point equilateral stencil of radius h in the plane perpendicular to
    the ray (exact for linear fields, centred on the ray), randomly rotated per ray during training.

Model: multiscale K-Planes (six planes xy xz yz xt yt zt per scale), features multiplied within a scale, concatenated,
small MLP; dT = softplus(.) for warm-only, times a smooth taper that is 0 on the box faces (ambient air at the edges).

Data: each camera's flow, weight-averaged into bins of ~`bin_mm` at the air (well below the finest feature cell), with
a robust per-camera noise level per bin and a correction for spatially correlated flow noise. The loss is a Huber
on noise-standardised residuals; each camera counts by its effective number of independent bins.
"""
import json
import math
import os
import time

import numpy as np

K_GD = 2.26e-4          # Gladstone-Dale constant of air at ~550 nm (m^3/kg)
R_AIR = 287.05          # J/(kg K)


def refractivity(T_K=293.15, p_kPa=98.0):
    """n - 1 of dry air."""
    return K_GD * p_kPa * 1e3 / (R_AIR * T_K)


DEFAULTS = dict(
    ambient_C=20.0, pressure_kPa=98.0,            # Pittsburgh (~300 m): ~98 kPa
    flow_sign=-1,                                 # the package's flow is reference -> frame (I_ref(p) = I_frame(p + flow)),
                                                  # the opposite of the model's D (I_frame(p) = I_ref(p + D)): -1
    box_center_m=None, box_size_m=[0.40, 0.40, 0.40], taper_m=0.02,
    bin_mm=1.0, max_bin_px=32,
    vox_mm=[16, 8, 4, 2], channels=8, hidden=64, time_fraction=[0.25, 0.5, 1, 1], time_fps=None,
    warm_only=True,
    steps=4000, rays_per_camera=4096, samples_per_ray=128, fd_mm=1.0,
    lr=2e-2, smooth_space=1e-3, tv_space=0.0, smooth_time=1e-2, l1=2e-3, huber=3.0,
    signal_fraction=0.5, signal_z=3.0,
    outlier_px=0.5, outlier_dilate=1, min_bin_valid=0.5,   # bins: |D| above outlier_px (native px) -> weight 0, grown by
                                                            # outlier_dilate bins; bins less than min_bin_valid valid -> 0
    nuisance="affine", nuisance_l2=1e-2,
    coverage=0.0, coverage_min=2, coverage_w=0.3,   # soft space carving: L1 on dT where < coverage_min cameras see validly
    hull=False, hull_cell_m=0.01, hull_blur_m=0.015, hull_tcells_per_s=12,   # dT x (>= coverage_min valid views), smooth
    rolling_shutter_s={},                         # per camera: readout time (s), t = middle row
    camera_weight_cap=None,
    seed=0, log_every=100, snapshot_every=0, snapshot_steps=[],  # save the field's weights during training (for showing
                                                                 # the fit converge): every n steps and/or at listed steps
    # transport prior: a velocity field u(x, t) (K-Planes, 3 outputs, m/s) and, at random collocation points, the
    # residual r = dT/dt + u.grad T - kappa lap T (finite differences). Heat that vanishes unexplained (r < 0) costs
    # r^2; heat that appears (r > 0: sources, the mouth and the body) costs transport_src * |r| (sparse sources).
    transport=0.0, transport_src=0.05, transport_kappa=2e-4, transport_pts=16384, transport_r0=20.0,
    transport_fd_mm=6.0, vel_vox_mm=[96, 48, 24], vel_time_fraction=[0.03, 0.06, 0.12], vel_channels=8,
    vel_lr=2e-2, vel_div=1.0, vel_smooth=1e-3, vel_l2=1e-3, vel_init_std=0.05,
    transport_u_first=0,             # steps in which the residual trains only u (dT held), before the joint fit
)


def settings(cfg):
    s = dict(DEFAULTS)
    s.update(cfg or {})
    return s


# ---------------------------------------------------------------- geometry (numpy, for setup)
def optical_axes_crossing(cams):
    """Least-squares point closest to every camera's optical axis."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cams.values():
        d = c.R.T @ np.array([0, 0, 1.0])
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ c.center
    return np.linalg.solve(A, b)


def ray_box(o, d, lo, hi):
    inv = 1 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1, t2 = (lo - o) * inv, (hi - o) * inv
    return np.maximum(np.minimum(t1, t2).max(-1), 0), np.maximum(t1, t2).min(-1)


def triangulate_rays(origins, dirs):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, dirs):
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ o
    return np.linalg.solve(A, b)


# ---------------------------------------------------------------- data preparation
def prepare(pkg, window, cfg, out_path, device="cuda", log=print, t_range=None):
    """Bin every camera's flow for one window and save everything training needs to `out_path` (torch file)."""
    import torch
    import torch.nn.functional as Fn
    s = settings(cfg)
    cams = pkg.cameras()
    fl = pkg.flow(window)
    names = [k for k in fl.cams if k in cams]
    t0, t1 = t_range or fl.span
    log(f"PREPARE window {window}: cameras {names}, reference clock {t0:.4f}-{t1:.4f} s ({t1 - t0:.2f} s)")
    cen = np.array(s["box_center_m"], float) if s["box_center_m"] is not None else None
    out = dict(window=window, t0=float(t0), t1=float(t1), cams={}, settings=s)
    pre, scale_native = {}, {}
    for k in names:
        c, f = cams[k], fl[k]
        inwin = (f.t >= t0 - 1e-6) & (f.t <= t1 + 1e-6)
        sel = np.where(inwin & f.usable)[0]               # unusable frames (camera R's damaged spans): weight 0, dropped
        if (inwin & ~f.usable).any():
            log(f"  {k}: {int((inwin & ~f.usable).sum())} unusable frames dropped (weight 0)")
        gu, gv = f.native_grid()
        # bin size: ~bin_mm at the air (distance from the camera to the box centre, or to the axes crossing)
        za = np.linalg.norm((cen if cen is not None else optical_axes_crossing(cams)) - c.center)
        b = int(np.clip(round(s["bin_mm"] / 1000 * c.K[0, 0] / za / f.scale_xy[0]), 1, s["max_bin_px"]))
        Hb, Wb = f.H // b, f.W // b
        ones = torch.ones(1, 1, b, b, device=device)
        D, Wt = [], []
        for i in sel:
            dx, dy, conf, val = f.frame(int(i))
            w = torch.from_numpy(conf * val).to(device)
            dxy = torch.from_numpy(np.stack([dx, dy])).to(device)
            ok = torch.isfinite(dxy).all(0) & (w > 0)
            w = torch.where(ok, w, torch.zeros_like(w))
            dxy = torch.where(ok[None], dxy, torch.zeros_like(dxy))
            ws = Fn.avg_pool2d(w[None, None, :Hb * b, :Wb * b], b)[0, 0]
            vf = Fn.avg_pool2d(ok.float()[None, None, :Hb * b, :Wb * b], b)[0, 0]      # valid share of the bin
            ws = torch.where(vf < s["min_bin_valid"], torch.zeros_like(ws), ws)
            m = Fn.avg_pool2d((dxy * w)[None, :, :Hb * b, :Wb * b], b)[0] / ws.clamp(min=1e-6)
            D.append((m * s["flow_sign"]).permute(1, 2, 0).half().cpu())
            Wt.append(ws.half().cpu())
        D, Wt = torch.stack(D), torch.stack(Wt)
        ub = gu[:Wb * b].reshape(Wb, b).mean(1)
        vb = gv[:Hb * b].reshape(Hb, b).mean(1)
        pre[k] = dict(D=D, W=Wt, t=f.t[sel], u=ub, v=vb, bin=b, za=za)
        scale_native[k] = f.scale_xy[0]
        log(f"  {k}: {len(sel)} frames {f.fps:.3f} fps, flow grid {f.W}x{f.H} (x{f.scale_xy[0]:g} to native), "
            f"bins of {b} px -> {Wb}x{Hb}, ~{b * f.scale_xy[0] * za / c.K[0, 0] * 1000:.2f} mm at {za:.2f} m")
    # noise per bin (robust), its spatial correlation, and where the signal is
    for k, p in pre.items():
        D, Wt = p["D"].float(), p["W"].float()
        # physical bound: breath and speech deflect by hundredths of a px; px-scale flow is silhouette edges, hands moving
        # over the board or flow failures. Zero them and their neighbours (and mostly-masked bins at mask edges).
        n0 = int((Wt > 0).sum())   # (bins less than min_bin_valid valid were zeroed while binning)
        bad = (D.norm(dim=-1) * float(scale_native[k]) > s["outlier_px"]) & (Wt > 0)
        if s["outlier_dilate"] > 0:
            r = int(s["outlier_dilate"])
            bad = Fn.max_pool2d(bad.float()[:, None], 2 * r + 1, 1, r)[:, 0] > 0
        Wt = torch.where(bad, torch.zeros_like(Wt), Wt)
        D = torch.where((Wt > 0)[..., None], D, torch.zeros_like(D))
        p["D"], p["W"] = D.half(), Wt.half()
        log(f"  {k}: outliers > {s['outlier_px']:g} px (dilated {s['outlier_dilate']}) removed: "
            f"{(1 - int((Wt > 0).sum()) / max(n0, 1)) * 100:.2f}% of bins")
        good = Wt > 0.5
        x = D[good]
        med = x.median(0).values
        sig = 1.4826 * (x - med).abs().median(0).values
        sigma = float(sig.mean())
        # correlated noise: variance of 4x4 bin means vs per-bin variance (1/16 if independent)
        Tn, H, W = Wt.shape
        H4, W4 = H // 4 * 4, W // 4 * 4
        blk = D[:, :H4, :W4].reshape(Tn, H4 // 4, 4, W4 // 4, 4, 2).mean((2, 4))
        okb = good[:, :H4, :W4].reshape(Tn, H4 // 4, 4, W4 // 4, 4).all(4).all(2)
        sb = 1.4826 * (blk[okb] - blk[okb].median(0).values).abs().median(0).values.mean()
        corr = float(np.clip((1 / 16) / max(float(sb / sigma) ** 2, 1e-9), 1 / 16, 1.0))
        p.update(sigma=sigma, corr=corr)
        # signal bins: smoothed |D| / sigma above signal_z
        mag = (D.norm(dim=-1) / sigma) * good
        sm = Fn.avg_pool2d(mag[:, None], 3, 1, 1)[:, 0]
        p["sig_idx"] = torch.nonzero((sm > s["signal_z"]).reshape(-1)).squeeze(1).int()
        log(f"  {k}: noise {sigma:.4f} px per bin, effective independent fraction {corr:.2f}, "
            f"signal (>{s['signal_z']:g} sigma) in {len(p['sig_idx']) / max(int(good.sum()), 1) * 100:.2f}% of bins, "
            f"max |D| {float(D.norm(dim=-1).max()):.3f} px")
    # box: given, or around the triangulated signal centroid
    if cen is None:
        os_, ds_ = [], []
        for k, p in pre.items():
            mag = p["D"].float().norm(dim=-1) * (p["W"].float() > 0.5)
            prof = mag.mean(0).numpy()
            prof = np.where(prof > np.percentile(prof, 99), prof, 0)
            vv, uu = np.nonzero(prof)
            if len(uu) == 0:
                continue
            w = prof[vv, uu]
            u0, v0 = (p["u"][uu] * w).sum() / w.sum(), (p["v"][vv] * w).sum() / w.sum()
            os_.append(cams[k].center)
            ds_.append(cams[k].ray(u0, v0))
        cen = triangulate_rays(os_, ds_) if len(os_) >= 2 else optical_axes_crossing(cams)
        log(f"  box centre from the strongest flow seen by {len(os_)} cameras: {np.round(cen, 3)} m")
    size = np.array(s["box_size_m"], float)
    lo, hi = cen - size / 2, cen + size / 2
    out.update(lo=lo, hi=hi, n0=refractivity(273.15 + s["ambient_C"], s["pressure_kPa"]), T0=273.15 + s["ambient_C"])
    # keep only bins whose rays cross the box; store everything as tensors
    Ntot = {}
    for k, p in pre.items():
        c = cams[k]
        U, V = np.meshgrid(p["u"], p["v"])
        d = c.ray(U.ravel(), V.ravel())
        a, bb = ray_box(np.broadcast_to(c.center, d.shape), d, lo, hi)
        hit = (bb > a).reshape(U.shape)
        rows, cols = np.nonzero(hit.any(1))[0], np.nonzero(hit.any(0))[0]
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        Hb, Wb = p["W"].shape[1:]
        sig_idx = p["sig_idx"].long()
        st, sy, sx = sig_idx // (Hb * Wb), (sig_idx // Wb) % Hb, sig_idx % Wb
        keep = (sy >= r0) & (sy < r1) & (sx >= c0) & (sx < c1)
        sig_idx = (st[keep] * ((r1 - r0) * (c1 - c0)) + (sy[keep] - r0) * (c1 - c0) + (sx[keep] - c0)).int()
        Wc = p["W"][:, r0:r1, c0:c1].clone()
        Wc[:, ~torch.from_numpy(hit[r0:r1, c0:c1])] = 0
        rs = s["rolling_shutter_s"].get(k, 0.0) if isinstance(s["rolling_shutter_s"], dict) else 0.0
        out["cams"][k] = dict(
            D=p["D"][:, r0:r1, c0:c1].contiguous(), W=Wc.contiguous(), t=np.asarray(p["t"], np.float64),
            u=p["u"][c0:c1].astype(np.float32), v=p["v"][r0:r1].astype(np.float32), height=c.height or 0,
            K=c.K, R=c.R, tvec=c.t, center=c.center, board_point=c.board_point, board_normal=c.board_normal,
            sigma=p["sigma"], corr=p["corr"], sig_idx=sig_idx, bin=p["bin"], rolling_shutter_s=rs)
        Ntot[k] = float((Wc.float() > 0).sum()) * p["corr"]
        log(f"  {k}: {c1 - c0}x{r1 - r0} bins cross the box, {len(sig_idx)} signal bins, effective N {Ntot[k]:.3g}")
    tot = sum(Ntot.values())
    for k in out["cams"]:
        out["cams"][k]["cam_weight"] = Ntot[k] / tot
    if s["camera_weight_cap"]:
        cw = {k: min(v["cam_weight"], s["camera_weight_cap"]) for k, v in out["cams"].items()}
        z = sum(cw.values())
        for k in out["cams"]:
            out["cams"][k]["cam_weight"] = cw[k] / z
    log("  camera weights (likelihood share): " + ", ".join(f"{k} {v['cam_weight']:.2f}" for k, v in out["cams"].items()))
    log(f"  box {np.round(lo, 3)} .. {np.round(hi, 3)} m; n0-1 = {out['n0']:.4e}")
    torch.save(out, out_path)
    return out


# ---------------------------------------------------------------- model
def build_model(spec):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    C = spec["C"]
    pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]

    class KPlanesT(nn.Module):
        """dT(x, t) in kelvin; inputs normalised to [-1, 1] over the box and the window."""

        def __init__(s):
            super().__init__()
            s.pl = nn.ParameterList()
            s.time_plane = []
            s.nscale = len(spec["vox_mm"])
            for vox, tf in zip(spec["vox_mm"], spec["t_frac"]):
                res = [max(4, int(round(L * 1000 / vox)) + 1) for L in spec["size"]] + [max(4, int(round(spec["nT"] * tf)))]
                for a, b in pairs:
                    init = torch.ones(1, C, res[b], res[a]) if b == 3 else torch.empty(1, C, res[b], res[a]).uniform_(0.1, 0.5)
                    s.pl.append(nn.Parameter(init))
                    s.time_plane.append(b == 3)
            H = spec["hidden"]
            s.nout = int(spec.get("out", 1))
            s.mlp = nn.Sequential(nn.Linear(C * s.nscale, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, s.nout))
            s.beta = float(spec.get("softplus_beta", 10.0))   # sharp softplus: ~0.001 K floor instead of ~0.05 K
            s.grad_floor = float(spec.get("grad_floor", 0.05))
            nn.init.constant_(s.mlp[-1].bias, -3.0 if spec["warm_only"] else 0.0)
            if not spec["warm_only"]:
                nn.init.normal_(s.mlp[-1].weight, std=1e-3)
            s.register_buffer("halfsize", torch.tensor(spec["size"], dtype=torch.float32) / 2)
            s.taper = spec["taper_m"]
            s.warm_only = spec["warm_only"]

        def forward(s, xn, tn):
            """xn (N, 3), tn (N,) -> dT (N,)."""
            x = torch.cat([xn, tn[:, None]], -1)
            feats, i = [], 0
            for _ in range(s.nscale):
                f = 1.0
                for a, b in pairs:
                    g = torch.stack([x[:, a], x[:, b]], -1).view(1, -1, 1, 2)
                    f = f * Fn.grid_sample(s.pl[i], g, align_corners=True, padding_mode="border").view(C, -1).T
                    i += 1
                feats.append(f)
            raw = s.mlp(torch.cat(feats, -1))
            if s.nout > 1:
                return raw                                           # e.g. a velocity field (N, 3), no taper
            raw = raw.squeeze(-1)
            if s.warm_only:
                dT = Fn.softplus(raw, beta=s.beta)
                if s.training and s.grad_floor > 0:
                    # straight-through floor on d dT / d raw (= sigmoid(beta raw), ~1e-6 for a cold cell at beta 10):
                    # same values, but a cold cell can still warm up if the data asks for heat there.
                    g = torch.sigmoid(s.beta * raw.detach())
                    extra = (s.grad_floor - g).clamp(min=0)
                    dT = dT + extra * (raw - raw.detach())
            else:
                dT = raw
            dist = (1 - xn.abs()) * s.halfsize                       # metres to the nearest face, per axis
            w = (dist / s.taper).clamp(0, 1)
            w = w * w * (3 - 2 * w)
            return dT * w.prod(-1)

        def regulariser(s):
            sp, tv, tm = 0, 0, 0
            for p, is_t in zip(s.pl, s.time_plane):
                if is_t:
                    d1 = p[..., 1:, :] - p[..., :-1, :]
                    tm = tm + (d1 ** 2).mean() + ((d1[..., 1:, :] - d1[..., :-1, :]) ** 2).mean()
                    gs = p[..., :, 1:] - p[..., :, :-1]
                    sp = sp + (gs ** 2).mean()
                else:
                    gy, gx = p[..., 1:, :] - p[..., :-1, :], p[..., :, 1:] - p[..., :, :-1]
                    sp = sp + (gy ** 2).mean() + (gx ** 2).mean()
                    tv = tv + gy.abs().mean() + gx.abs().mean()
            return sp, tv, tm

    return KPlanesT()


def model_spec(prep, s):
    size = np.asarray(prep["hi"]) - np.asarray(prep["lo"])
    fps = s["time_fps"] or max(1.0 / float(np.median(np.diff(c["t"]))) for c in prep["cams"].values())
    nT = max(4, int(round((prep["t1"] - prep["t0"]) * fps)) + 1)
    return dict(size=[float(x) for x in size], nT=nT, C=s["channels"], hidden=s["hidden"], vox_mm=list(s["vox_mm"]),
                t_frac=list(s["time_fraction"]), warm_only=bool(s["warm_only"]), taper_m=float(s["taper_m"]),
                softplus_beta=float(s.get("softplus_beta", 10.0)), grad_floor=float(s.get("grad_floor", 0.05)))


class Rig:
    """Camera, board and box geometry on the device, and the BOS forward model."""

    def __init__(s, prep, device):
        import torch
        s.torch = torch
        s.dev = device
        s.names = list(prep["cams"])
        f32 = lambda a: torch.tensor(np.asarray(a, np.float64), dtype=torch.float32, device=device)
        cs = [prep["cams"][k] for k in s.names]
        s.K = f32([[c["K"][0][0], c["K"][1][1], c["K"][0][2], c["K"][1][2]] for c in cs])
        s.R = f32([c["R"] for c in cs])
        s.tv = f32([c["tvec"] for c in cs])
        s.C = f32([c["center"] for c in cs])
        s.Pb = f32([c["board_point"] for c in cs])
        s.Nb = f32([c["board_normal"] for c in cs])
        s.lo, s.hi = f32(prep["lo"]), f32(prep["hi"])
        s.t0, s.t1 = float(prep["t0"]), float(prep["t1"])
        s.n0 = float(prep["n0"])
        s.T0 = float(prep["T0"])
        s.rs = f32([c.get("rolling_shutter_s", 0.0) for c in cs])
        s.Hn = f32([c.get("height", 0) or 1 for c in cs])

    def tnorm(s, t):
        return (t - s.t0) / max(s.t1 - s.t0, 1e-9) * 2 - 1

    def geometry(s, ci, u, v):
        """Per-ray geometry for camera indices ci (N,) and native pixel coordinates u, v (N,)."""
        torch = s.torch
        fx, fy, cx, cy = s.K[ci].unbind(-1)
        R = s.R[ci]
        dc = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], -1)
        d = torch.einsum("nij,ni->nj", R, dc)
        d = d / d.norm(dim=-1, keepdim=True)
        C, N, P0 = s.C[ci], s.Nb[ci], s.Pb[ci]
        dn = (d * N).sum(-1)
        sB = ((P0 - C) * N).sum(-1) / dn
        B = C + sB[:, None] * d
        ex = R[:, 0, :]
        u1 = ex - (ex * d).sum(-1, keepdim=True) * d
        u1 = u1 / u1.norm(dim=-1, keepdim=True)
        u2 = torch.cross(d, u1, dim=-1)
        Xc = torch.einsum("nij,nj->ni", R, B) + s.tv[ci]
        X, Y, Z = Xc.unbind(-1)
        zero = torch.zeros_like(Z)
        Jc = torch.stack([torch.stack([fx / Z, zero, -fx * X / Z ** 2], -1),
                          torch.stack([zero, fy / Z, -fy * Y / Z ** 2], -1)], -2)      # (N, 2, 3) camera coords
        J = Jc @ R                                                                    # world
        inplane = lambda w: w - d * ((w * N).sum(-1) / dn)[:, None]
        a1 = (J @ inplane(u1)[..., None])[..., 0]
        a2 = (J @ inplane(u2)[..., None])[..., 0]
        inv = 1 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
        t1, t2 = (s.lo - C) * inv, (s.hi - C) * inv
        s0 = torch.minimum(t1, t2).amax(-1).clamp(min=0)
        s1 = torch.minimum(torch.maximum(t1, t2).amin(-1), sB)
        return dict(C=C, d=d, u1=u1, u2=u2, a1=a1, a2=a2, sB=sB, s0=s0, s1=torch.maximum(s1, s0))

    def clip_to(s, g, occ, n_coarse=160):
        """Shrink each ray's [s0, s1] to the part that crosses occupied space. occ: (1,1,Z,Y,X) tensor over the box,
        > 0 where the field may be non-zero (e.g. the dilated max over time of an exported volume)."""
        torch = s.torch
        L = (g["s1"] - g["s0"])[:, None]
        k = (torch.arange(n_coarse, device=s.dev) + 0.5) / n_coarse
        x = g["C"][:, None] + (g["s0"][:, None] + k * L)[..., None] * g["d"][:, None]
        xn = (x - s.lo) / (s.hi - s.lo) * 2 - 1
        o = torch.nn.functional.grid_sample(occ, xn.view(1, -1, 1, 1, 3), align_corners=True).view(len(L), n_coarse) > 0
        any_ = o.any(1)
        first = torch.argmax(o.int(), 1)
        last = n_coarse - 1 - torch.argmax(o.flip(1).int(), 1)
        a = g["s0"] + ((first - 1).clamp(min=0).float() / n_coarse) * L[:, 0]
        b = g["s0"] + ((last + 2).clamp(max=n_coarse).float() / n_coarse) * L[:, 0]
        g = dict(g)
        g["s0"] = torch.where(any_, a, g["s0"])
        g["s1"] = torch.where(any_, b, g["s0"])
        return g

    def deflection(s, model, ci, u, v, tn, ns, h, jitter=True, chunk=None, occ=None):
        """Predicted BOS displacement (N, 2) in native pixels for rays (ci, u, v) at normalised times tn (N,).
        occ: optional occupancy grid; samples are then spent only where the field can be non-zero."""
        torch = s.torch
        if chunk and len(u) > chunk:
            return torch.cat([s.deflection(model, ci[i:i + chunk], u[i:i + chunk], v[i:i + chunk], tn[i:i + chunk], ns, h,
                                           jitter, occ=occ) for i in range(0, len(u), chunk)])
        g = s.geometry(ci, u, v)
        if occ is not None:
            g = s.clip_to(g, occ)
        n = len(u)
        k = torch.arange(ns, device=s.dev, dtype=torch.float32)
        xi = torch.rand(n, ns, device=s.dev) if jitter else torch.full((n, ns), 0.5, device=s.dev)
        L = (g["s1"] - g["s0"])[:, None]
        sk = g["s0"][:, None] + (k + xi) / ns * L                        # (n, ns)
        ds = L / ns
        # triangle stencil; rotated by 60 degrees on every other sample so its curvature bias (~cos 3theta) cancels
        th0 = torch.rand(n, device=s.dev) * (2 * math.pi / 3) if jitter else torch.zeros(n, device=s.dev)
        alt = (torch.arange(ns, device=s.dev) % 2) * (math.pi / 3)
        th = (th0[:, None] + alt)[..., None] + torch.arange(3, device=s.dev) * (2 * math.pi / 3)   # (n, ns, 3)
        ct, st = torch.cos(th), torch.sin(th)
        e = ct[..., None] * g["u1"][:, None, None] + st[..., None] * g["u2"][:, None, None]       # (n, ns, 3, 3)
        x = g["C"][:, None] + sk[..., None] * g["d"][:, None]                   # (n, ns, 3)
        pts = x[:, :, None, :] + h * e                                          # (n, ns, 3, 3)
        xn = (pts - s.lo) / (s.hi - s.lo) * 2 - 1
        tq = tn[:, None, None].expand(n, ns, 3)
        dT = model(xn.reshape(-1, 3), tq.reshape(-1)).view(n, ns, 3)
        dn = -s.n0 * dT / (s.T0 + dT)
        wk = (g["sB"][:, None] - sk) * ds                                        # (n, ns)
        S1 = (wk * (dn * ct).sum(-1)).sum(1) * (2 / (3 * h))
        S2 = (wk * (dn * st).sum(-1)).sum(1) * (2 / (3 * h))
        return g["a1"] * S1[:, None] + g["a2"] * S2[:, None]


# ---------------------------------------------------------------- training
class Data:
    """Prepared bins of every camera, on one device."""

    def __init__(s, prep, rig, device):
        import torch
        s.cams = []
        for ci, k in enumerate(rig.names):
            c = prep["cams"][k]
            T, H, W = c["W"].shape
            t = torch.tensor(np.asarray(c["t"], np.float64) - rig.t0, dtype=torch.float64, device=device)
            s.cams.append(dict(
                name=k, ci=ci, T=T, H=H, W=W, D=c["D"].to(device), Wt=c["W"].to(device),
                tn=(t / max(rig.t1 - rig.t0, 1e-9) * 2 - 1).float(),
                u=torch.tensor(c["u"], device=device), v=torch.tensor(c["v"], device=device),
                sigma=float(c["sigma"]), cw=float(c["cam_weight"]), sig=c["sig_idx"].long().to(device),
                rs=float(c.get("rolling_shutter_s", 0.0)), Hn=float(c.get("height", 0) or 1)))


def coverage(data, rig, xw, tn, wmin=0.3):
    """Number of cameras that see world points xw (N, 3) at normalised times tn (N,) on a valid bin (board, no person)."""
    import torch
    n = torch.zeros(len(xw), device=xw.device)
    for c in data.cams:
        ci = c["ci"]
        fx, fy, cx, cy = rig.K[ci]
        Xc = xw @ rig.R[ci].T + rig.tv[ci]
        z = Xc[:, 2].clamp(min=1e-6)
        u, v = fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy
        du, dv = (c["u"][1] - c["u"][0]), (c["v"][1] - c["v"][0])
        ix = torch.round((u - c["u"][0]) / du).long()
        iy = torch.round((v - c["v"][0]) / dv).long()
        ti = torch.searchsorted(c["tn"].contiguous(), tn.contiguous()).clamp(0, c["T"] - 1)
        ok = (ix >= 0) & (ix < c["W"]) & (iy >= 0) & (iy < c["H"]) & (Xc[:, 2] > 0)
        w = c["Wt"][ti, iy.clamp(0, c["H"] - 1), ix.clamp(0, c["W"] - 1)].float()
        n = n + (ok & (w > wmin)).float()
    return n


def build_hull(data, rig, s, device):
    """Smooth mask (1, 1, T, Z, Y, X) -> used via grid_sample: 1 where >= coverage_min cameras see a valid bin."""
    import torch
    import torch.nn.functional as Fn
    size = (rig.hi - rig.lo).cpu().numpy()
    n = [max(4, int(round(L / s["hull_cell_m"])) + 1) for L in size]
    nt = max(2, int(round((rig.t1 - rig.t0) * s["hull_tcells_per_s"])) + 1)
    g = [torch.linspace(-1, 1, k, device=device) for k in n]
    G = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).view(-1, 3)
    xw = rig.lo + (G + 1) / 2 * (rig.hi - rig.lo)
    vols = []
    for tn in torch.linspace(-1, 1, nt, device=device):
        cnt = coverage(data, rig, xw, tn.expand(len(xw)), s["coverage_w"]).view(*n)
        vols.append(((cnt - (s["coverage_min"] - 1)).clamp(0, 1)))
    V = torch.stack(vols)[:, None]                              # (T, 1, X, Y, Z)
    sig = s["hull_blur_m"] / s["hull_cell_m"]
    if sig > 0:
        r = int(3 * sig) + 1
        k = torch.exp(-torch.arange(-r, r + 1, device=device, dtype=torch.float32) ** 2 / (2 * sig * sig))
        k = k / k.sum()
        V = Fn.conv3d(V, k.view(1, 1, -1, 1, 1), padding=(r, 0, 0))
        V = Fn.conv3d(V, k.view(1, 1, 1, -1, 1), padding=(0, r, 0))
        V = Fn.conv3d(V, k.view(1, 1, 1, 1, -1), padding=(0, 0, r))
    V = V[:, 0].permute(0, 3, 2, 1).contiguous()               # (T, Z, Y, X)
    return V, nt


class HullField(__import__("torch").nn.Module):
    """dT(x, t) x hull(x, t): heat only where enough cameras see the board."""

    def __init__(s, model, hull):
        super().__init__()
        s.model = model
        s.register_buffer("hull", hull[None, None])            # (1, 1, T, Z, Y, X)
        s.T = hull.shape[0]

    @property
    def beta(s):
        return s.model.beta

    @beta.setter
    def beta(s, v):
        s.model.beta = v

    def regulariser(s):
        return s.model.regulariser()

    def mask(s, xn, tn):
        """Trilinear in space, nearest hull time cell; points outside the box get 0."""
        import torch
        H = s.hull[0, 0]                                       # (T, Z, Y, X)
        T, Z, Y, X = H.shape
        ti = torch.round((tn + 1) / 2 * (T - 1)).long().clamp(0, T - 1)
        fx = ((xn[:, 0] + 1) / 2 * (X - 1)).clamp(0, X - 1 - 1e-4)
        fy = ((xn[:, 1] + 1) / 2 * (Y - 1)).clamp(0, Y - 1 - 1e-4)
        fz = ((xn[:, 2] + 1) / 2 * (Z - 1)).clamp(0, Z - 1 - 1e-4)
        x0, y0, z0 = fx.floor().long(), fy.floor().long(), fz.floor().long()
        ax, ay, az = fx - x0, fy - y0, fz - z0
        flat = H.reshape(-1)
        base = ti * (Z * Y * X)
        out = torch.zeros_like(fx)
        for dz in (0, 1):
            wz = az if dz else 1 - az
            for dy in (0, 1):
                wy = ay if dy else 1 - ay
                for dx in (0, 1):
                    wx = ax if dx else 1 - ax
                    out = out + wz * wy * wx * flat[base + (z0 + dz) * (Y * X) + (y0 + dy) * X + (x0 + dx)]
        inside = (xn.abs() <= 1).all(-1)
        return out * inside

    def forward(s, xn, tn):
        return s.model(xn, tn) * s.mask(xn, tn)


def _nuisance_params(data, mode, device):
    import torch
    nper = {"none": 0, "offset": 2, "affine": 6}[mode]
    return [torch.nn.Parameter(torch.zeros(c["T"], max(nper, 1), device=device)) for c in data.cams], nper


def _apply_nuisance(D, P, nper, ti, un, vn):
    if nper == 0:
        return D
    p = P[ti]
    off = p[:, 0:2]
    if nper == 2:
        return D + off
    return D + off + p[:, 2:4] * un[:, None] + p[:, 4:6] * vn[:, None]


def sample_rays(c, n, frac_sig, gen=None):
    """n random bins of camera c, a fraction of them from signal bins; returns flat indices and importance weights."""
    import torch
    dev = c["D"].device
    N = c["T"] * c["H"] * c["W"]
    nsig = int(round(n * frac_sig)) if len(c["sig"]) else 0
    idx_s = c["sig"][torch.randint(0, max(len(c["sig"]), 1), (nsig,), device=dev, generator=gen)] if nsig else \
        torch.zeros(0, dtype=torch.long, device=dev)
    idx_u = torch.randint(0, N, (n - nsig,), device=dev, generator=gen)
    idx = torch.cat([idx_s, idx_u])
    if nsig:
        insig = torch.zeros(N, dtype=torch.bool, device=dev)
        insig[c["sig"]] = True
        q = (1 - frac_sig) / N + frac_sig * insig[idx].float() / len(c["sig"])
        iw = (1.0 / N) / q
    else:
        iw = torch.ones(n, device=dev)
    return idx, iw


def predict_frame(model, rig, c, ti, ns=None, h=None, chunk=16384, occ=None):
    """Predicted displacement over camera c's whole binned crop at frame index ti: (H, W, 2)."""
    import torch
    dev = c["D"].device
    vv, uu = torch.meshgrid(c["v"], c["u"], indexing="ij")
    u, v = uu.reshape(-1), vv.reshape(-1)
    ci = torch.full_like(u, c["ci"], dtype=torch.long)
    tn = c["tn"][ti].expand_as(u)
    with torch.no_grad():
        D = rig.deflection(model, ci, u, v, tn, ns, h, jitter=False, chunk=chunk, occ=occ)
    return D.view(c["H"], c["W"], 2)


def velocity_spec(prep, s):
    sp = model_spec(prep, s)
    return dict(sp, C=int(s["vel_channels"]), vox_mm=list(s["vel_vox_mm"]), t_frac=list(s["vel_time_fraction"]),
                warm_only=False, out=3)


def transport_residual(model, vel, rig, s, n, gen, device, freeze_T=False):
    """Advection-diffusion residual at n random points of the box and window (finite differences on the field).
    Returns (loss, stats dict). Coordinates are normalised: x in [-1, 1] over the box, t in [-1, 1] over the window."""
    import torch
    size = (rig.hi - rig.lo).float()                                  # (3,) metres
    T_s = float(rig.t1 - rig.t0)
    # warm-weighted points: most of the box is ~0 K, where the residual is trivially 0; draw 4x candidates and keep
    # points with probability ~ (dT + 5% of the mean warm dT)
    xc = torch.rand(4 * n, 3, device=device, generator=gen) * 1.9 - 0.95
    tc = torch.rand(4 * n, device=device, generator=gen) * 1.9 - 0.95
    with torch.no_grad():
        Tc = model(xc, tc).clamp(min=0)
        pw = Tc + 0.05 * Tc[Tc > 0.1].mean().nan_to_num(1.0) + 1e-4
        pick = torch.multinomial(pw, n, replacement=False, generator=gen)
    x, t = xc[pick], tc[pick]
    hx = 2 * (s["transport_fd_mm"] / 1000) / size                     # (3,) normalised step per axis
    ht = 2 * (1 / 30.0) / T_s                                         # ~one frame
    pts, tts = [x], [t]
    for i in range(3):
        e = torch.zeros(3, device=device); e[i] = 1
        pts += [x + e * hx[i], x - e * hx[i]]; tts += [t, t]
    pts += [x, x]; tts += [t + ht, t - ht]
    if freeze_T:                     # only the velocity learns from the residual (the field is a constant here)
        with torch.no_grad():
            T = model(torch.cat(pts), torch.cat(tts)).view(9, n)
    else:
        T = model(torch.cat(pts), torch.cat(tts)).view(9, n)
    T0 = T[0]
    grad = torch.stack([(T[1 + 2 * i] - T[2 + 2 * i]) / (2 * s["transport_fd_mm"] / 1000) for i in range(3)], -1)   # K/m
    lap = sum((T[1 + 2 * i] + T[2 + 2 * i] - 2 * T0) for i in range(3)) / (s["transport_fd_mm"] / 1000) ** 2
    dTdt = (T[7] - T[8]) / (2 / 30.0)                                 # K/s
    u = vel(x, t)                                                      # (n, 3) m/s
    r = (dTdt + (u * grad).sum(-1) - s["transport_kappa"] * lap) / s["transport_r0"]
    loss = (r.clamp(max=0) ** 2).mean() + s["transport_src"] * r.clamp(min=0).mean()
    # velocity: divergence-free (finite differences, same step), small, smooth
    up = [vel(x + torch.eye(3, device=device)[i] * hx[i], t) for i in range(3)]
    um = [vel(x - torch.eye(3, device=device)[i] * hx[i], t) for i in range(3)]
    div = sum((up[i][:, i] - um[i][:, i]) / (2 * s["transport_fd_mm"] / 1000) for i in range(3))   # 1/s
    rv, _, rvt = vel.regulariser()
    vloss = s["vel_div"] * (div ** 2).mean() / 100.0 + s["vel_l2"] * (u ** 2).mean() + s["vel_smooth"] * (rv + rvt)
    warm = T0 > 0.5
    st = dict(r_neg=float((r.clamp(max=0) ** 2).mean()), r_pos=float(r.clamp(min=0).mean()),
              u_rms_warm=float(u[warm].norm(dim=-1).pow(2).mean().sqrt()) if warm.any() else 0.0,
              div_rms=float(div.pow(2).mean().sqrt()))
    return loss, vloss, st


def train_worker(rank, world, prep_path, cfg, outdir, log_path):
    import torch
    import torch.distributed as dist
    s = settings(cfg)
    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(29500 + int(s.get("port_offset", 17))))
        dist.init_process_group("nccl", rank=rank, world_size=world)
    device = f"cuda:{rank}"
    torch.cuda.set_device(device)
    logf = open(log_path, "a") if rank == 0 else None

    def log(msg):
        if rank == 0:
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()
    prep = torch.load(prep_path, weights_only=False, mmap=True)
    torch.manual_seed(s["seed"])
    rig = Rig(prep, device)
    data = Data(prep, rig, device)
    if s.get("train_cams"):
        # leave-one-camera-out: fit only these cameras (their likelihood shares renormalised to 1); the hull and the
        # coverage then also use only them, so the held-out camera contributes nothing to the fit
        keep = list(s["train_cams"])
        data.cams = [c for c in data.cams if c["name"] in keep]
        tot = sum(c["cw"] for c in data.cams)
        for c in data.cams:
            c["cw"] = c["cw"] / tot
        log(f"  training cameras: {[c['name'] for c in data.cams]} (held out: "
            f"{[k for k in prep['cams'] if k not in keep]})")
    spec = model_spec(prep, s)
    model = build_model(spec).to(device)
    if s.get("init_from"):
        ck0 = torch.load(os.path.join(s["init_from"], "bos_field.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ck0["state"])
        log(f"  warm start from {s['init_from']}")
    base_model = model
    if s["hull"]:
        hull, nth = build_hull(data, rig, s, device)
        model = HullField(base_model, hull).to(device)
        log(f"  hull: >= {s['coverage_min']} valid views, {nth} time cells, {tuple(hull.shape[1:])} cells; "
            f"mean {float(hull.mean()):.3f} of the box x window")
    nuis, nper = _nuisance_params(data, s["nuisance"], device)
    if s.get("init_from"):
        with torch.no_grad():
            for p_, q_ in zip(nuis, ck0.get("nuisance", [])):
                if p_.shape == q_.shape:
                    p_.copy_(q_.to(device))
    if world > 1:
        for p in list(model.parameters()) + nuis:
            dist.broadcast(p.data, 0)
    params = list(base_model.parameters())
    groups = [{"params": params, "lr": s["lr"]}, {"params": nuis, "lr": 1e-3}]
    vel = None
    if s["transport"] > 0:
        vel = build_model(velocity_spec(prep, s)).to(device)
        torch.nn.init.normal_(vel.mlp[-1].weight, std=float(s["vel_init_std"]))
        if s.get("init_from") and ck0.get("vel_state") is not None:
            vel.load_state_dict(ck0["vel_state"])
        if world > 1:
            for p in vel.parameters():
                dist.broadcast(p.data, 0)
        groups.append({"params": list(vel.parameters()), "lr": s["vel_lr"]})
        params = params + list(vel.parameters())
        log(f"  transport prior: weight {s['transport']}, sources x{s['transport_src']}, kappa {s['transport_kappa']} m^2/s, "
            f"{s['transport_pts']} points/step; velocity field {sum(p.numel() for p in vel.parameters()) / 1e6:.2f}M parameters")
    opt = torch.optim.Adam(groups)
    steps = int(s["steps"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=s["lr"] / 20)
    gen = torch.Generator(device=device)
    gen.manual_seed(s["seed"] * 1000 + rank + 1)
    h = s["fd_mm"] / 1000
    NS = int(s["samples_per_ray"])
    nray = int(s["rays_per_camera"])
    log(f"TRAIN on {world} GPU(s): {steps} steps x {nray} rays/camera/GPU x {NS} samples x 3 (stencil); "
        f"{sum(p.numel() for p in params) / 1e6:.2f}M parameters; time cells {spec['nT']}; finest {spec['vox_mm'][-1]} mm")
    t_start = time.time()
    hist = []
    beta_end = float(spec.get("softplus_beta", 10.0))
    for step in range(steps):
        # warm-only output softplus(beta raw)/beta: learn with beta 1, then sharpen to beta_end (removes the floor)
        model.beta = beta_end if s.get("init_from") else 1.0 + (beta_end - 1.0) * min(1.0, step / max(1, 0.5 * steps))
        loss_data = 0.0
        l1 = 0.0
        stats = []
        for c, P in zip(data.cams, nuis):
            idx, iw = sample_rays(c, nray, s["signal_fraction"], gen)
            HW = c["H"] * c["W"]
            ti, rem = idx // HW, idx % HW
            yi, xi = rem // c["W"], rem % c["W"]
            u, v = c["u"][xi], c["v"][yi]
            tn = c["tn"][ti]
            if c["rs"]:
                tn = tn + c["rs"] * (v / c["Hn"] - 0.5) * 2 / max(rig.t1 - rig.t0, 1e-9)
            ci = torch.full_like(idx, c["ci"])
            pred = rig.deflection(model, ci, u, v, tn, NS, h)
            un = (u - u.new_tensor(float(c["u"].mean()))) / float(c["u"].std() + 1e-6)
            vn = (v - v.new_tensor(float(c["v"].mean()))) / float(c["v"].std() + 1e-6)
            pred = _apply_nuisance(pred, P, nper, ti, un, vn)
            meas = c["D"].view(-1, 2)[idx].float()
            w = c["Wt"].view(-1)[idx].float() * iw
            r = (pred - meas) / c["sigma"]
            hub = torch.nn.functional.huber_loss(r, torch.zeros_like(r), reduction="none", delta=s["huber"]).sum(-1)
            lc = (w * hub).sum() / iw.sum().clamp(min=1e-6)
            loss_data = loss_data + c["cw"] * lc
            if nper:
                l1 = l1 + s["nuisance_l2"] * (P ** 2).mean()
            stats.append(float(lc))
        # sparsity on dT at random points of the box and window
        xr = torch.rand(65536, 3, device=device, generator=gen) * 2 - 1
        tr = torch.rand(65536, device=device, generator=gen) * 2 - 1
        dTr = model(xr, tr)
        sp = dTr.abs().mean()
        cov_term = 0.0
        if s["coverage"]:
            ncov = coverage(data, rig, rig.lo + (xr + 1) / 2 * (rig.hi - rig.lo), tr, s["coverage_w"])
            cov_term = s["coverage"] * (dTr * (s["coverage_min"] - ncov).clamp(min=0)).mean()
        rsp, rtv, rtm = model.regulariser()
        total = loss_data + s["l1"] * sp + s["smooth_space"] * rsp + s["tv_space"] * rtv + s["smooth_time"] * rtm + l1 + cov_term
        tst = None
        if vel is not None:
            ltr, lvel, tst = transport_residual(model, vel, rig, s, int(s["transport_pts"]), gen, device,
                                               freeze_T=step < int(s["transport_u_first"]))
            total = total + s["transport"] * ltr + lvel
        opt.zero_grad(set_to_none=True)
        total.backward()
        if world > 1:
            for p in params + nuis:
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad /= world
        opt.step()
        sched.step()
        hist.append(stats)
        if rank == 0 and ((s["snapshot_every"] and step % s["snapshot_every"] == 0) or step in s["snapshot_steps"]):
            os.makedirs(os.path.join(outdir, "snapshots"), exist_ok=True)
            torch.save(dict(state=base_model.state_dict(), spec=spec, step=step, settings=s, beta=float(model.beta)),
                       os.path.join(outdir, "snapshots", f"step_{step:05d}.pt"))
        if rank == 0 and (step % s["log_every"] == 0 or step == steps - 1):
            m = np.mean(hist[-s["log_every"]:], 0)
            with torch.no_grad():                         # max dT on a 32^3 grid at 5 times (the box mean hides a plume)
                gg = torch.linspace(-1, 1, 32, device=device)
                G = torch.stack(torch.meshgrid(gg, gg, gg, indexing="ij"), -1).view(-1, 3)
                mx = max(float(model(G, torch.full((len(G),), float(tq), device=device)).max())
                         for tq in torch.linspace(-0.8, 0.8, 5))
            el = time.time() - t_start
            log(f"  step {step:5d}  data " + " ".join(f"{k} {x:.3f}" for k, x in zip([c["name"] for c in data.cams], m)) +
                f"  mean dT {float(sp):.5f} K  max {mx:.2f} K  beta {model.beta:.1f}  {el:.0f}s ({el / (step + 1):.3f} s/step)" +
                (f"  | transport r- {tst['r_neg']:.4f} r+ {tst['r_pos']:.4f} |u| warm {tst['u_rms_warm']:.2f} m/s div {tst['div_rms']:.2f}/s"
                 if tst else ""))
    if rank == 0:
        if s["hull"]:
            torch.save(dict(hull=model.hull[0, 0].cpu()), os.path.join(outdir, "hull.pt"))
        torch.save(dict(state=base_model.state_dict(), spec=spec, settings=s, nuisance=[p.detach().cpu() for p in nuis],
                        nuisance_names=[c["name"] for c in data.cams],
                        vel_state=vel.state_dict() if vel is not None else None,
                        vel_spec=velocity_spec(prep, s) if vel is not None else None,
                        nper=nper, history=np.array(hist)), os.path.join(outdir, "bos_field.pt"))
        log(f"  saved {os.path.join(outdir, 'bos_field.pt')} after {time.time() - t_start:.0f} s")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def train(prep_path, cfg, outdir, gpus=None, log_path=None):
    import torch
    import torch.multiprocessing as mp
    os.makedirs(outdir, exist_ok=True)
    world = gpus or torch.cuda.device_count()
    log_path = log_path or os.path.join(outdir, "log.txt")
    if world > 1:
        import socket
        with socket.socket() as so:                      # a free port for the process group
            so.bind(("127.0.0.1", 0))
            os.environ["MASTER_PORT"] = str(so.getsockname()[1])
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        mp.spawn(train_worker, args=(world, prep_path, cfg, outdir, log_path), nprocs=world, join=True)
    else:
        train_worker(0, 1, prep_path, cfg, outdir, log_path)


def load(outdir, prep, device="cuda:0"):
    import torch
    ck = torch.load(os.path.join(outdir, "bos_field.pt"), map_location=device, weights_only=False)
    if ck.get("kind") == "sl":                      # semi-Lagrangian transport model (bos_sl)
        from .bos_sl import load_sl
        return load_sl(ck, device), ck
    model = build_model(ck["spec"]).to(device)
    model.load_state_dict(ck["state"])
    hp = os.path.join(outdir, "hull.pt")
    if ck["settings"].get("hull") and os.path.exists(hp):
        model = HullField(model, torch.load(hp, map_location=device)["hull"]).to(device)
    model.eval()
    return model, ck


def export_volume(model, rig, prep, times, vox_mm=2.0, chunk=1 << 20):
    """dT on a regular grid at reference-clock `times`: (T, X, Y, Z) float16 kelvin, plus the grid axes."""
    import torch
    lo, hi = np.asarray(prep["lo"]), np.asarray(prep["hi"])
    n = [max(2, int(round((hi[i] - lo[i]) * 1000 / vox_mm)) + 1) for i in range(3)]
    ax = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
    g = [torch.linspace(-1, 1, n[i], device=rig.dev) for i in range(3)]
    G = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).view(-1, 3)
    vols = []
    with torch.no_grad():
        for t in times:
            tn = torch.full((chunk,), float(rig.tnorm(t)), device=rig.dev)
            out = [model(G[i:i + chunk], tn[:len(G[i:i + chunk])]) for i in range(0, len(G), chunk)]
            vols.append(torch.cat(out).view(*n).half().cpu().numpy())
    return np.stack(vols), ax
