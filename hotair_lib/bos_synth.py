"""Synthetic test for the 3D BOS reconstruction: a moving warm breath plume, three cameras like the real rig, and
a capture package in the Mac's format (calib/, sync/, flow/<window>/<camera>.npz) with realistic noise.

World frame: metres, y points down (the plume rises towards -y), the speaker's mouth at the origin, breathing
towards +x. The centre camera (R50, 210 mm) looks along +z; the two R6 IIs (100 mm) sit at +-35 degrees; each
camera's dot board stands behind the speaker on its own line of sight (crossing layout).

Ground truth flow is computed independently of the training code's stencil: the analytic gradient of the
plume's refractive index, integrated densely along each ray, then mapped to pixels through the board geometry.
"""
import json
import math
import os

import numpy as np

from .bos_field import Rig, refractivity
from .package import sha256_file

T0 = 293.15
P_KPA = 98.0


def rig_cameras(cfg=None):
    """Realistic poses and intrinsics. Returns {name: dict(K, R, t, width, height, fps, board_point, board_normal)}."""
    cfg = cfg or {}
    cams = {}
    spec = [("L", +35, 2.0, 2.3, 100, 35.9, 59.94), ("C", 0, 2.1, 2.2, 210, 22.3, 29.97), ("R", -35, 2.0, 2.3, 100, 35.9, 59.94)]
    aim = np.array(cfg.get("aim_m", [0.05, -0.02, 0.0]))
    for name, deg, dist, behind, flen, sensor_w, fps in spec:
        th = math.radians(deg)
        fwd = np.array([math.sin(th), 0.0, math.cos(th)])
        pos = aim - dist * fwd
        z = fwd / np.linalg.norm(fwd)
        x = np.cross(np.array([0, 1.0, 0]), z)           # camera x to the right with y down
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        t = -R @ pos
        W, H = 3840, 2160
        f = flen / sensor_w * W
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
        tilt = math.radians({"L": 8, "C": -5, "R": 12}[name])  # easels not perfectly square to the camera
        nrm = -np.array([math.sin(th + tilt), 0.0, math.cos(th + tilt)])
        cams[name] = dict(K=K, R=R, t=t, width=W, height=H, fps=fps, board_point=aim + behind * fwd, board_normal=nrm)
    return cams


# ---------------------------------------------------------------- plume
PLUME = dict(mouth=np.zeros(3), R=np.eye(3))     # local plume frame (mouth at 0, breath along +x, y down) -> world


def set_plume(mouth, breath_dir, down=(0, 1, 0)):
    """Place the synthetic speaker: mouth position and breathing direction in world coordinates."""
    x = np.asarray(breath_dir, float)
    x = x / np.linalg.norm(x)
    y = np.asarray(down, float) - np.dot(down, x) * x
    y = y / np.linalg.norm(y)
    PLUME.update(mouth=np.asarray(mouth, float), R=np.stack([x, y, np.cross(x, y)], 1))


def plume_blobs(t, seed=0):
    """Gaussian blobs (world centre (3,), radius, amplitude K) of the breath at time t (s)."""
    return [(PLUME["mouth"] + PLUME["R"] @ c, r, A) for c, r, A in _plume_local(t, seed)]


def _plume_local(t, seed=0):
    rng = np.random.default_rng(seed)
    blobs = []
    # a long exhale ("haaaa") from 0.1 to 0.9 s, then a short puff at 1.2 s
    emits = [(0.1 + 0.04 * j, 1.1, 9.0) for j in range(20)] + [(1.20 + 0.03 * j, 1.6, 7.0) for j in range(5)]
    for j, (te, v0, A0) in enumerate(emits):
        a = t - te
        if a <= 0:
            continue
        jit = rng.normal(0, 1, 3)
        tau = 0.35
        dist = v0 * tau * (1 - math.exp(-a / tau))
        dirn = np.array([1.0, 0.12 + 0.02 * jit[0], 0.15 * math.sin(2.1 * j) + 0.03 * jit[1]])
        dirn /= np.linalg.norm(dirn)
        c = np.array([0.0, 0.0, 0.0]) + dist * dirn + np.array([0, -0.06 * a * a - 0.02 * a, 0])
        r = 0.009 + 0.11 * dist + 0.01 * a
        A = A0 * (0.009 / r) ** 2 * math.exp(-a / 2.5)
        if A > 0.02:
            blobs.append((c, r, A))
    return blobs


def dT_and_grad(x, blobs):
    """dT (N,) and its gradient (N, 3) at points x (N, 3), torch."""
    import torch
    dT = torch.zeros(x.shape[0], device=x.device)
    g = torch.zeros_like(x)
    for c, r, A in blobs:
        d = x - torch.tensor(c, dtype=x.dtype, device=x.device)
        e = A * torch.exp(-(d * d).sum(-1) / (2 * r * r))
        dT += e
        g += -e[:, None] * d / (r * r)
    return dT, g


def true_volume(times, lo, hi, vox_mm, device="cuda"):
    import torch
    n = [max(2, int(round((hi[i] - lo[i]) * 1000 / vox_mm)) + 1) for i in range(3)]
    ax = [torch.linspace(float(lo[i]), float(hi[i]), n[i], device=device) for i in range(3)]
    G = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).view(-1, 3)
    out = []
    for t in times:
        out.append(dT_and_grad(G, plume_blobs(t))[0].view(*n).cpu().numpy())
    return np.stack(out)


class _Prep:
    """Minimal 'prep' dict for building a Rig for the ground-truth renderer."""

    def __init__(self, cams, lo, hi):
        self.d = dict(cams={k: dict(K=c["K"], R=c["R"], tvec=c["t"], center=-c["R"].T @ c["t"],
                                    board_point=c["board_point"], board_normal=c["board_normal"], height=c["height"])
                            for k, c in cams.items()},
                      lo=lo, hi=hi, t0=0.0, t1=1.0, n0=refractivity(T0, P_KPA), T0=T0)


def true_flow(rig, ci, u, v, blobs, ns=768, chunk=1 << 16):
    """Ground-truth displacement (N, 2) px: dense integral of the analytic grad_perp n along each straight ray."""
    import torch
    out = []
    for i in range(0, len(u), chunk):
        g = rig.geometry(ci[i:i + chunk], u[i:i + chunk], v[i:i + chunk])
        n = len(g["sB"])
        L = (g["s1"] - g["s0"])[:, None]
        sk = g["s0"][:, None] + (torch.arange(ns, device=rig.dev) + 0.5) / ns * L
        x = g["C"][:, None] + sk[..., None] * g["d"][:, None]
        dT, gr = dT_and_grad(x.reshape(-1, 3), blobs)
        dT, gr = dT.view(n, ns), gr.view(n, ns, 3)
        gn = (-rig.n0 * rig.T0 / (rig.T0 + dT) ** 2)[..., None] * gr        # grad n
        w = (g["sB"][:, None] - sk) * L / ns
        Db = (w[..., None] * gn).sum(1)                                       # (n, 3) board displacement (+ along-ray part)
        S1, S2 = (Db * g["u1"]).sum(-1), (Db * g["u2"]).sum(-1)
        out.append(g["a1"] * S1[:, None] + g["a2"] * S2[:, None])
    return torch.cat(out)


def bent_ray_check(cams, lo, hi, t=0.5, n_rays=64, device="cuda", log=print):
    """Independent check of the forward model: trace rays through the plume with the full ray equation (RK steps in
    float64), intersect the board, project, and compare with the straight-ray first-order model."""
    import torch
    rig = Rig(_Prep(cams, lo, hi).d, device)
    blobs = plume_blobs(t)
    errs = []
    for ci, (k, c) in enumerate(cams.items()):
        # pick rays through the strongest part of the plume as seen by this camera
        X = np.array([b[0] for b in blobs[:6]])
        p = (c["K"] @ (c["R"] @ X.T + c["t"][:, None]))
        uv = (p[:2] / p[2]).T
        rng = np.random.default_rng(ci)
        uv = uv[rng.integers(0, len(uv), n_rays)] + rng.normal(0, 60, (n_rays, 2))
        u = torch.tensor(uv[:, 0], dtype=torch.float32, device=device)
        v = torch.tensor(uv[:, 1], dtype=torch.float32, device=device)
        cit = torch.full((n_rays,), ci, dtype=torch.long, device=device)
        model1 = true_flow(rig, cit, u, v, blobs, ns=2048).double().cpu().numpy()
        # exact: march dx/ds = d, dd/ds = (grad n - (grad n . d) d) / n, in float64
        K, R = c["K"], c["R"]
        C = -R.T @ c["t"]
        d = np.linalg.solve(K, np.c_[uv, np.ones(n_rays)].T).T @ R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        Pb, Nb = c["board_point"], c["board_normal"]
        sB = ((Pb - C) @ Nb) / (d @ Nb)
        B0 = C + sB[:, None] * d
        x, dd = np.broadcast_to(C, d.shape).copy(), d.copy()
        n0 = refractivity(T0, P_KPA)
        steps = 6000
        ds = (sB.max() * 1.02) / steps
        xt = torch.tensor(x, dtype=torch.float64, device=device)
        dt_ = torch.tensor(dd, dtype=torch.float64, device=device)
        hit = torch.zeros(n_rays, dtype=torch.bool, device=device)
        Bh = torch.zeros_like(xt)
        Pbt, Nbt = torch.tensor(Pb, device=device), torch.tensor(Nb, device=device)
        for _ in range(steps):
            dT, gr = dT_and_grad(xt, blobs)
            gn = (-n0 * T0 / (T0 + dT) ** 2)[:, None] * gr
            nn_ = 1 + n0 * T0 / (T0 + dT)
            acc = (gn - (gn * dt_).sum(-1, keepdim=True) * dt_) / nn_[:, None]
            xn = xt + dt_ * ds + 0.5 * acc * ds * ds
            dn = dt_ + acc * ds
            dn = dn / dn.norm(dim=-1, keepdim=True)
            # board crossing in this step
            f0, f1 = ((xt - Pbt) * Nbt).sum(-1), ((xn - Pbt) * Nbt).sum(-1)
            cross = (~hit) & (f0 * f1 <= 0)
            a = (f0 / (f0 - f1 + 1e-300))[:, None]
            Bh = torch.where(cross[:, None], xt + a * (xn - xt), Bh)
            hit |= cross
            xt, dt_ = xn, dn
        Bh = Bh.cpu().numpy()
        pr = lambda X: (lambda q: (q[:2] / q[2]).T)(K @ (R @ X.T + c["t"][:, None]))
        exact = pr(B0) - pr(Bh)       # pattern seen at p sits at proj(Bh) in the reference: D = proj(Bh) - p ... sign below
        exact = -exact
        mag = np.linalg.norm(exact, axis=1)
        e = np.linalg.norm(model1 - exact, axis=1)
        sel = mag > 0.1 * mag.max()
        errs.append((k, float(mag.max()), float(np.median(e[sel] / mag[sel])), float(np.max(e[sel] / mag[sel]))))
        log(f"  forward-model check {k}: max |D| {mag.max():.3f} px; first-order vs exact bent ray: "
            f"median rel. error {np.median(e[sel] / mag[sel]) * 100:.2f}%, max {np.max(e[sel] / mag[sel]) * 100:.2f}%")
    return errs


def cameras_from_package(pkg_root):
    """The real rig: poses, intrinsics and board planes from a package's calib/cameras.json."""
    from .package import Package
    pk = Package(pkg_root)
    fps = {"L": 60000 / 1001, "R": 60000 / 1001, "C": 30000 / 1001}
    return {k: dict(K=c.K, R=c.R, t=c.t, width=c.width, height=c.height, fps=c.fps or fps.get(k, 29.97),
                    board_point=c.board_point, board_normal=c.board_normal) for k, c in pk.cameras().items()}


def make_package(root, duration=2.0, stride=4, snr=None, noise_px=None, cams=None, mouth=None, breath_dir=None,
                 seed=0, device="cuda", log=print, t_start=100.0):
    """Write a synthetic capture package. stride: flow-grid pixels per native pixel (the real package uses 1).
    noise_px: per-camera noise (native px per flow pixel); otherwise snr: peak |D| / noise."""
    import torch
    import torch.nn.functional as Fn
    snr = snr or {"L": 1.2, "C": 4.0, "R": 1.2}          # peak |D| / noise per flow pixel, from the earlier tests
    cams = cams or rig_cameras()
    if mouth is not None:
        set_plume(mouth, breath_dir if breath_dir is not None else [1, 0, 0])
    else:
        set_plume(np.zeros(3), [1, 0, 0])
    m = PLUME["mouth"]
    lo, hi = m - 0.30, m + 0.30                              # region for the ground-truth integral
    rig = Rig(_Prep(cams, lo, hi).d, device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    os.makedirs(os.path.join(root, "flow", "w1"), exist_ok=True)
    os.makedirs(os.path.join(root, "calib"), exist_ok=True)
    os.makedirs(os.path.join(root, "sync"), exist_ok=True)
    meta = {}
    for ci, (k, c) in enumerate(cams.items()):
        W, H = c["width"] // stride, c["height"] // stride
        u = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * stride - 0.5
        v = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * stride - 0.5
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        uu, vv = uu.reshape(-1), vv.reshape(-1)
        cit = torch.full_like(uu, ci, dtype=torch.long)
        g = rig.geometry(cit, uu, vv)
        hitbox = g["s1"] > g["s0"]
        # the speaker's head (sphere behind the mouth) hides the board
        hc = torch.tensor(PLUME["mouth"] + PLUME["R"] @ np.array([-0.10, -0.03, 0.0]), dtype=torch.float32, device=device)
        oc = g["C"] - hc
        bq = (oc * g["d"]).sum(-1)
        head = (bq * bq - ((oc * oc).sum(-1) - 0.095 ** 2)) > 0
        nF = int(round(duration * c["fps"]))
        ts = t_start + np.arange(nF) / c["fps"]
        clean = torch.zeros(nF, H * W, 2, device=device)
        idx = torch.nonzero(hitbox).squeeze(1)
        for i, tt in enumerate(ts):
            clean[i, idx] = true_flow(rig, cit[idx], uu[idx], vv[idx], plume_blobs(tt - t_start))
        clean = clean.view(nF, H, W, 2)
        peak = float(torch.quantile(clean.norm(dim=-1).flatten()[::7], 0.9995))
        sigma = float(noise_px[k]) if noise_px else peak / snr[k]
        # spatially correlated noise like DIS flow (~8 native px patches), plus a few outliers and a little shake
        ks = max(1.0, 3.0 / stride)
        rad = int(3 * ks) + 1
        xg = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
        k1 = torch.exp(-xg ** 2 / (2 * ks * ks))
        k1 = k1 / k1.norm()
        noisy = torch.empty(nF, H, W, 2, dtype=torch.float16)
        conf = torch.empty(nF, H, W, dtype=torch.float16)
        valid = torch.empty(nF, H, W, dtype=torch.bool)
        shake = rng.normal(0, 0.15 * sigma, (nF, 2)).cumsum(0) * 0.2
        for i in range(nF):
            wn = torch.randn(2, 1, H + 2 * rad, W + 2 * rad, device=device, generator=gen)
            n_ = Fn.conv2d(Fn.conv2d(wn, k1.view(1, 1, -1, 1)), k1.view(1, 1, 1, -1))[:, 0].permute(1, 2, 0)
            out = (torch.rand(H, W, device=device, generator=gen) < 5e-4)
            n_ = n_ * sigma + out[..., None] * torch.randn(H, W, 2, device=device, generator=gen) * 20 * sigma
            # stored like the real package: reference -> frame, i.e. minus the model's D (frame -> reference)
            noisy[i] = (-clean[i] + n_ + torch.tensor(shake[i], device=device, dtype=torch.float32)).half().cpu()
            conf[i] = (0.7 + 0.3 * torch.rand(H, W, device=device, generator=gen)).half().cpu()
            valid[i] = (~head.view(H, W)).cpu()
        np.savez(os.path.join(root, "flow", "w1", f"{k}.npz"), dx=noisy[..., 0].numpy(), dy=noisy[..., 1].numpy(),
                 confidence=conf.numpy(), valid=valid.numpy(), t=ts, scale_to_native=np.float32(stride),
                 noise_px=np.float32(sigma), ref_frames=np.array([0, 10]), removed_shake=shake.astype(np.float32))
        meta[k] = dict(peak_px=peak, sigma_px=sigma, frames=nF)
        log(f"  synthetic {k}: {W}x{H} flow grid (x{stride}), {nF} frames at {c['fps']:.3f} fps, peak |D| {peak:.3f} px, "
            f"noise {sigma:.3f} px per flow pixel (peak SNR {peak / sigma:.1f}), head hides {head.float().mean() * 100:.0f}% of the frame")
    json.dump({"reference_camera": "C", "cameras": {k: dict(
        fx=c["K"][0, 0], fy=c["K"][1, 1], cx=c["K"][0, 2], cy=c["K"][1, 2], width=c["width"], height=c["height"], fps=c["fps"],
        R=c["R"].tolist(), t=c["t"].tolist(), board_plane=dict(point=c["board_point"].tolist(), normal=c["board_normal"].tolist()),
        method="synthetic", error=0.0) for k, c in cams.items()}}, open(os.path.join(root, "calib", "cameras.json"), "w"), indent=1)
    json.dump({"reference_camera": "C", "offsets": {k: 0.0 for k in cams}}, open(os.path.join(root, "sync", "offsets.json"), "w"))
    json.dump({"windows": [{"name": "w1", "start": t_start, "end": t_start + duration}]}, open(os.path.join(root, "sync", "takes.json"), "w"))
    meta["flow_convention"] = "reference -> frame (as the real package); prepare with flow_sign -1 (default)"
    meta["plume"] = dict(mouth=PLUME["mouth"].tolist(), R=PLUME["R"].tolist(), t_start=t_start)
    json.dump(meta, open(os.path.join(root, "synthetic.json"), "w"), indent=1)
    files = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs if not f.startswith(".")]
    json.dump({"files": [{"path": p, "size": os.path.getsize(os.path.join(root, p)), "sha256": sha256_file(os.path.join(root, p))}
                         for p in sorted(files) if p != "manifest.json"]}, open(os.path.join(root, "manifest.json"), "w"), indent=1)
    return cams, meta


def evaluate(run_dir, t_start=100.0, device="cuda:0", log=print, pkg_root=None):
    """Compare a run's dT_volume.npy with the true plume: errors in kelvin, and a slice figure."""
    import cv2
    if pkg_root and os.path.exists(os.path.join(pkg_root, "synthetic.json")):
        pl = json.load(open(os.path.join(pkg_root, "synthetic.json"))).get("plume")
        if pl:
            PLUME.update(mouth=np.array(pl["mouth"]), R=np.array(pl["R"]))
            t_start = pl.get("t_start", t_start)
    from .bos_render import LUT_DIV, LUT_HEAT, colorbar, colorize, label
    vol = np.load(os.path.join(run_dir, "dT_volume.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(run_dir, "dT_volume.json")))
    ax = [np.array(a) for a in meta["axes_m"]]
    times = np.array(meta["times_s"])
    lo, hi = np.array([a[0] for a in ax]), np.array([a[-1] for a in ax])
    vox = meta["vox_mm"] / 1000
    rows, figs = [], []
    pick = np.linspace(0, len(times) - 1, 5).round().astype(int)
    for ti in range(len(times)):
        tru = true_volume([times[ti] - t_start], lo, hi, meta["vox_mm"], device)[0]
        rec = vol[ti].astype(np.float32)
        plume = (tru > 0.2) | (rec > 0.2)
        e = rec - tru
        hot = tru > 0.5 * tru.max()
        com_t = (np.stack(np.meshgrid(*ax, indexing="ij"), -1) * tru[..., None]).reshape(-1, 3).sum(0) / max(tru.sum(), 1e-9)
        com_r = (np.stack(np.meshgrid(*ax, indexing="ij"), -1) * rec[..., None]).reshape(-1, 3).sum(0) / max(rec.sum(), 1e-9)
        rows.append(dict(t=float(times[ti]), true_max=float(tru.max()), rec_max=float(rec.max()),
                         rmse_box=float(np.sqrt((e ** 2).mean())), rmse_plume=float(np.sqrt((e[plume] ** 2).mean())) if plume.any() else 0,
                         mae_plume=float(np.abs(e[plume]).mean()) if plume.any() else 0,
                         bias_hot=float(e[hot].mean()) if hot.any() else 0,
                         heat_ratio=float(rec.sum() / max(tru.sum(), 1e-9)),
                         corr=float(np.corrcoef(rec.ravel(), tru.ravel())[0, 1]) if tru.max() > 0 else float("nan"),
                         centroid_err_mm=(np.abs(com_r - com_t) * 1000).tolist()))
        if ti in pick:
            iz = int(np.argmin(np.abs(ax[2] - com_t[2])))
            iy = int(np.argmin(np.abs(ax[1] - com_t[1])))
            lim = max(float(tru.max()), 0.5)
            tiles = []
            for name, a in (("true", tru), ("reconstructed", rec)):
                for sl, nm in ((a[:, :, iz].T, f"x-y z={ax[2][iz]:+.3f}"), (a[:, iy, :].T, f"x-z y={ax[1][iy]:+.3f}")):
                    tiles.append(label(cv2.resize(colorize(sl, lim, LUT_HEAT), None, fx=2, fy=2), f"{name} {nm}", scale=0.5))
            for sl, nm in ((e[:, :, iz].T, "error x-y"), (e[:, iy, :].T, "error x-z")):
                tiles.append(label(cv2.resize(colorize(sl, lim / 2, LUT_DIV, True), None, fx=2, fy=2), nm, scale=0.5))
            hmax = max(t.shape[0] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 3, cv2.BORDER_CONSTANT) for t in tiles]
            fr = np.hstack(tiles + [colorbar(hmax, lim, LUT_HEAT, "K")])
            label(fr, f"t = {times[ti] - t_start:.2f} s   true max {tru.max():.2f} K   rec max {rec.max():.2f} K", (8, hmax - 10), 0.55)
            figs.append(fr)
    W = max(f.shape[1] for f in figs)
    cv2.imwrite(os.path.join(run_dir, "synthetic_truth_vs_reconstruction.png"),
                np.vstack([cv2.copyMakeBorder(f, 0, 0, 0, W - f.shape[1], cv2.BORDER_CONSTANT) for f in figs]))
    act = [r for r in rows if r["true_max"] > 0.3]
    summ = {k: float(np.mean([r[k] for r in act])) for k in ("true_max", "rec_max", "rmse_box", "rmse_plume", "mae_plume", "bias_hot", "heat_ratio", "corr")}
    summ["centroid_err_mm_xyz"] = np.mean([r["centroid_err_mm"] for r in act], 0).tolist()
    json.dump(dict(summary=summ, frames=rows), open(os.path.join(run_dir, "synthetic_eval.json"), "w"), indent=1)
    log("  synthetic eval (frames with plume): " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {np.round(v, 1)}" for k, v in summ.items()))
    return summ
