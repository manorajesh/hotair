"""Realistic synthetic BOS data on the real rig: a small Boussinesq fluid simulation of speech breath and body heat.

Truth (known exactly):
- body: the real speaker's visual hull (carved from a real window's masks) held warm, so a boundary layer forms and a
  slow plume rises from it (spun up for several seconds first);
- breath: puffs per syllable from the mouth (5-15 K at the lips, 0.5-3 m/s), plus a slow nose exhale;
- a gentle, slowly turning background draft.
Breath heat and body heat are carried as two separate scalars (the equations are linear in them; buoyancy uses the
sum), so a body/breath split has an exact reference. Velocity is saved too.

Measurements: every camera's bins of a real prepared window (same geometry, bins, times and valid masks), rendered
through the validated BOS forward model with many samples per ray over a domain larger than the reconstruction box,
plus noise with each camera's measured sigma, spatial correlation, frame-to-frame correlation and fixed-pattern share.
The result is a drop-in prep.pt for bos3d.py train/render, and a truth file for evaluate().
"""
import json
import math
import os
import time

import numpy as np

G = 9.81


# ------------------------------------------------------------------------------------------------ grids and hull
def _sim_grid(lo, hi, dx, device):
    import torch
    n = [int(math.ceil((hi[i] - lo[i]) / dx)) for i in range(3)]
    hi = [lo[i] + n[i] * dx for i in range(3)]
    ax = [torch.linspace(lo[i] + dx / 2, hi[i] - dx / 2, n[i], device=device) for i in range(3)]
    return n, np.asarray(hi), ax


def _board_region(Wt):
    """A camera's board area in bins: the convex hull of every bin that is valid in any frame (the board is a printed
    rectangle, so its image is convex; the person is a notch or hole inside it)."""
    import cv2
    import torch
    anyv = (Wt.float() > 0).any(0).cpu().numpy().astype(np.uint8)
    ys, xs = np.nonzero(anyv)
    m = np.zeros_like(anyv)
    if len(xs) > 3:
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        cv2.fillPoly(m, [hull], 1)
    return torch.from_numpy(m.astype(bool)).to(Wt.device)


def person_hull(prep, rig, data, xw, t_index_frac=0.5, board_cover=0.5):
    """Speaker's visual hull at one time: points that land on the board region in >= 2 cameras and on that camera's
    invalid (person) mask in every camera where they land on the board. Board region = convex hull of the bins valid
    in any frame. xw: (N, 3) world points -> bool (N,)."""
    import torch
    n_board = torch.zeros(len(xw), device=xw.device)
    n_person = torch.zeros(len(xw), device=xw.device)
    for c in data.cams:
        ci = c["ci"]
        fx, fy, cx, cy = rig.K[ci]
        Xc = xw @ rig.R[ci].T + rig.tv[ci]
        z = Xc[:, 2].clamp(min=1e-6)
        u, v = fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy
        du, dv = (c["u"][1] - c["u"][0]), (c["v"][1] - c["v"][0])
        ix = torch.round((u - c["u"][0]) / du).long()
        iy = torch.round((v - c["v"][0]) / dv).long()
        ok = (ix >= 0) & (ix < c["W"]) & (iy >= 0) & (iy < c["H"]) & (Xc[:, 2] > 0)
        ixc, iyc = ix.clamp(0, c["W"] - 1), iy.clamp(0, c["H"] - 1)
        board = _board_region(c["Wt"])                                           # (H, W) bool
        ti = int(round(t_index_frac * (c["T"] - 1)))
        inval = c["Wt"][ti].float() <= 0
        on_board = ok & board[iyc, ixc]
        n_board += on_board.float()
        n_person += (on_board & inval[iyc, ixc]).float()
    return (n_board >= 2) & (n_person == n_board)


# ------------------------------------------------------------------------------------------------ fluid solver
class Fluid:
    """Incompressible Boussinesq flow on a periodic box with sponge edges; semi-Lagrangian advection, FFT projection."""

    def __init__(s, n, dx, device, solid, sponge_m=0.08, kappa=1e-4, nu=1e-4, T0=293.15):
        import torch
        s.n, s.dx, s.dev, s.T0 = n, dx, device, T0
        s.solid = solid.float()                                       # (X, Y, Z) 1 inside the body
        s.u = torch.zeros(3, *n, device=device)
        s.Tb = torch.zeros(*n, device=device)                         # breath heat (K)
        s.Tk = torch.zeros(*n, device=device)                         # body heat (K)
        s.kappa, s.nu = kappa, nu
        # sponge: 1 in the interior, -> 0 within sponge_m of the domain faces
        idx = [torch.arange(k, device=device, dtype=torch.float32) for k in n]
        dist = [torch.minimum(i + 0.5, k - i - 0.5) * dx for i, k in zip(idx, n)]
        w = [(d / sponge_m).clamp(0, 1) for d in dist]
        s.sponge = w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]
        # Fourier symbols for the projection (periodic, 2nd-order consistent)
        k = [torch.fft.fftfreq(m, d=1.0, device=device) * 2 * math.pi for m in n]
        KX, KY, KZ = torch.meshgrid(*k, indexing="ij")
        s.lap = -(4 / dx ** 2) * (torch.sin(KX / 2) ** 2 + torch.sin(KY / 2) ** 2 + torch.sin(KZ / 2) ** 2)
        s.lap[0, 0, 0] = 1.0
        s.dk = [(torch.exp(1j * K) - 1) / dx for K in (KX, KY, KZ)]    # forward difference symbols
        s.dkb = [(1 - torch.exp(-1j * K)) / dx for K in (KX, KY, KZ)]  # backward difference symbols
        g = [torch.linspace(-1, 1, m, device=device) for m in n]
        s.base = torch.stack(torch.meshgrid(*g, indexing="ij"), -1)  # (X, Y, Z, 3) in [-1, 1], align_corners=True

    def _advect(s, fields, dt):
        """Semi-Lagrangian: sample each field at x - u dt (trilinear)."""
        import torch
        import torch.nn.functional as Fn
        step = torch.stack([s.u[i] * dt / (s.dx * (s.n[i] - 1) / 2) for i in range(3)], -1)
        pos = (s.base - step)                                        # (X, Y, Z, 3) in (x, y, z) order
        grid = pos[..., [2, 1, 0]][None]                             # grid_sample wants (z?, ...) -> last dim = (W, H, D)
        out = []
        for f in fields:
            out.append(Fn.grid_sample(f[None, None] if f.dim() == 3 else f[None], grid, align_corners=True,
                                      padding_mode="border")[0])
        return [o[0] if f.dim() == 3 else o for o, f in zip(out, fields)]

    def _diffuse(s, f, coef, dt):
        import torch.nn.functional as Fn
        if coef <= 0:
            return f
        lapf = (Fn.pad(f[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0])
        L = (lapf[2:, 1:-1, 1:-1] + lapf[:-2, 1:-1, 1:-1] + lapf[1:-1, 2:, 1:-1] + lapf[1:-1, :-2, 1:-1]
             + lapf[1:-1, 1:-1, 2:] + lapf[1:-1, 1:-1, :-2] - 6 * f) / s.dx ** 2
        return f + coef * dt * L

    def _project(s):
        import torch
        U = [torch.fft.fftn(s.u[i]) for i in range(3)]
        div = sum(s.dkb[i] * U[i] for i in range(3))
        p = div / s.lap
        p[0, 0, 0] = 0
        for i in range(3):
            U[i] = U[i] - s.dk[i] * p
        s.u = torch.stack([torch.fft.ifftn(U[i]).real for i in range(3)])

    def step(s, dt, draft, body_K, inject=None):
        """draft: (3,) far-field velocity; body_K: body heat held inside the solid; inject: list of
        (mask (X,Y,Z) float 0..1, T_K, velocity (3,)) breath sources."""
        import torch
        s.u = torch.stack(s._advect([s.u[0], s.u[1], s.u[2]], dt))
        s.Tb, s.Tk = s._advect([s.Tb, s.Tk], dt)
        for i in range(3):
            s.u[i] = s._diffuse(s.u[i], s.nu, dt)
        s.Tb = s._diffuse(s.Tb, s.kappa, dt)
        s.Tk = s._diffuse(s.Tk, s.kappa, dt)
        # buoyancy: warm air rises (y is down in the world frame)
        s.u[1] = s.u[1] - G * (s.Tb + s.Tk) / s.T0 * dt
        # breath sources (velocity forcing and heat)
        if inject:
            for m, TK, vel in inject:
                s.Tb = s.Tb * (1 - m) + TK * m
                for i in range(3):
                    s.u[i] = s.u[i] * (1 - m) + float(vel[i]) * m
        # body: held warm inside, no flow inside
        s.Tk = s.Tk * (1 - s.solid) + body_K * s.solid
        s.Tb = s.Tb * (1 - s.solid)
        # sponge towards the draft at the faces; heat leaves
        for i in range(3):
            s.u[i] = draft[i] + (s.u[i] - draft[i]) * s.sponge
        s.Tb, s.Tk = s.Tb * s.sponge, s.Tk * s.sponge
        s._project()
        s.u = s.u * (1 - s.solid)


# ------------------------------------------------------------------------------------------------ scenario
DEFAULT_SCENARIO = dict(
    dx_m=0.006, margin_m=[0.2, 0.4, 0.2], margin_hi_m=[0.2, 0.1, 0.2],
    duration_s=3.0, spinup_s=8.0, dt_spin=1 / 60, dt=1 / 240,
    body_K=4.0, kappa=1e-4, nu=1e-4,
    mouth_below_top_m=0.13, breath_dir_deg_down=25.0, breath_dir_yaw_deg=0.0, mouth_radius_m=0.012,
    # syllable puffs (start s, duration s, speed m/s, T at the lips K) and one nose exhale
    puffs=[[0.15, 0.22, 1.6, 11.0], [0.50, 0.15, 2.6, 13.0], [0.75, 0.30, 1.0, 9.0], [1.25, 0.18, 2.2, 12.0],
           [1.55, 0.12, 3.0, 14.0], [1.80, 0.25, 0.8, 7.0], [2.35, 0.20, 1.9, 10.0]],
    nose=[2.6, 0.9, 0.6, 7.0], nose_below_mouth_m=-0.03, nose_dir_deg_down=55.0,
    draft_speed=0.05, draft_turn_deg_per_s=15.0, seed=0,
)


# ------------------------------------------------------------------------------------------------ measurements
def _corr_noise(shape, sigma, blur_bins, rho1, fixed, gen):
    """Noise (T, H, W, 2): fixed-pattern share `fixed` of the variance + AR(1) in time (lag-1 corr rho1 for the rest),
    Gaussian-blurred in space by blur_bins, scaled to per-bin std sigma."""
    import torch
    import torch.nn.functional as Fn
    T, H, W = shape

    def blur(x):
        if blur_bins <= 0:
            return x
        r = int(3 * blur_bins) + 1
        k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * blur_bins ** 2)); k /= k.sum()
        x = Fn.conv2d(x, k.view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1), padding=(0, r), groups=x.shape[1])
        return Fn.conv2d(x, k.view(1, 1, -1, 1).expand(x.shape[1], 1, -1, 1), padding=(r, 0), groups=x.shape[1])

    def unit():
        x = blur(torch.randn(1, 2, H, W, generator=gen))[0]
        return x / x.std()

    stat = unit()
    out = torch.empty(T, H, W, 2)
    a = unit()
    for t in range(T):
        if t:
            a = rho1 * a + math.sqrt(1 - rho1 ** 2) * unit()
        out[t] = (math.sqrt(fixed) * stat + math.sqrt(1 - fixed) * a).permute(1, 2, 0)
    return out * sigma


def _blur_for_corr(target, H=128, W=128):
    """Gaussian blur (in bins) whose 4x4-block variance ratio gives the effective independent fraction `target`
    (as computed in bos_field.prepare)."""
    import torch
    gen = torch.Generator().manual_seed(1)
    best, bb = None, 0.0
    for b in np.linspace(0.0, 3.0, 31):
        x = _corr_noise((1, H, W), 1.0, b, 0.0, 0.0, gen)[0, ..., 0]
        blk = x[:H // 4 * 4, :W // 4 * 4].reshape(H // 4, 4, W // 4, 4).mean((1, 3))
        corr = float(np.clip((1 / 16) / max(float(blk.std() / x.std()) ** 2, 1e-9), 1 / 16, 1.0))
        if best is None or abs(corr - target) < best:
            best, bb = abs(corr - target), b
    return bb


NOISE = dict(C=dict(rho1=0.53, fixed=0.06), L=dict(rho1=0.65, fixed=0.09), R=dict(rho1=0.74, fixed=0.08))


class GridField(__import__("torch").nn.Module):
    """dT(x) of one simulated instant on the truth grid (cell centres at lo + (i + 0.5) dx); time is ignored.
    Coordinates normalised to the truth domain (use a Rig built with the truth's lo/hi)."""

    def __init__(s, V):
        super().__init__()
        s.V = V                                                      # (X, Y, Z) float

    def forward(s, xn, tn):
        import torch.nn.functional as Fn
        g = xn[:, [2, 1, 0]].view(1, -1, 1, 1, 3)
        return Fn.grid_sample(s.V[None, None], g, align_corners=False, padding_mode="zeros").view(-1)


def _crop_prep(prep, t0, t1):
    newp = {k: v for k, v in prep.items() if k != "cams"}
    newp["t0"], newp["t1"] = t0, t1
    newp["cams"] = {}
    for k, c in prep["cams"].items():
        tt = np.asarray(c["t"])
        sel = np.nonzero((tt >= t0 - 1e-6) & (tt <= t1 + 1e-6))[0]
        cc = dict(c)
        cc["t"] = tt[sel]
        cc["D"] = c["D"][sel].clone()
        cc["W"] = c["W"][sel].clone()
        newp["cams"][k] = cc
    return newp


def restats(newp, log=print):
    """Recompute each camera's noise sigma, correlation and signal-bin index from its (synthetic) D, the same way
    bos_field.prepare does for real data (so the trainer sees what the real pipeline would estimate)."""
    import torch
    import torch.nn.functional as Fn
    zs = float(newp["settings"].get("signal_z", 3.0))
    for k, p in newp["cams"].items():
        D, Wt = p["D"].float(), p["W"].float()
        good = Wt > 0.5
        x = D[good]
        med = x.median(0).values
        sigma = float((1.4826 * (x - med).abs().median(0).values).mean())
        Tn, H, W = Wt.shape
        H4, W4 = H // 4 * 4, W // 4 * 4
        blk = D[:, :H4, :W4].reshape(Tn, H4 // 4, 4, W4 // 4, 4, 2).mean((2, 4))
        okb = good[:, :H4, :W4].reshape(Tn, H4 // 4, 4, W4 // 4, 4).all(4).all(2)
        sb = 1.4826 * (blk[okb] - blk[okb].median(0).values).abs().median(0).values.mean()
        corr = float(np.clip((1 / 16) / max(float(sb / sigma) ** 2, 1e-9), 1 / 16, 1.0))
        mag = (D.norm(dim=-1) / sigma) * good
        sm = Fn.avg_pool2d(mag[:, None], 3, 1, 1)[:, 0]
        p.update(sigma=sigma, corr=corr, sig_idx=torch.nonzero((sm > zs).reshape(-1)).squeeze(1).int())
        log(f"  {k}: estimated sigma {sigma:.4f} px, independent fraction {corr:.2f}, "
            f"{len(p['sig_idx']) / max(int(good.sum()), 1) * 100:.2f}% signal bins")
    return newp


def run(prep_path, out_dir, scen=None, ns=512, h_mm=1.0, noise_scale=1.0, device="cuda:0", log=print, seed=0,
        eval_fps=30.0):
    """Simulate the scenario on the real rig of prep_path; render every camera frame at its own time; add noise.
    Writes out_dir/prep.pt (drop-in, cropped to the simulated span), truth.npz (breath/body heat at eval_fps on the
    6 mm grid, velocity at 12 mm), truth.json."""
    import torch
    import torch.nn.functional as Fn
    from .bos_field import Rig, Data, predict_frame
    sc = dict(DEFAULT_SCENARIO)
    sc.update(scen or {})
    prep = torch.load(prep_path, weights_only=False, mmap=True)
    t0 = float(prep["t0"])
    t1 = t0 + sc["duration_s"]
    newp = _crop_prep(prep, t0, t1)
    lo = np.asarray(prep["lo"]) - np.asarray(sc["margin_m"])
    hi = np.asarray(prep["hi"]) + np.asarray(sc["margin_hi_m"])
    n, hi, ax = _sim_grid(lo, hi, sc["dx_m"], device)
    tp = dict(newp)
    tp["lo"], tp["hi"] = lo, hi
    rig = Rig(tp, device)
    data = Data(tp, rig, device)
    X, Y, Z = torch.meshgrid(*ax, indexing="ij")
    xw = torch.stack([X, Y, Z], -1).view(-1, 3)
    solid = person_hull(tp, rig, data, xw).view(*n)
    sf = solid.float()[None, None]
    sf = Fn.max_pool3d(sf, 3, 1, 1)
    sf = -Fn.max_pool3d(-sf, 3, 1, 1)
    solid = (Fn.avg_pool3d(sf, 3, 1, 1)[0, 0] > 0.5)
    if solid.sum() < 100:
        raise RuntimeError("person hull is empty: check the masks")
    # keep the largest connected piece (board-edge overlaps leave thin slabs and specks in the air)
    from scipy import ndimage
    lab, nlab = ndimage.label(solid.cpu().numpy())
    if nlab > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, nlab + 1))
        solid = torch.from_numpy(lab == (1 + int(np.argmax(sizes)))).to(device)
    pts = xw[solid.view(-1)]
    top = float(pts[:, 1].min())                                    # y down: smallest y = top of the head
    head = pts[pts[:, 1] < top + 0.20]
    hx, hz = float(head[:, 0].median()), float(head[:, 2].median())
    my = top + sc["mouth_below_top_m"]
    ring = pts[((pts[:, 1] - my).abs() < 0.015) & ((pts[:, 0] - hx).abs() < 0.06)]
    face_z = float(ring[:, 2].min()) if len(ring) else hz - 0.09   # camera C at the origin looks +z: face at smaller z
    mouth = np.array([hx, my, face_z - 0.012])
    dd = math.radians(sc["breath_dir_deg_down"]); yw = math.radians(sc["breath_dir_yaw_deg"])
    bdir = np.array([math.sin(yw) * math.cos(dd), math.sin(dd), -math.cos(yw) * math.cos(dd)])
    nd = math.radians(sc["nose_dir_deg_down"])
    ndir = np.array([0.0, math.sin(nd), -math.cos(nd)])
    nose = mouth + np.array([0, sc["nose_below_mouth_m"], 0.004])
    log(f"  sim grid {n} at {sc['dx_m'] * 1000:.0f} mm over {lo.round(3)} .. {hi.round(3)} m; body {int(solid.sum())} cells; "
        f"top of head y={top:.3f}, mouth {mouth.round(3)}, breath dir {bdir.round(2)}")

    def ball(p, r):
        d2 = (X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2
        return torch.clamp(1.5 - d2.sqrt() / r, 0, 1) * (1 - solid.float())

    mball, nball = ball(mouth, sc["mouth_radius_m"]), ball(nose, sc["mouth_radius_m"] * 0.8)
    fl = Fluid(n, sc["dx_m"], device, solid, kappa=sc["kappa"], nu=sc["nu"], T0=float(prep["T0"]))

    def draft(t):
        a = math.radians(sc["draft_turn_deg_per_s"] * t)
        return [sc["draft_speed"] * math.cos(a), 0.0, sc["draft_speed"] * math.sin(a)]

    ts = time.time()
    tt = -sc["spinup_s"]
    while tt < 0:
        fl.step(sc["dt_spin"], draft(tt), sc["body_K"])
        tt += sc["dt_spin"]
    log(f"  spin-up {sc['spinup_s']:.0f} s in {time.time() - ts:.0f} s; body plume max {float(fl.Tk[~solid].max()):.2f} K")
    todo = [(float(t), c["name"], i) for c in data.cams for i, t in enumerate(np.asarray(newp["cams"][c["name"]]["t"]))]
    todo.sort()
    ev_times = list(np.arange(t0, t1 + 1e-9, 1 / eval_fps))
    P = {c["name"]: torch.zeros(c["T"], c["H"], c["W"], 2) for c in data.cams}
    cams = {c["name"]: c for c in data.cams}
    Tb_out, Tk_out, U_out, t_out = [], [], [], []
    tt, k, ke = 0.0, 0, 0
    ts = time.time()
    while k < len(todo) or ke < len(ev_times):
        inject = []
        for st, du, sp, TK in sc["puffs"]:
            if st <= tt < st + du:
                inject.append((mball, TK, bdir * sp * math.sin(math.pi * (tt - st) / du) ** 0.5))
        st, du, sp, TK = sc["nose"]
        if st <= tt < st + du:
            inject.append((nball, TK, ndir * sp * math.sin(math.pi * (tt - st) / du) ** 0.5))
        fl.step(sc["dt"], draft(tt), sc["body_K"], inject)
        tt += sc["dt"]
        now = t0 + tt
        if k < len(todo) and todo[k][0] <= now + 1e-9:
            field = GridField((fl.Tb + fl.Tk).float())
            while k < len(todo) and todo[k][0] <= now + 1e-9:
                _, name, i = todo[k]
                with torch.no_grad():
                    P[name][i] = predict_frame(field, rig, cams[name], i, ns=ns, h=h_mm / 1000).cpu()
                k += 1
        while ke < len(ev_times) and ev_times[ke] <= now + 1e-9:
            Tb_out.append(fl.Tb.half().cpu()); Tk_out.append(fl.Tk.half().cpu())
            U_out.append(Fn.avg_pool3d(fl.u[None], 2)[0].half().cpu())
            t_out.append(now)
            ke += 1
    log(f"  simulated {sc['duration_s']:.1f} s and rendered {len(todo)} camera frames ({ns} samples/ray) in "
        f"{time.time() - ts:.0f} s; breath max {max(float(t.float().max()) for t in Tb_out):.1f} K")
    gen = torch.Generator().manual_seed(seed)
    for name, Pc in P.items():
        sig = float(prep["cams"][name]["sigma"]) * noise_scale
        bb = _blur_for_corr(float(prep["cams"][name]["corr"]))
        nz = _corr_noise(tuple(Pc.shape[:3]), sig, bb, NOISE[name]["rho1"], NOISE[name]["fixed"], gen)
        W = newp["cams"][name]["W"].float()
        newp["cams"][name]["D"] = torch.where((W > 0)[..., None], Pc + nz, torch.zeros_like(Pc)).half()
        newp["cams"][name]["D_clean"] = torch.where((W > 0)[..., None], Pc, torch.zeros_like(Pc)).half()
        snr = float(Pc[W > 0.5].norm(dim=-1).quantile(0.999) / sig) if (W > 0.5).any() else float("nan")
        log(f"  {name}: noise sigma {sig:.4f} px, blur {bb:.1f} bins, lag-1 {NOISE[name]['rho1']}, fixed {NOISE[name]['fixed']}; "
            f"99.9th pct of |clean D| = {snr:.1f} sigma")
    restats(newp, log)
    newp["synthetic"] = dict(scenario=sc, ns=ns, h_mm=h_mm, noise_scale=noise_scale, seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(newp, os.path.join(out_dir, "prep.pt"))
    np.savez(os.path.join(out_dir, "truth.npz"), Tb=torch.stack(Tb_out).numpy(), Tk=torch.stack(Tk_out).numpy(),
             U=torch.stack(U_out).numpy(), times=np.asarray(t_out), lo=lo, hi=hi, dx=sc["dx_m"],
             solid=solid.cpu().numpy(), mouth=mouth, breath_dir=bdir)
    json.dump(dict(scenario=sc, lo=lo.tolist(), hi=hi.tolist(), n=n, mouth=mouth.tolist(), breath_dir=bdir.tolist(),
                   eval_frames=len(t_out), t0=t0, t1=t1, velocity_mm=sc["dx_m"] * 2000),
              open(os.path.join(out_dir, "truth.json"), "w"), indent=1)
    return out_dir

# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(run_dir, truth_path, out_json=None, device="cuda:0", log=print, breath_run_key=None):
    """Compare a trained run with the truth inside the reconstruction box, on the truth grid (6 mm).
    Reports: RMSE (K) in the box and in warm air (truth > 0.5 K), bias on hot air (truth > 2 K), heat ratio,
    correlation, breath-plume centroid error per axis (cm) on frames with breath, peak ratio."""
    import torch
    from .bos_field import load
    prep = torch.load(os.path.join(run_dir, "prep.pt"), weights_only=False, mmap=True)
    model, ck = load(run_dir, prep, device)
    tr = np.load(truth_path)
    lo_b, hi_b = np.asarray(prep["lo"]), np.asarray(prep["hi"])
    lo_t, dx = np.asarray(tr["lo"]), float(tr["dx"])
    n = tr["Tb"].shape[1:]
    ax = [lo_t[i] + (np.arange(n[i]) + 0.5) * dx for i in range(3)]
    sl = [np.nonzero((a >= lo_b[i]) & (a <= hi_b[i]))[0] for i, a in enumerate(ax)]
    sub = [a[s] for a, s in zip(ax, sl)]
    X, Y, Z = np.meshgrid(*sub, indexing="ij")
    xw = torch.tensor(np.stack([X, Y, Z], -1).reshape(-1, 3), dtype=torch.float32, device=device)
    xn = 2 * (xw - torch.tensor(lo_b, device=device, dtype=torch.float32)) / torch.tensor(hi_b - lo_b, device=device,
                                                                                          dtype=torch.float32) - 1
    times = tr["times"]
    solid = tr["solid"][np.ix_(*sl)]
    rows = []
    for fi in range(0, len(times), 3):
        tn = 2 * (times[fi] - prep["t0"]) / (prep["t1"] - prep["t0"]) - 1
        with torch.no_grad():
            rec = torch.cat([model(xn[j:j + 2 ** 20], torch.full((len(xn[j:j + 2 ** 20]),), float(tn), device=device))
                             for j in range(0, len(xn), 2 ** 20)]).cpu().numpy().reshape(X.shape)
        tb = tr["Tb"][fi][np.ix_(*sl)].astype(np.float32)
        tk = tr["Tk"][fi][np.ix_(*sl)].astype(np.float32)
        tt = tb + tk
        air = ~solid
        warm = air & (tt > 0.5)
        hot = air & (tt > 2.0)
        r = dict(t=float(times[fi]),
                 rmse_box=float(np.sqrt(((rec - tt)[air] ** 2).mean())),
                 rmse_warm=float(np.sqrt(((rec - tt)[warm] ** 2).mean())) if warm.any() else float("nan"),
                 bias_hot=float((rec - tt)[hot].mean()) if hot.any() else float("nan"),
                 heat_ratio=float(rec[air].sum() / max(tt[air].sum(), 1e-6)),
                 corr=float(np.corrcoef(rec[air], tt[air])[0, 1]),
                 true_max=float(tt[air].max()), rec_max=float(rec[air].max()),
                 breath_max=float(tb.max()))
        bm = air & (tb > 1.0)
        if bm.sum() > 20:
            wt = tb[bm]
            ct = np.array([(g[bm] * wt).sum() / wt.sum() for g in (X, Y, Z)])
            # reconstruction: warm air near the breath (within 6 cm of the true breath plume), weighted by excess over body
            from scipy.ndimage import distance_transform_edt
            near = distance_transform_edt(~(tb > 1.0)) * dx < 0.06
            ex = np.clip(rec - tk, 0, None) * (near & air)
            if ex.sum() > 0:
                cr = np.array([(g * ex).sum() / ex.sum() for g in (X, Y, Z)])
                r["breath_centroid_err_cm"] = ((cr - ct) * 100).tolist()
                r["breath_peak_ratio"] = float(rec[bm].max() / max(float(tt[bm].max()), 1e-6))
                # co-located (the peak ratio above takes the max anywhere in the breath region, so a hot spot at the
                # face scores like a resolved breath): mean reconstruction over the true breath region / true mean there,
                # and the correlation within 6 cm of the breath
                r["breath_mean_ratio"] = float(rec[bm].mean() / max(float(tt[bm].mean()), 1e-6))
                nb = near & air
                r["breath_corr"] = float(np.corrcoef(rec[nb], tt[nb])[0, 1])
                r["breath_rmse"] = float(np.sqrt(((rec - tt)[bm] ** 2).mean()))
        rows.append(r)
    def agg(key):
        v = [r[key] for r in rows if key in r and np.all(np.isfinite(r[key]))]
        return (np.mean(np.abs(np.asarray(v)), 0).tolist() if key.endswith("err_cm") else float(np.mean(v))) if v else None
    summ = {k: agg(k) for k in ("rmse_box", "rmse_warm", "bias_hot", "heat_ratio", "corr", "breath_centroid_err_cm",
                                "breath_peak_ratio", "breath_rmse", "breath_mean_ratio", "breath_corr")}
    log("  synthetic eval: " + ", ".join(f"{k} {np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)}"
                                         for k, v in summ.items() if v is not None))
    json.dump(dict(summary=summ, frames=rows), open(out_json or os.path.join(run_dir, "synthetic_eval.json"), "w"), indent=1)
    return summ
