"""Semi-Lagrangian transport model for BOS: dT is a simulated sequence, not a free 4D field.

  T_0            initial state on a regular grid over the box (softplus, >= 0)
  T_{k+1}        = advect(T_k, u, dt) + dt * S_k        (semi-Lagrangian back-trace, trilinear)
  u(x, t)        explicit velocity grid (vel_mm, vel_tcells_per_s), smooth, nearly divergence-free
  S(x, t) >= 0   heat sources, allowed only near the speaker (visual hull from the camera masks, dilated) and in a thin
                 slab at the bottom of the box (the body plume rising in from below); sparse (L1)

Warm air away from the speaker can only have been carried there, so heat can't appear or vanish freely (the failure of
the penalty-form prior). Fitted to the same rays and noise model as bos_field (Huber on sigma-normalised residuals,
per-frame affine nuisance). The checkpoint is bos_field.pt with kind="sl", so bos_field.load, the renderer and the
synthetic evaluation work unchanged.
"""
import json
import math
import os
import time

import numpy as np

SL_DEFAULTS = dict(
    sl_vox_mm=8.0, sl_fps=30.0, sl_substeps=2, sl_advect="sl", sl_decay=0.0,
    vel_mm=24.0, vel_tcells_per_s=6.0, src_mm=16.0, src_tcells_per_s=6.0,
    src_hull_dilate_m=0.04, src_floor_m=0.04,
    src_l1=1e-3, vel_smooth=1.0, vel_tsmooth=0.1, vel_div=1.0, vel_l2=1e-3, t0_l1=1e-3,
    lr_T0=2e-2, lr_vel=1e-2, lr_src=2e-2, sl_steps=1500,
    init_field=None,                 # a bos_field run dir: T_0 = that field at t0
)


def sample4(S, xn, tn):
    """Quadrilinear sample of a state sequence S (K, X, Y, Z) at normalised xn (N, 3) in [-1, 1] (grid points at the
    box faces, align_corners) and tn (N,) in [-1, 1] over the state times. Outside the box: 0."""
    import torch
    K, NX, NY, NZ = S.shape
    inside = (xn.abs() <= 1).all(-1)
    f = [((xn[:, i].clamp(-1, 1) + 1) / 2 * (n - 1)) for i, n in enumerate((NX, NY, NZ))]
    ft = ((tn.clamp(-1, 1) + 1) / 2 * (K - 1))
    i0 = [x.floor().clamp(0, n - 2).long() for x, n in zip(f, (NX, NY, NZ))]
    t0 = ft.floor().clamp(0, max(K - 2, 0)).long()
    w = [x - i.float() for x, i in zip(f, i0)]
    wt = ft - t0.float() if K > 1 else torch.zeros_like(ft)
    flat = S.reshape(-1)
    out = torch.zeros_like(tn)
    for dt in (0, 1) if K > 1 else (0,):
        at = wt if dt else 1 - wt
        tt = (t0 + dt) * NX
        for dx in (0, 1):
            ax = w[0] if dx else 1 - w[0]
            xx = (tt + i0[0] + dx) * NY
            for dy in (0, 1):
                ay = w[1] if dy else 1 - w[1]
                yy = (xx + i0[1] + dy) * NZ
                for dz in (0, 1):
                    az = w[2] if dz else 1 - w[2]
                    out = out + at * ax * ay * az * flat[yy + i0[2] + dz]
    return out * inside


def torch_clamp(x, lo, hi):
    import torch
    return torch.minimum(torch.maximum(x, lo), hi)


class SLField(__import__("torch").nn.Module):
    """Parameters (T_0, velocity grid, source grid) and the simulation; forward(xn, tn) samples the last simulation."""

    def __init__(s, spec, src_mask, device):
        import torch
        import torch.nn as nn
        super().__init__()
        s.spec = spec
        n, nv, ns_ = spec["n"], spec["n_vel"], spec["n_src"]
        s.raw0 = nn.Parameter(torch.full(tuple(n), -6.0, device=device))
        s.vel = nn.Parameter(torch.zeros(spec["nt_vel"], 3, *nv, device=device))
        s.src = nn.Parameter(torch.full((spec["nt_src"], *ns_), -0.3, device=device))   # ~0.005 K/s, live gradient
        s.register_buffer("mask", src_mask.float())                 # (X, Y, Z) on the state grid
        g = [torch.linspace(-1, 1, k, device=device) for k in n]
        s.register_buffer("base", torch.stack(torch.meshgrid(*g, indexing="ij"), -1))   # (X, Y, Z, 3)
        s.register_buffer("size", torch.tensor(spec["size"], dtype=torch.float32, device=device))
        s.states = None
        s.beta = 10.0                                                # interface parity with KPlanesT (unused)

    def _interp_t(s, G, tk):
        """Linear in time over the cells of an explicit (nt, ...) grid; tk in [0, 1] over the window."""
        nt = G.shape[0]
        f = min(max(tk, 0.0), 1.0) * (nt - 1)
        i = min(int(math.floor(f)), max(nt - 2, 0))
        a = f - i
        return G[i] if nt == 1 else G[i] * (1 - a) + G[i + 1] * a

    def _advect(s, T, du, mode):
        """T advected by the displacement du (normalised units, (X, Y, Z, 3)). 'sl': plain semi-Lagrangian (trilinear,
        diffusive); 'mc': MacCormack (forward + backward pass error correction), clamped to the min/max of the
        back-traced cell's neighbourhood, so no new extrema (much less numerical diffusion)."""
        import torch.nn.functional as Fn

        def samp(V, pos):
            return Fn.grid_sample(V[None, None], pos[..., [2, 1, 0]][None], mode="bilinear", padding_mode="zeros",
                                  align_corners=True)[0, 0]
        pos = s.base - du
        Tf = samp(T, pos)
        if mode != "mc":
            return Tf
        Tb = samp(Tf, s.base + du)
        Tc = Tf + 0.5 * (T - Tb)
        mx = samp(Fn.max_pool3d(T[None, None], 3, 1, 1)[0, 0], pos)
        mn = -samp(Fn.max_pool3d(-T[None, None], 3, 1, 1)[0, 0], pos)
        return torch_clamp(Tc, mn, mx)

    def simulate(s):
        import torch
        import torch.nn.functional as Fn
        sp = s.spec
        K = sp["K"]
        dt = 1.0 / sp["fps"] / sp["substeps"]
        n = tuple(sp["n"])
        T = Fn.softplus(s.raw0, beta=10.0)
        states = [T]
        scale = (2 / s.size).view(1, 1, 1, 3)                       # metres -> normalised
        for k in range(K - 1):
            for j in range(sp["substeps"]):
                tk = (k + j / sp["substeps"]) / max(K - 1, 1)
                u = s._interp_t(s.vel, tk)                          # (3, Xv, Yv, Zv) m/s
                u = Fn.interpolate(u[None], size=n, mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0)
                du = u * dt * scale
                T = s._advect(T, du, sp.get("advect", "sl"))
                if sp.get("decay", 0.0):
                    T = T * math.exp(-sp["decay"] * dt)
                q = Fn.softplus(s._interp_t(s.src, tk), beta=10.0)  # K/s
                q = Fn.interpolate(q[None, None], size=n, mode="trilinear", align_corners=True)[0, 0]
                T = T + dt * q * s.mask
            states.append(T)
        s.states = torch.stack(states)
        return s.states

    def forward(s, xn, tn):
        if s.states is None:
            s.simulate()
        return sample4(s.states, xn, tn)

    def regulariser(s):
        """Velocity: spatial Laplacian^2 (smooth), first difference in time, divergence^2, size; sources: L1 (mean K/s)."""
        import torch
        sp = s.spec
        V = s.vel                                                     # (nt, 3, X, Y, Z)
        h = sp["vel_mm"] / 1000
        lap = sum((V.roll(1, d) + V.roll(-1, d) - 2 * V)[..., 1:-1, 1:-1, 1:-1] for d in (2, 3, 4)) / h ** 2
        div = ((V[:, 0, 2:, 1:-1, 1:-1] - V[:, 0, :-2, 1:-1, 1:-1]) + (V[:, 1, 1:-1, 2:, 1:-1] - V[:, 1, 1:-1, :-2, 1:-1])
               + (V[:, 2, 1:-1, 1:-1, 2:] - V[:, 2, 1:-1, 1:-1, :-2])) / (2 * h)
        dtv = (V[1:] - V[:-1]) if V.shape[0] > 1 else V.new_zeros(1)
        import torch.nn.functional as Fn
        src = Fn.softplus(s.src, beta=10.0)
        return dict(vel_smooth=(lap ** 2).mean() * h ** 4, vel_t=(dtv ** 2).mean(), vel_div=(div ** 2).mean() * h ** 2,
                    vel_l2=(V ** 2).mean(), src_l1=src.mean(), t0_l1=Fn.softplus(s.raw0, beta=10.0).mean())


def sl_spec(prep, s):
    size = (np.asarray(prep["hi"]) - np.asarray(prep["lo"])).tolist()
    T_s = float(prep["t1"] - prep["t0"])
    n = [int(round(L * 1000 / s["sl_vox_mm"])) + 1 for L in size]
    nv = [max(3, int(round(L * 1000 / s["vel_mm"])) + 1) for L in size]
    nsrc = [max(3, int(round(L * 1000 / s["src_mm"])) + 1) for L in size]
    return dict(kind="sl", size=size, n=n, n_vel=nv, n_src=nsrc, K=int(math.ceil(T_s * s["sl_fps"])) + 1,
                fps=float(s["sl_fps"]) * (int(math.ceil(T_s * s["sl_fps"])) / max(T_s * s["sl_fps"], 1e-9)),
                substeps=int(s["sl_substeps"]), vel_mm=float(s["vel_mm"]), advect=str(s["sl_advect"]),
                decay=float(s["sl_decay"]),
                nt_vel=max(2, int(round(T_s * s["vel_tcells_per_s"])) + 1),
                nt_src=max(2, int(round(T_s * s["src_tcells_per_s"])) + 1))


def source_mask(prep, rig, data, spec, s, device, log=print):
    """Where sources may be: the speaker's visual hull (from the cameras' masks, mid-window) dilated by
    src_hull_dilate_m, plus the bottom slab (largest y: the world y axis points down) of src_floor_m."""
    import torch
    import torch.nn.functional as Fn
    from .bos_fluidsynth import person_hull
    lo, hi = np.asarray(prep["lo"]), np.asarray(prep["hi"])
    ax = [torch.linspace(float(lo[i]), float(hi[i]), spec["n"][i], device=device) for i in range(3)]
    X, Y, Z = torch.meshgrid(*ax, indexing="ij")
    xw = torch.stack([X, Y, Z], -1).view(-1, 3)
    hull = person_hull(prep, rig, data, xw).view(*spec["n"]).float()
    r = max(1, int(round(s["src_hull_dilate_m"] * 1000 / s["sl_vox_mm"])))
    m = Fn.max_pool3d(hull[None, None], 2 * r + 1, 1, r)[0, 0]
    m = torch.maximum(m, (Y > float(hi[1]) - s["src_floor_m"]).float())
    log(f"  source mask: hull {int(hull.sum())} cells, dilated {s['src_hull_dilate_m'] * 100:.0f} cm + bottom "
        f"{s['src_floor_m'] * 100:.0f} cm slab -> {float(m.mean()) * 100:.1f}% of the box")
    return m


def train(prep_path, cfg, outdir, device="cuda:0", log_path=None):
    import torch
    from . import bos_field as B
    s = B.settings(dict(SL_DEFAULTS, **(cfg or {})))
    os.makedirs(outdir, exist_ok=True)
    logf = open(log_path or os.path.join(outdir, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()
    prep = torch.load(prep_path, weights_only=False, mmap=True)
    torch.manual_seed(s["seed"])
    rig = B.Rig(prep, device)
    data = B.Data(prep, rig, device)
    if s.get("train_cams"):
        keep = list(s["train_cams"])
        data.cams = [c for c in data.cams if c["name"] in keep]
        tot = sum(c["cw"] for c in data.cams)
        for c in data.cams:
            c["cw"] = c["cw"] / tot
        log(f"  training cameras: {[c['name'] for c in data.cams]}")
    spec = sl_spec(prep, s)
    mask = source_mask(prep, rig, data, spec, s, device, log)
    model = SLField(spec, mask, device)
    if s.get("init_field"):
        # T_0 = a bos_field run's field at t0 (inverse softplus)
        f0, _ = B.load(s["init_field"], prep, device)
        with torch.no_grad():
            G = model.base.view(-1, 3)
            v = torch.cat([f0(G[i:i + (1 << 20)], torch.full((len(G[i:i + (1 << 20)]),), -1.0, device=device))
                           for i in range(0, len(G), 1 << 20)]).view(*spec["n"]).clamp(min=1e-3)
            model.raw0.copy_(v + torch.log(-torch.expm1(-10 * v)) / 10)          # stable inverse softplus (beta 10)
        log(f"  T_0 from {s['init_field']} at t0: max {float(v.max()):.2f} K, mean {float(v.mean()):.3f} K")
        del f0
    nuis, nper = B._nuisance_params(data, s["nuisance"], device)
    opt = torch.optim.Adam([{"params": [model.raw0], "lr": s["lr_T0"]}, {"params": [model.vel], "lr": s["lr_vel"]},
                            {"params": [model.src], "lr": s["lr_src"]}, {"params": nuis, "lr": 1e-3}])
    steps = int(s["sl_steps"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    gen = torch.Generator(device=device); gen.manual_seed(s["seed"] * 1000 + 1)
    h = s["fd_mm"] / 1000; NS = int(s["samples_per_ray"]); nray = int(s["rays_per_camera"])
    log(f"TRAIN SL: {steps} steps, state grid {spec['n']} ({s['sl_vox_mm']} mm), {spec['K']} states at "
        f"{spec['fps']:.2f}/s x {spec['substeps']} substeps; velocity {spec['n_vel']} x {spec['nt_vel']} times; "
        f"sources {spec['n_src']} x {spec['nt_src']}; {nray} rays/camera x {NS} samples")
    t_start = time.time(); hist = []
    for step in range(steps):
        model.simulate()
        loss_data, l1, stats = 0.0, 0.0, []
        for c, P in zip(data.cams, nuis):
            idx, iw = B.sample_rays(c, nray, s["signal_fraction"], gen)
            HW = c["H"] * c["W"]
            ti, rem = idx // HW, idx % HW
            yi, xi = rem // c["W"], rem % c["W"]
            u, v = c["u"][xi], c["v"][yi]
            tn = c["tn"][ti]
            ci = torch.full_like(idx, c["ci"])
            pred = rig.deflection(model, ci, u, v, tn, NS, h)
            un = (u - float(c["u"].mean())) / float(c["u"].std() + 1e-6)
            vn = (v - float(c["v"].mean())) / float(c["v"].std() + 1e-6)
            pred = B._apply_nuisance(pred, P, nper, ti, un, vn)
            meas = c["D"].view(-1, 2)[idx].float()
            w = c["Wt"].view(-1)[idx].float() * iw
            r = (pred - meas) / c["sigma"]
            hub = torch.nn.functional.huber_loss(r, torch.zeros_like(r), reduction="none", delta=s["huber"]).sum(-1)
            lc = (w * hub).sum() / iw.sum().clamp(min=1e-6)
            loss_data = loss_data + c["cw"] * lc
            if nper:
                l1 = l1 + s["nuisance_l2"] * (P ** 2).mean()
            stats.append(float(lc))
        R = model.regulariser()
        reg = (s["vel_smooth"] * R["vel_smooth"] + s["vel_tsmooth"] * R["vel_t"] + s["vel_div"] * R["vel_div"]
               + s["vel_l2"] * R["vel_l2"] + s["src_l1"] * R["src_l1"] + s["t0_l1"] * R["t0_l1"])
        total = loss_data + l1 + reg
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step(); sched.step()
        model.states = None
        hist.append(stats)
        if step % s["log_every"] == 0 or step == steps - 1:
            m = np.mean(hist[-s["log_every"]:], 0)
            with torch.no_grad():
                st = model.simulate()
                V = model.vel
                vr = float(V.norm(dim=1).pow(2).mean().sqrt())
            el = time.time() - t_start
            log(f"  step {step:5d}  data " + " ".join(f"{c['name']} {x:.3f}" for c, x in zip(data.cams, m)) +
                f"  mean dT {float(st.mean()):.4f} K  max {float(st.max()):.2f} K  |u| rms {vr:.3f} m/s  "
                f"src {float(R['src_l1']):.3f} K/s  div {float(R['vel_div']):.4f}  {el:.0f}s ({el / (step + 1):.2f} s/step)")
            model.states = None
    torch.save(dict(kind="sl", state=model.state_dict(), spec=spec, settings=s,
                    nuisance=[p.detach().cpu() for p in nuis], nuisance_names=[c["name"] for c in data.cams],
                    nper=nper, history=np.array(hist)), os.path.join(outdir, "bos_field.pt"))
    log(f"  saved {os.path.join(outdir, 'bos_field.pt')} after {time.time() - t_start:.0f} s")


def load_sl(ck, device):
    import torch
    spec = ck["spec"]
    st = ck["state"]
    model = SLField(spec, st["mask"].to(device), device)
    model.load_state_dict(st)
    model.eval()
    with torch.no_grad():
        model.simulate()
    return model


def velocity_at(model, times_n):
    """The velocity grid (3, Xv, Yv, Zv) at normalised times (list of floats in [-1, 1]) -> numpy (T, 3, X, Y, Z)."""
    out = []
    for tn in times_n:
        out.append(model._interp_t(model.vel, (tn + 1) / 2).detach().cpu().numpy())
    return np.stack(out)
