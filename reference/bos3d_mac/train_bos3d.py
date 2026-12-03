#!/usr/bin/env python3
"""
Hot Air: 4D BOS tomography. Fits a field of refractive-index change dn(x, y, z, t) whose ray-integrated
deflections reproduce every camera's measured background shift (flow), in the spirit of
"NeDF: neural deflection fields for sparse-view tomographic BOS" (arXiv 2409.19971).

  python tools/train_bos3d.py PACKAGE_DIR --take hero1 --out runs/hero1 [--device cuda:0] [--steps 20000]
  python tools/train_bos3d.py --selftest                                  # synthetic plume, tiny, any device

Needs: torch (CUDA or ROCm build; MPS/CPU work for small runs), numpy, ffmpeg (for the videos).

Forward model (per pixel ray o + s d, s in metres; the camera sees its dot background at s_B):
  deflection displacement on the background  D = sum_s (s_B - s) grad_perp(n)(o + s d) ds      (metres)
  D is moved onto the background plane, projected into the camera with its K, R, t, and the image
  shift of that background point is compared with the measured flow (native pixels). The sign
  convention (flow = reference -> frame) is a single constant; the field is signed, so a flipped sign
  only flips dn. Warm breath has dn < 0; renders show -dn ("warmth").

Field: multiscale K-Planes over (x, y, z, t) in a box (world = calibration anchor camera coordinates,
metres, y down), a small MLP, output scaled to ~1e-6. Gradients across the ray by central differences.
Regularisation: plane smoothness in space and time, L1 sparsity on dn.

Outputs in --out: model.pt, loss.csv, volume.npy (T, Z, Y, X float16, dn x 1e6) + volume.json (grid),
mip_<axis>.mp4 (max |dn| projections over time), slices.mp4, check_<cam>.png (measured vs predicted,
held-out frames), report.json (fit quality per camera on held-out frames).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

N_SCALE = 1e-6          # field output unit (dn per unit)


# ------------------------------------------------------------------------------------------------ data

def load_package(pkg, take, t0=None, t1=None, cams=None, max_frames=None, stride=1, log=print):
    """Cameras and flow for one take. Returns dict(cams={k: {...}}, box=...)."""
    with open(os.path.join(pkg, "calib", "cameras.json")) as fh:
        cal = json.load(fh)
    out = dict(cams={}, calib=cal)
    for k, c in cal["cameras"].items():
        if cams and k not in cams:
            continue
        f = os.path.join(pkg, "flow", take, f"{k}.npz")
        if not os.path.exists(f):
            log(f"  {k}: no flow for {take}")
            continue
        z = np.load(f)
        t = z["t"]
        sel = np.ones(len(t), bool)
        if t0 is not None:
            sel &= t >= t0
        if t1 is not None:
            sel &= t <= t1
        idx = np.flatnonzero(sel)[::stride]
        if max_frames:
            idx = idx[:max_frames]
        if "usable" in z.files:
            idx = idx[z["usable"][idx].astype(bool)]
        dx = z["dx"][idx].astype(np.float16)
        dy = z["dy"][idx].astype(np.float16)
        H, W = dx.shape[1:]
        valid = np.unpackbits(z["valid"][idx], axis=-1)[..., :W].astype(bool) if z["valid"].dtype == np.uint8 \
            else z["valid"][idx].astype(bool)
        conf = z["confidence"][idx].astype(np.float16) if "confidence" in z.files else valid.astype(np.float16)
        s = float(z["scale_to_native"])
        K = np.array(c["K"], float)
        out["cams"][k] = dict(K=K, R=np.array(c["R"], float), t=np.array(c["t"], float), scale=s,
                              plane_p=np.array(c["background_plane"]["point_world_m"], float),
                              plane_n=np.array(c["background_plane"]["normal_world"], float),
                              time=t[idx].astype(np.float64), dx=dx, dy=dy, valid=valid, conf=conf,
                              noise=float(z["noise_px"]), H=H, W=W)
        log(f"  {k}: {len(idx)} frames {H}x{W} (x{s:g} = native), t {t[idx][0]:.3f}-{t[idx][-1]:.3f} s, "
            f"noise {float(z['noise_px']):.4f} px")
    return out


def crossing_point(cal):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cal["cameras"].values():
        R, t = np.array(c["R"]), np.array(c["t"])
        o, a = -R.T @ t, R[2]
        P = np.eye(3) - np.outer(a, a)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


# ----------------------------------------------------------------------------------------------- model

def build(spec, torch):
    nn, Fn = torch.nn, torch.nn.functional
    C = spec["channels"]
    pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]

    class KPlanes(nn.Module):
        def __init__(s):
            super().__init__()
            s.pl = nn.ParameterList()
            s.is_t = []
            for vox, nt in zip(spec["vox_m"], spec["t_res"]):
                res = [max(4, int(round(L / vox)) + 1) for L in spec["size"]] + [nt]
                for a, b in pairs:
                    init = torch.ones(1, C, res[b], res[a]) if b == 3 else \
                        torch.empty(1, C, res[b], res[a]).uniform_(0.1, 0.5)
                    s.pl.append(nn.Parameter(init))
                    s.is_t.append(b == 3)
            s.nscale = len(spec["vox_m"])
            s.mlp = nn.Sequential(nn.Linear(C * s.nscale, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(s.mlp[-1].weight)
            nn.init.zeros_(s.mlp[-1].bias)

        def forward(s, x):            # x: (N, 4) in [-1, 1]
            feats, i = [], 0
            for _ in range(s.nscale):
                f = 1.0
                for a, b in pairs:
                    g = torch.stack([x[:, a], x[:, b]], -1).view(1, -1, 1, 2)
                    f = f * Fn.grid_sample(s.pl[i], g, align_corners=True, padding_mode="border").view(C, -1).T
                    i += 1
                feats.append(f)
            return s.mlp(torch.cat(feats, -1)).squeeze(-1)

        def regulariser(s):
            sp, tm = 0.0, 0.0
            for p, it in zip(s.pl, s.is_t):
                if it:
                    d1 = p[..., 1:, :] - p[..., :-1, :]
                    tm = tm + (d1 ** 2).mean() + ((d1[..., 1:, :] - d1[..., :-1, :]) ** 2).mean()
                else:
                    sp = sp + ((p[..., 1:, :] - p[..., :-1, :]) ** 2).mean() + ((p[..., :, 1:] - p[..., :, :-1]) ** 2).mean()
            return sp, tm

    return KPlanes()


class Rig:
    """Camera geometry on the device, and the forward model."""

    def __init__(s, data, lo, hi, tlim, device, torch):
        s.torch, s.dev = torch, device
        f32 = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)
        s.lo, s.hi = f32(lo), f32(hi)
        s.t0, s.t1 = tlim
        s.cams = {}
        for k, c in data["cams"].items():
            R, t = c["R"], c["t"]
            s.cams[k] = dict(Kinv=f32(np.linalg.inv(c["K"])), K=f32(c["K"]), R=f32(R), t=f32(t), o=f32(-R.T @ t),
                             pp=f32(c["plane_p"]), pn=f32(c["plane_n"]), scale=c["scale"])

    def shift(s, model, k, u, v, t, ns, h, jitter=True, sign=-1.0):
        """Predicted flow (native px) for grid pixels (u, v) of camera k at times t (seconds)."""
        torch = s.torch
        c = s.cams[k]
        sc = c["scale"]
        un, vn = (u + 0.5) * sc - 0.5, (v + 0.5) * sc - 0.5          # native pixel coordinates
        pc = torch.stack([un, vn, torch.ones_like(un)], -1) @ c["Kinv"].T
        d = pc @ c["R"]                                              # R^T pc (world direction)
        d = d / d.norm(dim=-1, keepdim=True)
        o = c["o"].expand_as(d)
        # background hit and box interval
        sB = ((c["pp"] - o) * c["pn"]).sum(-1) / (d * c["pn"]).sum(-1)
        inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
        ta, tb = (s.lo - o) * inv, (s.hi - o) * inv
        s0 = torch.clamp(torch.minimum(ta, tb).amax(-1), min=0)
        s1 = torch.minimum(torch.maximum(ta, tb).amin(-1), sB - 1e-3)
        hit = s1 > s0
        s1 = torch.where(hit, s1, s0 + 1e-3)
        j = (torch.rand(len(u), ns, device=s.dev) if jitter else torch.full((len(u), ns), 0.5, device=s.dev))
        ss = s0[:, None] + (s1 - s0)[:, None] * (torch.arange(ns, device=s.dev)[None] + j) / ns   # (B, ns)
        ds = (s1 - s0) / ns
        x = o[:, None] + ss[..., None] * d[:, None]                  # (B, ns, 3)
        # two directions across the ray (camera x and y axes made perpendicular to d)
        e1 = c["R"][0].expand_as(d)
        e2 = c["R"][1].expand_as(d)
        e1 = e1 - (e1 * d).sum(-1, keepdim=True) * d
        e1 = e1 / e1.norm(dim=-1, keepdim=True)
        e2 = torch.cross(d, e1, dim=-1)
        tt = t[:, None].expand(-1, ns)
        pts = torch.cat([x + h * e1[:, None], x - h * e1[:, None], x + h * e2[:, None], x - h * e2[:, None]], 0)
        tq = torch.cat([tt] * 4, 0)
        xn = 2 * (pts - s.lo) / (s.hi - s.lo) - 1
        tn = 2 * (tq - s.t0) / max(s.t1 - s.t0, 1e-6) - 1
        val = model(torch.cat([xn.reshape(-1, 3), tn.reshape(-1, 1)], -1)).view(4, len(u), ns) * N_SCALE
        inside = ((xn.abs() <= 1).all(-1)).view(4, len(u), ns).all(0).float()
        g1 = (val[0] - val[1]) / (2 * h) * inside
        g2 = (val[2] - val[3]) / (2 * h) * inside
        lever = (sB[:, None] - ss).clamp(min=0) * ds[:, None]
        D = (lever * g1).sum(-1)[:, None] * e1 + (lever * g2).sum(-1)[:, None] * e2   # metres, across the ray
        # onto the background plane (along the ray), then into the image
        D = D - d * ((D * c["pn"]).sum(-1) / (d * c["pn"]).sum(-1))[:, None]
        Q = o + sB[:, None] * d
        q = Q @ c["R"].T + c["t"]
        dq = D @ c["R"].T
        f = c["K"][0, 0]
        du = f * (dq[:, 0] * q[:, 2] - q[:, 0] * dq[:, 2]) / q[:, 2] ** 2
        dv = f * (dq[:, 1] * q[:, 2] - q[:, 1] * dq[:, 2]) / q[:, 2] ** 2
        hitf = hit.float()
        return sign * du * hitf, sign * dv * hitf, None


# ---------------------------------------------------------------------------------------------- train

def train(data, args, log=print):
    import torch
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                                     "mps" if torch.backends.mps.is_available() else "cpu")
    cal = data["calib"]
    X = np.array(args.box_center) if args.box_center else crossing_point(cal)
    size = np.array(args.box_size, float)
    lo, hi = X - size / 2, X + size / 2
    ts = np.concatenate([c["time"] for c in data["cams"].values()])
    tlim = (float(ts.min()), float(ts.max()))
    T = tlim[1] - tlim[0]
    log(f"  device {dev}; box centre {np.round(X, 3)} m, size {size} m; time {tlim[0]:.3f}-{tlim[1]:.3f} s")
    spec = dict(size=size.tolist(), channels=args.channels, vox_m=[v / 1000 for v in args.vox_mm],
                t_res=[max(4, int(round(T * r))) for r in args.t_res_hz])
    model = build(spec, torch).to(dev)
    rig = Rig(data, lo, hi, tlim, dev, torch)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    # training samples: valid pixels with their confidence; every 10th frame held out
    cams = list(data["cams"])
    pools = {}
    for k in cams:
        c = data["cams"][k]
        nf = len(c["time"])
        hold = np.zeros(nf, bool)
        hold[::10] = True
        pools[k] = dict(train=np.flatnonzero(~hold), hold=np.flatnonzero(hold))
    h = args.fd_mm / 1000
    rng = np.random.default_rng(0)

    def batch(k, frames, n):
        c = data["cams"][k]
        fi = rng.choice(frames, n)
        vi = rng.integers(0, c["H"], n)
        ui = rng.integers(0, c["W"], n)
        ok = c["valid"][fi, vi, ui]
        fi, vi, ui = fi[ok], vi[ok], ui[ok]
        meas = np.stack([c["dx"][fi, vi, ui], c["dy"][fi, vi, ui]], -1).astype(np.float32)
        w = c["conf"][fi, vi, ui].astype(np.float32)
        tt = c["time"][fi]
        T_ = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)
        return T_(ui.astype(np.float32)), T_(vi.astype(np.float32)), T_(tt.astype(np.float32)), T_(meas), T_(w)

    log_rows = []
    t_start = time.time()
    for step in range(args.steps):
        loss = 0.0
        for k in cams:
            u, v, tt, meas, w = batch(k, pools[k]["train"], args.rays)
            du, dv, _ = rig.shift(model, k, u, v, tt, args.samples, h)
            r = torch.stack([du, dv], -1) - meas
            r = r / data["cams"][k]["noise"]
            loss = loss + (w[:, None] * torch.nn.functional.huber_loss(r, torch.zeros_like(r), reduction="none",
                                                                         delta=3.0)).mean() / len(cams)
        sp, tm = model.regulariser()
        loss = loss + args.w_space * sp + args.w_time * tm
        if args.w_l1:
            xs = torch.rand(8192, 4, device=dev) * 2 - 1
            loss = loss + args.w_l1 * model(xs).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps - 1:
            el = time.time() - t_start
            log_rows.append((step, float(loss.detach()), el))
            log(f"  step {step:6d}  loss {float(loss.detach()):.4f}  ({el:.0f} s)", flush=True)
    os.makedirs(args.out, exist_ok=True)
    torch.save(dict(state=model.state_dict(), spec=spec, lo=lo.tolist(), hi=hi.tolist(), tlim=tlim), os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "loss.csv"), "w") as fh:
        fh.write("step,loss,seconds\n")
        fh.writelines(f"{a},{b:.6f},{c:.1f}\n" for a, b, c in log_rows)
    return model, rig, pools, (lo, hi, tlim), dev


# ------------------------------------------------------------------------------------- checks, exports

def predict_frame(model, rig, data, k, fi, args, dev, chunk=65536):
    import torch
    c = data["cams"][k]
    vv, uu = np.mgrid[0:c["H"], 0:c["W"]]
    u = torch.tensor(uu.ravel(), dtype=torch.float32, device=dev)
    v = torch.tensor(vv.ravel(), dtype=torch.float32, device=dev)
    t = torch.full_like(u, float(c["time"][fi]))
    out = []
    with torch.no_grad():
        for a in range(0, len(u), chunk):
            du, dv, _ = rig.shift(model, k, u[a:a + chunk], v[a:a + chunk], t[a:a + chunk], args.samples,
                                  args.fd_mm / 1000, jitter=False)
            out.append(torch.stack([du, dv], -1).cpu().numpy())
    return np.concatenate(out).reshape(c["H"], c["W"], 2)


def checks(model, rig, data, pools, args, dev, log=print):
    import cv2
    rep = {}
    for k, c in data["cams"].items():
        held = pools[k]["hold"]
        pick = held[np.linspace(0, len(held) - 1, min(6, len(held))).astype(int)]
        rows, cors = [], []
        for fi in pick:
            p = predict_frame(model, rig, data, k, fi, args, dev)
            m = np.stack([c["dx"][fi], c["dy"][fi]], -1).astype(np.float32)
            v = c["valid"][fi]
            a, b = m[v].ravel(), p[v].ravel()
            cors.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0)
            g = 6 * c["noise"]
            im = lambda x: np.clip(128 + 127 * x / g, 0, 255).astype(np.uint8)
            rows.append(np.hstack([im(m[..., 1] * v), im(p[..., 1] * v)]))
        cv2.imwrite(os.path.join(args.out, f"check_{k}.png"), np.vstack(rows))
        rep[k] = dict(heldout_corr_mean=float(np.mean(cors)), heldout_corr=cors)
        log(f"  {k}: held-out frames, measured vs predicted correlation {np.mean(cors):.3f} "
            f"({', '.join(f'{x:.2f}' for x in cors)})")
    return rep


def export(model, rig, lims, args, dev, log=print):
    import torch
    lo, hi, (t0, t1) = lims
    vox = args.export_vox_mm / 1000
    n = [max(2, int(round((hi[i] - lo[i]) / vox)) + 1) for i in range(3)]
    xs = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
    nt = max(2, int(round((t1 - t0) * args.export_fps)) + 1)
    times = np.linspace(t0, t1, nt)
    Z, Y, X_ = np.meshgrid(xs[2], xs[1], xs[0], indexing="ij")
    P = np.stack([X_.ravel(), Y.ravel(), Z.ravel()], -1).astype(np.float32)
    lo_t, hi_t = torch.tensor(lo, dtype=torch.float32, device=dev), torch.tensor(hi, dtype=torch.float32, device=dev)
    Pt = torch.tensor(P, device=dev)
    vol = np.lib.format.open_memmap(os.path.join(args.out, "volume.npy"), "w+", np.float16, (nt, n[2], n[1], n[0]))
    with torch.no_grad():
        for i, t in enumerate(times):
            tn = torch.full((len(P), 1), 2 * (t - t0) / max(t1 - t0, 1e-6) - 1, device=dev)
            vals = []
            for a in range(0, len(P), 262144):
                xn = 2 * (Pt[a:a + 262144] - lo_t) / (hi_t - lo_t) - 1
                vals.append(model(torch.cat([xn, tn[a:a + 262144]], -1)).cpu().numpy())
            vol[i] = np.concatenate(vals).reshape(n[2], n[1], n[0]).astype(np.float16)
    vol.flush()
    meta = dict(shape="T, Z, Y, X", units=f"dn / {N_SCALE:g} (refractive index change x 1e6; warm air is negative)",
                world="calibration anchor camera coordinates (metres, x right, y down, z forward)",
                x_m=[float(xs[0][0]), float(xs[0][-1])], y_m=[float(xs[1][0]), float(xs[1][-1])],
                z_m=[float(xs[2][0]), float(xs[2][-1])], vox_m=vox, times_s=times.tolist())
    with open(os.path.join(args.out, "volume.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    v = np.asarray(vol, np.float32)
    warm = np.clip(-v, 0, None)
    g = np.percentile(warm.max(axis=(1, 2, 3)), 90) or 1.0
    for ax, name in ((1, "front_z"), (2, "top_y"), (3, "side_x")):
        mip = warm.max(axis=ax)
        frames = np.clip(255 * (mip / g) ** 0.7, 0, 255).astype(np.uint8)
        write_video(frames, os.path.join(args.out, f"mip_{name}.mp4"), args.export_fps)
    log(f"  volume {vol.shape} at {args.export_vox_mm} mm, {nt} frames -> volume.npy, mip_*.mp4")


def write_video(frames, path, fps):
    import cv2
    T, H, W = frames.shape
    s = max(1, 512 // max(H, W))
    H2, W2 = H * s // 2 * 2, W * s // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W2}x{H2}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", path],
                         stdin=subprocess.PIPE)
    for f in frames:
        im = cv2.applyColorMap(cv2.resize(f, (W2, H2), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_INFERNO)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    p.wait()


# ------------------------------------------------------------------------------------------- self test

def selftest(args, log=print):
    """Synthetic warm plume seen by three cameras laid out like the garage rig: simulate flows with the
    forward model from a known field, add noise, fit, and check the recovered field."""
    import torch
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                                     "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    X = np.array([0.0, 0.0, 6.35])
    cams = {}
    for k, pos, f in (("L", [-2.31, -0.10, 4.85], 11370.0), ("C", [0, 0, 0], 35500.0), ("R", [2.21, -0.12, 4.45], 10500.0)):
        o = np.array(pos)
        z = (X - o) / np.linalg.norm(X - o)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        cams[k] = dict(K=np.array([[f, 0, 1919.5], [0, f, 1079.5], [0, 0, 1]]), R=R, t=-R @ o,
                       plane_p=X + 1.2 * z, plane_n=z)
    W, H, sc = 96, 54, 40.0                        # a tiny grid: 96x54, each cell = 40 native px
    times = np.linspace(0, 1, 12)
    size = np.array([0.4, 0.4, 0.4])

    def truth(p, t):                               # a warm blob drifting up and sideways
        c = X + np.array([-0.05 + 0.1 * t, 0.05 - 0.1 * t, 0.0])
        return -3.0 * np.exp(-np.sum((p - c) ** 2, -1) / (2 * 0.05 ** 2))   # dn / 1e-6

    class Truth(torch.nn.Module):
        def forward(s, xn):
            x = (xn[:, :3] + 1) / 2 * torch.tensor(size, dtype=torch.float32, device=xn.device) + \
                torch.tensor(X - size / 2, dtype=torch.float32, device=xn.device)
            t = (xn[:, 3] + 1) / 2
            c = torch.tensor(X, dtype=torch.float32, device=xn.device) + torch.stack(
                [-0.05 + 0.1 * t, 0.05 - 0.1 * t, torch.zeros_like(t)], -1)
            return -3.0 * torch.exp(-((x - c) ** 2).sum(-1) / (2 * 0.05 ** 2))

    data = dict(cams={}, calib=dict(cameras={k: dict(R=c["R"].tolist(), t=c["t"].tolist()) for k, c in cams.items()}))
    for k, c in cams.items():
        data["cams"][k] = dict(K=c["K"], R=c["R"], t=c["t"], scale=sc, plane_p=c["plane_p"], plane_n=c["plane_n"],
                               time=times, H=H, W=W, noise=0.01)
    rig = Rig(data, X - size / 2, X + size / 2, (0.0, 1.0), dev, torch)
    tm = Truth().to(dev)
    vv, uu = np.mgrid[0:H, 0:W]
    peak = {}
    for k, c in data["cams"].items():
        dxs, dys = [], []
        for t in times:
            u = torch.tensor(uu.ravel(), dtype=torch.float32, device=dev)
            v = torch.tensor(vv.ravel(), dtype=torch.float32, device=dev)
            with torch.no_grad():
                du, dv, _ = rig.shift(tm, k, u, v, torch.full_like(u, float(t)), 96, 0.004, jitter=False)
            dxs.append(du.cpu().numpy().reshape(H, W))
            dys.append(dv.cpu().numpy().reshape(H, W))
        c["dx"] = (np.array(dxs) + np.random.default_rng(1).normal(0, 0.01, (len(times), H, W))).astype(np.float16)
        c["dy"] = (np.array(dys) + np.random.default_rng(2).normal(0, 0.01, (len(times), H, W))).astype(np.float16)
        c["valid"] = np.ones((len(times), H, W), bool)
        c["conf"] = np.ones((len(times), H, W), np.float16)
        peak[k] = float(np.abs(np.array(dys)).max())
    log("  synthetic peak shifts (native px): " + ", ".join(f"{k} {v:.3f}" for k, v in peak.items()))
    args.box_center, args.box_size = X.tolist(), size.tolist()
    model, rig, pools, lims, dev = train(data, args, log)
    rep = checks(model, rig, data, pools, args, dev, log)
    # recovered vs true field on a grid at t = 0.5
    g = np.stack(np.meshgrid(*[np.linspace(-0.8, 0.8, 21)] * 3, indexing="ij"), -1).reshape(-1, 3)
    xn = torch.tensor(np.c_[g, np.zeros(len(g))], dtype=torch.float32, device=dev)
    with torch.no_grad():
        est = model(xn).cpu().numpy()
        tru = tm(xn).cpu().numpy()
    corr = float(np.corrcoef(est, tru)[0, 1])
    log(f"  recovered vs true dn (t=0.5, 21^3 grid): correlation {corr:.3f}, peak {est.min():.2f} vs {tru.min():.2f} (x1e-6)")
    with open(os.path.join(args.out, "selftest.json"), "w") as fh:
        json.dump(dict(field_corr=corr, peak_est=float(est.min()), peak_true=float(tru.min()), checks=rep), fh, indent=1)


# --------------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", nargs="?")
    ap.add_argument("--take")
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--cams", nargs="*")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--out", default="runs/bos3d")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--rays", type=int, default=8192, help="rays per camera per step")
    ap.add_argument("--samples", type=int, default=64, help="samples per ray inside the box")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--vox-mm", type=float, nargs="*", default=[40, 20, 10, 5])
    ap.add_argument("--t-res-hz", type=float, nargs="*", default=[2, 5, 10, 15], help="time-plane cells per second per scale")
    ap.add_argument("--box-center", type=float, nargs=3, help="metres, world (default: where the optical axes cross)")
    ap.add_argument("--box-size", type=float, nargs=3, default=[0.7, 0.6, 0.7])
    ap.add_argument("--fd-mm", type=float, default=3.0, help="finite-difference step for the gradient")
    ap.add_argument("--w-space", type=float, default=1e-3)
    ap.add_argument("--w-time", type=float, default=1e-3)
    ap.add_argument("--w-l1", type=float, default=1e-3)
    ap.add_argument("--export-vox-mm", type=float, default=5.0)
    ap.add_argument("--export-fps", type=float, default=30.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    log = lambda *x, **k: print(*x, **{kk: v for kk, v in k.items() if kk == "flush"})
    if a.selftest:
        a.out = a.out if a.out != "runs/bos3d" else "runs/selftest"
        os.makedirs(a.out, exist_ok=True)
        if a.steps == 20000:
            a.steps = 600
        a.rays, a.samples, a.vox_mm, a.t_res_hz, a.w_l1 = min(a.rays, 2048), min(a.samples, 48), [80, 40, 20], [3, 6, 12], 0.0
        return selftest(a, log)
    data = load_package(a.package, a.take, a.t0, a.t1, a.cams, stride=a.stride, log=log)
    model, rig, pools, lims, dev = train(data, a, log)
    rep = checks(model, rig, data, pools, a, dev, log)
    with open(os.path.join(a.out, "report.json"), "w") as fh:
        json.dump(dict(args=vars(a), checks=rep), fh, indent=1)
    export(model, rig, lims, a, dev, log)


if __name__ == "__main__":
    main()
