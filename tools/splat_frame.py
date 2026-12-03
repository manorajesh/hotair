#!/usr/bin/env python3
"""Prototype: fit one frame of the plume with additive 3D Gaussians instead of K-Planes, and compare.

  python tools/splat_frame.py local/hifi.json [--frame 90] [--n 60000] [--steps 1500] [--cams L,C,R] [--kplanes]

Air isn't a surface, so this is not regular Gaussian splatting (sorted, alpha-blended blobs). Density is a plain sum
of 3D Gaussians, and a shadowgram is the Laplacian of density summed along each line of sight. The line integral of a
3D Gaussian is a 2D Gaussian on the image (exact up to the local affine approximation of perspective), so each phone's
projection is a sum of 2D Gaussians splatted into the crop. After that it is the same as the K-Planes fit: binomial
blur + 5-point Laplacian, per-camera gain, smooth-L1 in noise units, hull and round cross-section prior (they scale
each Gaussian's amplitude by the prior at its centre).

--cams L,R holds out the others: their hull is not used and the round prior is rebuilt from the kept phones only,
and the held-out phones are predicted at the end. --kplanes also fits a single-frame K-Planes model on the same
phones, frame and priors, for a like-for-like comparison.

Writes to <output>/splat/: correlations (json), seen-vs-predicted images, and density projections (front/side/top)
for both representations.
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import hotair as H  # noqa: E402
from hotair_lib import field as Fd  # noqa: E402
from hotair_lib.render import _corrs  # noqa: E402

WIN = 9                      # splat window half-size in pixels (19 x 19)
S_MIN, S_MAX = 0.0004, 0.0025  # Gaussian scale range (m): 3 sigma of the largest still fits the window
# (the shadowgrams are high-passed, so broad blobs carry little signal; many small ones build the large shapes)


def quat_to_rot(q):
    import torch
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


class Splats:
    def __init__(s, pts, amp0, device):
        import torch
        n = len(pts)
        s.mu = torch.tensor(pts, dtype=torch.float32, device=device, requires_grad=True)
        s.rs = torch.full((n, 3), -0.6, device=device).add_(0.2 * torch.randn(n, 3, device=device)).requires_grad_()
        s.q = torch.randn(n, 4, device=device).requires_grad_()
        s.ra = torch.full((n,), math.log(math.expm1(amp0)), device=device).requires_grad_()

    def params(s):
        return [s.mu, s.rs, s.q, s.ra]

    def scales(s):
        import torch
        return S_MIN + (S_MAX - S_MIN) * torch.sigmoid(s.rs)

    def amp(s, scene, tn):
        import torch
        return torch.nn.functional.softplus(s.ra) * scene.weight(s.mu, tn.expand(len(s.mu)))


def splat_projection(sp, scene, tn, cam, H, W, x0, y0):
    """Projected density (line integrals) on the crop grid with a 2-px border: (H+4, W+4)."""
    import torch
    K, R, t = cam["K"], cam["R"], cam["t"]
    mu = sp.mu
    Xc = mu @ R.T + t
    X, Y, Z = Xc.unbind(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * X / Z + cx - x0 + 2
    v = fy * Y / Z + cy - y0 + 2
    zero = torch.zeros_like(Z)
    J = torch.stack([fx / Z, zero, -fx * X / Z ** 2, zero, fy / Z, -fy * Y / Z ** 2], -1).view(-1, 2, 3)
    Rq = quat_to_rot(sp.q)
    s = sp.scales()
    M = J @ R[None] @ Rq                                       # (N, 2, 3)
    S2 = (M * (s ** 2)[:, None, :]) @ M.transpose(1, 2)
    S2 = S2 + 0.3 * torch.eye(2, device=mu.device)              # pixel-footprint low-pass, as in 3DGS
    a, b, c = S2[:, 0, 0], S2[:, 0, 1], S2[:, 1, 1]
    det = a * c - b * b
    ia, ib, ic = c / det, -b / det, a / det
    # peak of the line integral through the centre: amp * sqrt(2 pi / (d^T Sigma^-1 d))
    cen = -R.T @ t
    d = mu - cen
    d = d / d.norm(dim=-1, keepdim=True)
    wloc = (d[:, None, :] @ Rq)[:, 0]                           # direction in the Gaussian's frame
    qf = ((wloc / s) ** 2).sum(-1)
    peak = sp.amp(scene, tn) * torch.sqrt(2 * math.pi / qf)
    off = torch.arange(-WIN, WIN + 1, device=mu.device, dtype=torch.float32)
    cu, cv = u.detach().round(), v.detach().round()
    pu = cu[:, None, None] + off[None, None, :]                 # (N, 1, 25)
    pv = cv[:, None, None] + off[None, :, None]                 # (N, 25, 1)
    du, dv = pu - u[:, None, None], pv - v[:, None, None]
    e = ia[:, None, None] * du * du + 2 * ib[:, None, None] * du * dv + ic[:, None, None] * dv * dv
    val = peak[:, None, None] * torch.exp(-0.5 * e)
    Hp, Wp = H + 4, W + 4
    inside = (pu >= 0) & (pu < Wp) & (pv >= 0) & (pv < Hp)
    idx = torch.where(inside, pv * Wp + pu, torch.full_like(pu * pv, Hp * Wp)).long()
    img = torch.zeros(Hp * Wp + 1, device=mu.device).index_add(0, idx.reshape(-1), val.reshape(-1))
    return img[:-1].view(Hp, Wp)


def splat_volume(sp, scene, tn, lo, n, vox, chunk=4000):
    """Density of the Gaussians on a regular grid (nx, ny, nz) by splatting each into a local window."""
    import torch
    with torch.no_grad():
        vol = torch.zeros(n[0] * n[1] * n[2] + 1, device=sp.mu.device)
        r = int(math.ceil(3 * S_MAX / vox))
        off = torch.arange(-r, r + 1, device=sp.mu.device)
        O = torch.stack(torch.meshgrid(off, off, off, indexing="ij"), -1).view(-1, 3).float()
        # anti-alias: widen every Gaussian to at least the voxel footprint, keeping its total density
        s0 = sp.scales()
        s = torch.sqrt(s0 ** 2 + (0.5 * vox) ** 2)
        amp = sp.amp(scene, tn) * (s0 / s).prod(-1)
        r = int(math.ceil(3 * float(s.max()) / vox))
        off = torch.arange(-r, r + 1, device=sp.mu.device)
        O = torch.stack(torch.meshgrid(off, off, off, indexing="ij"), -1).view(-1, 3).float()
        Rq = quat_to_rot(sp.q)
        lo_t = torch.tensor(lo, dtype=torch.float32, device=sp.mu.device)
        nn_ = torch.tensor(n, device=sp.mu.device)
        for i in range(0, len(amp), chunk):
            mu = sp.mu[i:i + chunk]
            c = ((mu - lo_t) / vox).round()
            g = c[:, None, :] + O[None]                         # (n, m, 3) voxel indices
            x = lo_t + g * vox - mu[:, None, :]
            loc = x @ Rq[i:i + chunk]                           # into the Gaussian's frame
            e = ((loc / s[i:i + chunk, None, :]) ** 2).sum(-1)
            val = amp[i:i + chunk, None] * torch.exp(-0.5 * e)
            gi = g.long()
            ok = ((gi >= 0) & (gi < nn_)).all(-1)
            lin = (gi[..., 0] * n[1] + gi[..., 1]) * n[2] + gi[..., 2]
            lin = torch.where(ok, lin, torch.full_like(lin, n[0] * n[1] * n[2]))
            vol.index_add_(0, lin.reshape(-1), val.reshape(-1))
        return vol[:-1].view(*n).cpu().numpy()


def frame_data(data, ti, cams, fc, log):
    """One frame, the chosen phones; hull and round prior from those phones only."""
    out = dict(data, nT=1, t=data["t"][ti:ti + 1])
    out["cams"] = {}
    for k in cams:
        c = dict(data["cams"][k])
        for key in ("sg", "valid", "hull"):
            c[key] = c[key][ti:ti + 1]
        sp = c["sigpix"]
        sp = sp[sp[:, 0] == ti].copy()
        sp[:, 0] = 0
        c["sigpix"] = sp
        out["cams"][k] = c
    out["round"] = Fd.round_prior(out, fc, log) if fc.get("round_prior", True) else None
    return out


def fit_splats(fd, gains, args, log):
    import torch
    import torch.nn.functional as Fn
    dev = Fd.pick_device()
    torch.manual_seed(0)
    scene = Fd.Scene(fd, dev)
    tn = torch.full((1,), -1.0, device=dev)
    # start: Gaussians spread uniformly through the space the priors allow
    rng = np.random.default_rng(0)
    pts = []
    while sum(len(p) for p in pts) < args.n:
        cand = fd["lo"] + rng.random((400000, 3)) * (fd["hi"] - fd["lo"])
        w = scene.weight(torch.tensor(cand, dtype=torch.float32, device=dev), tn.expand(len(cand))).cpu().numpy()
        pts.append(cand[w > 0.5])
    pts = np.concatenate(pts)[:args.n]
    sp = Splats(pts, args.amp0 * 20000 / args.n, dev)   # same total density whatever the count
    cams = list(fd["cams"])
    cam = {k: dict(K=torch.tensor(fd["cams"][k]["K"], dtype=torch.float32, device=dev),
                   R=torch.tensor(fd["cams"][k]["R"], dtype=torch.float32, device=dev),
                   t=torch.tensor(fd["cams"][k]["t"], dtype=torch.float32, device=dev)) for k in cams}
    sg = {k: torch.tensor(fd["cams"][k]["sg"][0].astype(np.float32), device=dev) for k in cams}
    val = {k: torch.tensor(fd["cams"][k]["valid"][0], device=dev).float() for k in cams}
    gk = torch.tensor([math.log(gains[k]) for k in cams], device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [sp.mu], "lr": args.lr_pos}, {"params": [sp.rs, sp.q], "lr": 1e-2},
                            {"params": [sp.ra], "lr": 2e-2}, {"params": [gk], "lr": 5e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0)
    hist = []
    gacc = torch.zeros(args.n, device=dev)
    t0 = time.time()
    log(f"  splats: {args.n} Gaussians on {dev}, {args.steps} steps, phones {','.join(cams)}")
    for step in range(args.steps):
        loss = 0
        for i, k in enumerate(cams):
            c = fd["cams"][k]
            Hc, Wc = c["sg"].shape[1:]
            P = splat_projection(sp, scene, tn, cam[k], Hc, Wc, c["x0"], c["y0"])
            pred = Fd.laplacian_of(P[None])[0] * torch.exp(gk[i])
            loss = loss + (val[k] * Fn.smooth_l1_loss(pred, sg[k], reduction="none", beta=1.0)).sum() / val[k].sum()
        loss = loss / len(cams)
        s = sp.scales()
        aniso = Fn.relu(torch.log(s.amax(-1) / s.amin(-1)) - math.log(args.max_aniso)).mean()
        amp = Fn.softplus(sp.ra)
        total = loss + args.sparsity * amp.mean() + 0.1 * aniso + 1e-2 * ((gk - gk.detach().mean()) ** 2).sum()
        opt.zero_grad()
        total.backward()
        gacc += sp.mu.grad.norm(dim=-1)
        opt.step()
        sched.step()
        hist.append(loss.item())
        # recycle: Gaussians that faded out move next to the ones the fit is pulling hardest on
        if args.recycle and step % 200 == 199 and step < 0.7 * args.steps:
            with torch.no_grad():
                a = sp.amp(scene, tn)
                dead = torch.nonzero(a < 0.02 * a.median()).squeeze(1)
                m = min(len(dead), args.n // 20)
                if m:
                    dead = dead[torch.randperm(len(dead), device=dev)[:m]]
                    src = torch.topk(gacc, m).indices
                    sp.mu[dead] = sp.mu[src] + torch.randn(m, 3, device=dev) * sp.scales()[src]
                    sp.rs[dead] = sp.rs[src] - 0.3
                    sp.q[dead] = sp.q[src]
                    sp.ra[dead] = sp.ra[src]
                    for p in sp.params():
                        st = opt.state[p]
                        st["exp_avg"][dead] = 0
                        st["exp_avg_sq"][dead] = 0
                gacc.zero_()
        if step % 100 == 0 or step == args.steps - 1:
            log(f"    step {step:5d}  fit {np.mean(hist[-100:]):.4f}  {time.time() - t0:.0f}s")
    gains_out = {k: float(torch.exp(gk[i].detach())) for i, k in enumerate(cams)}
    return sp, scene, cam, gains_out, time.time() - t0


def predict_splats(sp, scene, data, k, gain):
    import torch
    dev = sp.mu.device
    c = data["cams"][k]
    cam = dict(K=torch.tensor(c["K"], dtype=torch.float32, device=dev), R=torch.tensor(c["R"], dtype=torch.float32, device=dev),
               t=torch.tensor(c["t"], dtype=torch.float32, device=dev))
    Hc, Wc = c["sg"].shape[1:]
    with torch.no_grad():
        P = splat_projection(sp, scene, torch.full((1,), -1.0, device=dev), cam, Hc, Wc, c["x0"], c["y0"])
        return (Fd.laplacian_of(P[None])[0] * gain).cpu().numpy()


def held_out_gain(gains, k, ref):
    """A held-out phone has no fitted gain: use the trained phones' mean, scaled like the reference run's gains."""
    kept = list(gains)
    return float(np.mean([gains[j] / ref[j] for j in kept]) * ref[k])


def projections(vol):
    """Front (along z, roughly the phones' view), side (along x) and top (along y) sums, as one image."""
    f = vol.sum(2).T            # (y, x)
    s = vol.sum(0)              # (y, z)
    t = vol.sum(1).T            # (z, x)
    def g(a):
        l = np.percentile(a, 99.7) + 1e-12
        return (np.clip(a / l, 0, 1) ** 0.7 * 255).astype(np.uint8)
    def lap(a):
        L = cv2.Laplacian(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.7), cv2.CV_32F)
        l = np.percentile(np.abs(L), 99.5) + 1e-12
        return (np.clip(0.5 + 0.5 * L / l, 0, 1) * 255).astype(np.uint8)
    pad = lambda a, h: np.pad(a, ((0, h - a.shape[0]), (0, 4)), constant_values=40)
    h = max(f.shape[0], s.shape[0], t.shape[0])
    return np.hstack([pad(g(f), h), pad(lap(f), h), pad(g(s), h), pad(lap(s), h), pad(g(t), h)])


def main():
    global S_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--frame", type=int, default=90)
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--cams", default="")
    ap.add_argument("--amp0", type=float, default=0.3)
    ap.add_argument("--lr_pos", type=float, default=2e-4)
    ap.add_argument("--sparsity", type=float, default=1e-3)
    ap.add_argument("--max_aniso", type=float, default=4.0)
    ap.add_argument("--s_min", type=float, default=S_MIN)
    ap.add_argument("--recycle", type=int, default=1)
    ap.add_argument("--kplanes", action="store_true")
    ap.add_argument("--kp_steps", type=int, default=2000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    S_MIN = args.s_min

    import torch
    cfg = H.load_cfg(args.project)
    fc = cfg.get("field", {})
    fit = pickle.load(open(H.out(cfg, "field", "fit.pkl"), "rb"))
    data = fit["data"]
    ck = torch.load(H.out(cfg, "field", "field.pt"), map_location="cpu")
    ref_gains = ck["gains"]
    allc = list(data["cams"])
    cams = args.cams.split(",") if args.cams else allc
    held = [k for k in allc if k not in cams]
    tag = args.tag or ("all" if not held else "".join(cams))
    out = H.out(cfg, "splat")
    os.makedirs(out, exist_ok=True)
    log = print
    ti = args.frame
    fd = frame_data(data, ti, cams, fc, log)
    fd_all = frame_data(data, ti, allc, fc, lambda *_: None)   # only for the held-out phones' images

    sp, scene, cam, gains, secs = fit_splats(fd, ref_gains, args, log)
    res = {"frame": ti, "phones": cams, "held_out": held, "n": args.n, "steps": args.steps, "splat_seconds": round(secs)}
    corr = {}
    preds = {}
    for k in allc:
        g = gains[k] if k in gains else held_out_gain(gains, k, ref_gains)
        p = predict_splats(sp, scene, fd_all, k, g)
        c = fd_all["cams"][k]
        corr[k] = [round(float(x), 3) for x in _corrs(c["sg"][0].astype(np.float32), p, c["valid"][0])]
        preds[k] = p
    res["splat"] = corr
    log(f"  splats: signed/energy correlation {corr}  ({secs:.0f}s)")

    vox = 0.002
    lo, hi = fd["lo"], fd["hi"]
    n = [int(round((hi[i] - lo[i]) / vox)) + 1 for i in range(3)]
    vol_s = splat_volume(sp, scene, torch.full((1,), -1.0, device=sp.mu.device), lo, n, vox)
    rows = [("splats", vol_s)]
    np.save(os.path.join(out, f"splat_{tag}.npy"), vol_s.astype(np.float16))
    torch.save(dict(mu=sp.mu.detach().cpu(), rs=sp.rs.detach().cpu(), q=sp.q.detach().cpu(), ra=sp.ra.detach().cpu(),
                    s_min=S_MIN, s_max=S_MAX, gains=gains, frame=ti, phones=cams), os.path.join(out, f"splat_{tag}.pt"))

    def kp_eval(model, kscene, kgain, name, frame):
        if held:   # rays for every phone, but only the kept phones' hull (no peeking at the held-out ones)
            full = Fd.Scene(fd_all, kscene.dev)
            full.round = kscene.round
            for k in held:
                full.cams[k]["hull"] = torch.ones_like(full.cams[k]["hull"])
            kscene = full
        cc = {}
        for k in allc:
            g = kgain(k) if k in cams or name == "kplanes_hifi" else held_out_gain({j: kgain(j) for j in cams}, k, ref_gains)
            p = Fd.predict_camera(model, kscene, lambda _k, g=g: g, k, frame, ns=96)
            c = fd_all["cams"][k]
            cc[k] = [round(float(x), 3) for x in _corrs(c["sg"][0].astype(np.float32), p, c["valid"][0])]
        return cc

    if not held:   # the long multi-frame run, at the same frame
        model, kscene, kgain = Fd.load(H.out(cfg, "field", "field.pt"), data)
        res["kplanes_hifi"] = kp_eval(model, kscene, kgain, "kplanes_hifi", ti)
        log(f"  K-Planes (26k-step 6 s run) at this frame: {res['kplanes_hifi']}")
        rows.append(("kplanes_hifi", Fd.export_volume(model, kscene, data, vox * 1000, frames=[ti])[0].astype(np.float32)))
    if args.kplanes:   # single frame, same phones and priors
        kcfg = dict(cfg, field=dict(fc, steps=args.kp_steps, snapshots=0))
        tdir = os.path.join(out, f"kp_{tag}")
        os.makedirs(tdir, exist_ok=True)
        t0 = time.time()
        model, kscene, _ = Fd.train(fd, kcfg, tdir, log=log)
        kgains = torch.load(os.path.join(tdir, "field.pt"), map_location="cpu")["gains"]
        res["kplanes_seconds"] = round(time.time() - t0)
        res["kplanes_1frame"] = kp_eval(model, kscene, lambda k: kgains[k], "kplanes_1frame", 0)
        log(f"  K-Planes (single frame, same phones, {args.kp_steps} steps, {res['kplanes_seconds']}s): {res['kplanes_1frame']}")
        rows.append(("kplanes_1frame", Fd.export_volume(model, kscene, fd, vox * 1000, frames=[0])[0].astype(np.float32)))

    json.dump(res, open(os.path.join(out, f"result_{tag}.json"), "w"), indent=1)
    # images: projections of each representation's density, and seen | splat prediction per phone
    ims = []
    for name, v in rows:
        im = projections(v)
        cv2.putText(im, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1)
        ims.append(im)
    w = max(i.shape[1] for i in ims)
    cv2.imwrite(os.path.join(out, f"projections_{tag}.png"), np.vstack([np.pad(i, ((0, 6), (0, w - i.shape[1]))) for i in ims]))
    tiles = []
    for k in allc:
        o = fd_all["cams"][k]["sg"][0].astype(np.float32)
        g = lambda a: (np.clip(0.5 + a / 8, 0, 1) * 255).astype(np.uint8)
        tiles.append(np.hstack([g(o), np.full((o.shape[0], 4), 40, np.uint8), g(preds[k])]))
    hmax = max(t.shape[0] for t in tiles)
    cv2.imwrite(os.path.join(out, f"seen_vs_splat_{tag}.png"),
                np.hstack([np.pad(t, ((0, hmax - t.shape[0]), (0, 12)), constant_values=25) for t in tiles]))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
