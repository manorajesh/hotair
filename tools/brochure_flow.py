"""Brochure panel 3, vector-field version: the simulated air motion around the breath burst (hero3, t = 331.58 s) as
"smoke wires": a 3D lattice of straight lines released TAU seconds before the burst and carried by the simulated
velocity until the burst (material lines). Where the air is still the lattice stays straight; where the breath moves
the air it bends, stretches and curls. SIMULATED (detail_sim.py --save_u): the flow's large scales follow the fitted
velocity (bos_sl on the real window), its small scales are the simulation's.

  lattice   lines along camera L's right, up and depth axes, spacing SP, inside the same window as the slice panel
  advect    RK2 on the saved heat-carrying velocity (2.5 mm, per frame, linear in time); lines refined as they stretch
  colour    by the breath at the burst (sim dT, hifi_render density look) along the line: warm air pastel, tinted
            peach (near) to lavender (far) like the slice panel; still air faint silver
  head      ray-marched visual hull, dim grey, occluding lines behind it
  view      as brochure3's slice panel (camera L's direction turned by yaw, pitched)

usage: brochure_flow.py DIR [--tau 0.2] [--sp 0.045] [--yaw 22] [--pitch 14] [--out NAME]
       DIR has sim_u125/ (dT_detail.npy + u_detail.npy); writes DIR/NAME_p3.png
"""
import argparse, json, math, os, sys, time
import numpy as np, cv2, torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(__file__))
import hifi_render as HR
import brochure3 as B3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir")
    ap.add_argument("--sim", default="sim_u125"); ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--sp", type=float, default=0.045, help="lattice spacing, m")
    ap.add_argument("--axes", default="rud", help="line families: r (along right), u (up), d (depth)")
    ap.add_argument("--yaw", type=float, default=22); ap.add_argument("--pitch", type=float, default=14)
    ap.add_argument("--win", type=float, nargs=6, default=[-0.13, 0.29, -0.04, 0.38, -0.25, 0.17])
    ap.add_argument("--size", type=int, nargs=2, default=[2000, 3000]); ap.add_argument("--fill", type=float, default=0.78)
    ap.add_argument("--width", type=float, default=2.2, help="line sigma at the window centre, px")
    ap.add_argument("--still", type=float, default=0.16, help="brightness of lines in still air")
    ap.add_argument("--hiq", type=float, default=0.95, help="breath level shown at full colour (quantile on warm points)")
    ap.add_argument("--gain", type=float, default=1.0); ap.add_argument("--out", default="hotair_brochure3_flow")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); d = a.dir; dev = a.device; PW, PH = a.size
    torch.set_grad_enabled(False)

    # --- volumes at the burst: breath B and hull P (hifi_render's look), on the sim grid
    sc = HR.Scene("hero3", dev, 0.8, 4.0, 0.3, vol_dir=f"{d}/{a.sim}")
    ib = int(np.argmin(np.abs(sc.t - B3.T_BURST)))
    B, P = sc.frame(ib)
    lo_t = torch.tensor(sc.lo_w, dtype=torch.float32, device=dev); hi_t = torch.tensor(sc.hi_w, dtype=torch.float32, device=dev)
    BPt = torch.stack([B, P]).permute(0, 3, 2, 1)[None].contiguous()

    def sampBP(pts):
        g = 2 * (pts - lo_t) / (hi_t - lo_t) - 1
        return Fn.grid_sample(BPt, g.view(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros").view(2, *pts.shape[:-1])

    # --- velocity: (frames, 3, X, Y, Z) at 2.5 mm cell centres
    m = json.load(open(f"{d}/{a.sim}/dT_detail.json")); ts = np.asarray(m["times_s"])
    U = np.load(f"{d}/{a.sim}/u_detail.npy", mmap_mode="r"); f_ = 2
    ax = [np.asarray(x_) for x_ in m["axes_m"]]
    ulo = torch.tensor([0.5 * (x_[0] + x_[1]) for x_ in ax], dtype=torch.float32, device=dev)
    uhi = torch.tensor([0.5 * (x_[2 * (U.shape[2 + k] - 1)] + x_[2 * (U.shape[2 + k] - 1) + 1]) for k, x_ in enumerate(ax)],
                       dtype=torch.float32, device=dev)
    cache = {}

    def ufr(k):
        if k not in cache:
            if len(cache) > 3:
                cache.pop(min(cache))
            cache[k] = torch.as_tensor(np.asarray(U[k], np.float32), device=dev).permute(0, 3, 2, 1)[None].contiguous()
        return cache[k]

    def vel(pts, tt):
        fk = np.interp(tt, ts, np.arange(len(ts))); k = min(int(fk), len(ts) - 2); w = fk - k
        g = (2 * (pts - ulo) / (uhi - ulo) - 1).view(1, -1, 1, 1, 3)
        v0 = Fn.grid_sample(ufr(k), g, align_corners=True, padding_mode="zeros").view(3, -1).T
        v1 = Fn.grid_sample(ufr(k + 1), g, align_corners=True, padding_mode="zeros").view(3, -1).T
        return v0 * (1 - w) + v1 * w

    # --- lattice in camera L axes around the mouth
    prep = torch.load(B3.PREP, weights_only=False, mmap=True); R = np.asarray(prep["cams"]["L"]["R"], float)
    rL, uL, dL = R[0], -R[1], R[2]
    mouth = sc.mouth(sc.t[ib]); a0, a1, b0, b1, d0, d1 = a.win
    sp = a.sp; step = 0.0015
    rng = lambda lo_, hi_: np.arange(lo_ + 0.5 * ((hi_ - lo_) % sp), hi_ + 1e-9, sp)
    A_, B_, D_ = rng(a0, a1), rng(b0, b1), rng(d0, d1)
    lines = []                                                          # (family, points (n, 3) world)
    for f in a.axes:
        if f == "r":
            for b in B_:
                for dd in D_:
                    s_ = np.arange(a0, a1 + 1e-9, step); lines.append(mouth + s_[:, None] * rL + b * uL + dd * dL)
        if f == "u":
            for aa in A_:
                for dd in D_:
                    s_ = np.arange(b0, b1 + 1e-9, step); lines.append(mouth + aa * rL + s_[:, None] * uL + dd * dL)
        if f == "d":
            for aa in A_:
                for b in B_:
                    s_ = np.arange(d0, d1 + 1e-9, step); lines.append(mouth + aa * rL + b * uL + s_[:, None] * dL)
    print(f"lattice {len(A_)} x {len(B_)} x {len(D_)} ({sp * 100:.1f} cm), {len(lines)} lines", flush=True)

    # --- advect: all points of all lines together, refining stretched segments
    pts = [torch.tensor(l_, dtype=torch.float32, device=dev) for l_ in lines]
    t_rel = B3.T_BURST - a.tau; tt = t_rel; dt = 1 / 120.0; t0_ = time.time()
    while tt < B3.T_BURST - 1e-6:
        h = min(dt, B3.T_BURST - tt)
        n_ = [len(p_) for p_ in pts]; X = torch.cat(pts)
        k1 = vel(X, tt); k2 = vel(X + h * k1, tt + h)
        X = X + 0.5 * h * (k1 + k2); tt += h
        pts = list(torch.split(X, n_))
        for j, p_ in enumerate(pts):                                    # refine: midpoints where a segment > 1.5 step
            sl = (p_[1:] - p_[:-1]).norm(dim=1); long_ = sl > 1.5 * step
            if bool(long_.any()):
                mid = 0.5 * (p_[1:] + p_[:-1])
                out = torch.empty(len(p_) + int(long_.sum()), 3, device=dev)
                keep = torch.ones(len(out), dtype=torch.bool, device=dev)
                idx = torch.arange(len(p_), device=dev) + torch.cat([torch.zeros(1, dtype=torch.long, device=dev),
                                                                      torch.cumsum(long_.long(), 0)])
                out[idx] = p_
                mid_idx = idx[:-1][long_] + 1
                out[mid_idx] = mid[long_]
                pts[j] = out
    npts = sum(len(p_) for p_ in pts)
    print(f"advected {a.tau:.2f} s: {npts / 1e6:.2f} M points ({time.time() - t0_:.0f} s)", flush=True)

    # --- viewer (as brochure3)
    up = np.array([0, -1.0, 0])

    def rot(v, axis, ang):
        axis = axis / np.linalg.norm(axis); c, s_ = math.cos(ang), math.sin(ang)
        return v * c + np.cross(axis, v) * s_ + axis * (axis @ v) * (1 - c)
    fwd = rot(dL, up, math.radians(a.yaw)); fwd = rot(fwd, np.cross(fwd, up), math.radians(-a.pitch)); fwd /= np.linalg.norm(fwd)
    centre = mouth + 0.5 * (a0 + a1) * rL + 0.5 * (b0 + b1) * uL + 0.5 * (d0 + d1) * dL
    E = centre - fwd * 1.6
    right = np.cross(fwd, up); right /= np.linalg.norm(right); vup = np.cross(right, fwd)
    corners = np.array([mouth + x * rL + y * uL + z * dL for x in (a0, a1) for y in (b0, b1) for z in (d0, d1)])
    v_ = corners - E; z_ = v_ @ fwd; q = np.stack([(v_ @ right) / z_, -(v_ @ vup) / z_], -1)
    mn, mx = q.min(0), q.max(0); scl = min(PW * a.fill / (mx[0] - mn[0]), PH * a.fill / (mx[1] - mn[1]))
    off = np.array([PW, PH]) / 2 - scl * (mn + mx) / 2
    Et, Rt, Vt, Ft = [torch.tensor(x_, dtype=torch.float32, device=dev) for x_ in (E, right, vup, fwd)]
    offt = torch.tensor(off, dtype=torch.float32, device=dev)
    zc = float((centre - E) @ fwd)

    def proj(X):
        v = X - Et; z = v @ Ft
        return torch.stack([(v @ Rt) / z, -(v @ Vt) / z], -1) * scl + offt, z

    # --- head: ray-marched hull, depth + Lambert shade
    print("head ...", flush=True)
    yy, xx = torch.meshgrid(torch.arange(PH, device=dev, dtype=torch.float32), torch.arange(PW, device=dev, dtype=torch.float32), indexing="ij")
    dirs = ((xx - offt[0]) / scl)[..., None] * Rt - ((yy - offt[1]) / scl)[..., None] * Vt + Ft
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    hz = torch.full((PH, PW), 1e9, device=dev); hshade = torch.zeros(PH, PW, device=dev)
    Psm = Fn.avg_pool3d(BPt[:, 1:2], 5, 1, 2)                          # smooth hull for normals
    hit_t = torch.full((PH, PW), -1.0, device=dev)
    tn, tf = zc - 0.45, zc + 0.45
    for t_ in np.arange(tn, tf, 0.0015):
        X = Et + dirs * float(t_)
        g = 2 * (X - lo_t) / (hi_t - lo_t) - 1
        pv = Fn.grid_sample(BPt[:, 1:2], g.view(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros").view(PH, PW)
        new = (pv > 0.5) & (hit_t < 0)
        hit_t[new] = float(t_)
    hit = hit_t > 0
    Xh = Et + dirs * hit_t[..., None]
    eps = 0.004; gr = []
    for k in range(3):
        e_ = torch.zeros(3, device=dev); e_[k] = eps
        gp = Fn.grid_sample(Psm, (2 * (Xh + e_ - lo_t) / (hi_t - lo_t) - 1).view(1, -1, 1, 1, 3), align_corners=True).view(PH, PW)
        gm = Fn.grid_sample(Psm, (2 * (Xh - e_ - lo_t) / (hi_t - lo_t) - 1).view(1, -1, 1, 1, 3), align_corners=True).view(PH, PW)
        gr.append(gm - gp)
    nrm = torch.stack(gr, -1); nrm = nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-9)
    Lt = torch.tensor(-fwd + 0.6 * vup - 0.4 * right, dtype=torch.float32, device=dev); Lt = Lt / Lt.norm()
    lam = (nrm @ Lt).clamp(min=0); rim = (1 - (nrm @ -Ft).abs()).clamp(0, 1) ** 3
    hshade = torch.where(hit, 0.03 + 0.07 * lam + 0.06 * rim, torch.zeros_like(lam))
    hz = torch.where(hit, (Xh - Et) @ Ft, hz)

    # --- lines: per point heat, depth tint, splat by depth layers with depth-dependent width
    print("splat ...", flush=True)
    out = np.zeros((3, PH, PW), np.float32)
    zs_all = []
    segs = []
    for p_ in pts:
        q_, z = proj(p_); bp = sampBP(p_)
        segs.append((q_, z, bp[0], bp[1]))
        zs_all.append(z)
    zall = torch.cat(zs_all); zlo, zhi = float(torch.quantile(zall[::7], 0.01)), float(torch.quantile(zall[::7], 0.99))
    allB = torch.cat([s_[2] for s_ in segs]); hiB = float(torch.quantile(allB[allB > 0][::7], a.hiq))
    n_lay = 10; edges = np.linspace(zhi + 1e-3, zlo - 1e-3, n_lay + 1)   # far -> near
    lay_c = [torch.zeros(3, PH, PW, device=dev) for _ in range(n_lay)]; lay_w = [torch.zeros(PH, PW, device=dev) for _ in range(n_lay)]
    front, back = torch.tensor(B3.FRONT, device=dev), torch.tensor(B3.BACK, device=dev)
    for q_, z, bv, pv in segs:
        # sub-sample each segment to <= 0.5 px
        L_ = (q_[1:] - q_[:-1]).norm(dim=1); n_sub = (L_ / 0.5).ceil().clamp(min=1).long()
        rep = torch.repeat_interleave(torch.arange(len(L_), device=dev), n_sub)
        start = torch.repeat_interleave(torch.cumsum(n_sub, 0) - n_sub, n_sub)
        fr = ((torch.arange(len(rep), device=dev) - start).float() + 0.5) / n_sub[rep].float()
        Q = q_[rep] * (1 - fr[:, None]) + q_[rep + 1] * fr[:, None]
        Z = z[rep] * (1 - fr) + z[rep + 1] * fr
        bb = (bv[rep] * (1 - fr) + bv[rep + 1] * fr) / hiB
        inside = (pv[rep] * (1 - fr) + pv[rep + 1] * fr) > 0.5
        wlen = (L_[rep] / n_sub[rep].float())                           # px of line per splat
        xi = Q[:, 0].round().long(); yi = Q[:, 1].round().long()
        ok = (xi >= 0) & (xi < PW) & (yi >= 0) & (yi < PH) & ~inside
        ok &= Z < hz[yi.clamp(0, PH - 1), xi.clamp(0, PW - 1)] + 0.003   # occluded by the head
        x_ = bb.clamp(0, 1) ** 0.5
        depth01 = ((Z - zlo) / (zhi - zlo)).clamp(0, 1)                  # 0 near, 1 far
        tint = front[None] * (1 - depth01[:, None]) + back[None] * depth01[:, None]
        silver = torch.tensor([0.80, 0.82, 0.88], device=dev)
        col = (silver[None] * a.still * (1 - x_[:, None]) + tint * (0.5 + 1.3 * x_[:, None]) * x_[:, None]) * a.gain
        col = col * (1.15 - 0.45 * depth01[:, None])                    # fog
        lay = ((zhi - Z) / (zhi - zlo) * n_lay).long().clamp(0, n_lay - 1)   # 0 = far
        for l_ in range(n_lay):
            s_ = ok & (lay == l_)
            if not bool(s_.any()):
                continue
            lin = yi[s_] * PW + xi[s_]
            lay_w[l_].view(-1).index_add_(0, lin, wlen[s_])
            for c in range(3):
                lay_c[l_][c].view(-1).index_add_(0, lin, wlen[s_] * col[s_, c])
    # composite far -> near: each layer blurred by its depth (nearer = wider), normalised to unit line coverage
    for l_ in range(n_lay):
        zmid = 0.5 * (edges[l_] + edges[l_ + 1]); sig = a.width * zc / zmid
        k = int(4 * sig) * 2 + 1
        wb = cv2.GaussianBlur(lay_w[l_].cpu().numpy(), (k, k), sig) * (math.sqrt(2 * math.pi) * sig)
        cb = np.stack([cv2.GaussianBlur(lay_c[l_][c].cpu().numpy(), (k, k), sig) for c in range(3)]) * (math.sqrt(2 * math.pi) * sig)
        cov = np.clip(wb, 0, 1); colr = cb / np.maximum(wb, 1e-6)
        core = np.clip(cv2.GaussianBlur(lay_w[l_].cpu().numpy(), (0, 0), 0.45 * sig) * (math.sqrt(2 * math.pi) * 0.45 * sig), 0, 1)
        colr = colr * (0.75 + 0.45 * core)                               # brighter core: a tube, lit along its axis
        out = out * (1 - cov[None]) + colr * cov[None] * np.maximum(cov[None], 0.35)
    hs = hshade.cpu().numpy()
    head_a = hit.cpu().numpy().astype(np.float32)
    head_layer = np.stack([hs * 1.0, hs * 1.0, hs * 1.08])
    # lines in front of the head were kept, lines behind dropped; draw the head under all kept lines
    lines_rgb = out
    lines_cov = np.clip(lines_rgb.max(0) * 3, 0, 1)
    img = head_layer * head_a[None] * (1 - lines_cov[None]) + lines_rgb
    glow = np.stack([cv2.GaussianBlur(img[c], (0, 0), 12) for c in range(3)])
    img = 1 - np.exp(-1.6 * (img + 0.3 * glow))
    im = (np.clip(img.transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8)
    p = f"{d}/{a.out}_p3.png"; cv2.imwrite(p, im[..., ::-1])
    json.dump(dict(kind="SIMULATED flow: material lines (smoke wires) in the detail_sim velocity", args=vars(a),
                   t_burst=B3.T_BURST, t_release=t_rel, lines=len(lines), points=npts, method=__doc__),
              open(f"{d}/{a.out}_p3.json", "w"), indent=1)
    print(p, flush=True)


if __name__ == "__main__":
    main()
