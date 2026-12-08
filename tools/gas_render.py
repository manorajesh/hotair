"""Lit-gas renderer (prototype): the breath volume drawn as a scattering medium instead of glowing emission, so it reads
as real gas (smoke) lit by a lamp. Same volumes and scene as hifi_render (Scene.frame -> B breath, P speaker hull).

Model (single scattering + cheap multiple-scattering approximation; production smoke rendering, Wrenninge 2012/2015):
  sigma_t(x) = density * clip((B - lo) / (hi - lo))^1.2          extinction = scattering (white, albedo ~1)
  key light: direction L, transmittance to the light Tl(x) = exp(-int sigma_t toward L), computed once per frame on a
             light-aligned grid (resample, cumulative sum along the light axis, resample back)
  multiple scattering: sum over octaves i: a^i * phase_HG(theta, c^i g) * Tl(x)^(b^i)   (a = b = 0.5, c = 0.5)
  ambient: sky light times exp(-k * blurred density) (soft occlusion)
  camera march: C += T * sigma_t * (key * MS(x) + ambient(x)) * dt,  T *= exp(-sigma_t dt); speaker hull = dim shaded
  surface that also receives the gas's shadow

usage: gas_render.py WINDOW OUT.png --vol_dir DIR --t SECONDS [--az 90 --el 8] [--size 1080 1440] [hifi_render view options]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(__file__))
import hifi_render as HR


def hg(cos_t, g):
    return (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * cos_t).clamp(min=1e-6) ** 1.5)


def light_transmittance(sigma, lo, hi, L, dev, n_l=None):
    """Tl on the volume grid: exp(-optical depth from each voxel toward the light direction L (unit, world))."""
    nx, ny, nz = sigma.shape
    ext = torch.tensor(hi - lo, dtype=torch.float32, device=dev); cen = torch.tensor((hi + lo) / 2, dtype=torch.float32, device=dev)
    # light frame: w = L, u, v orthonormal; cube covering the box's bounding sphere
    Lt = torch.tensor(L, dtype=torch.float32, device=dev)
    a = torch.tensor([1.0, 0, 0], device=dev) if abs(L[0]) < 0.9 else torch.tensor([0, 1.0, 0], device=dev)
    U = torch.linalg.cross(Lt, a); U = U / U.norm(); V = torch.linalg.cross(Lt, U)
    r = float(ext.norm() / 2); vox = float((ext / torch.tensor([nx, ny, nz], device=dev)).min())
    n = n_l or int(min(400, 2 * r / vox))
    s = torch.linspace(-r, r, n, device=dev)
    # grid in the light frame: index k along -L... march from the light: w from +r (near the light) to -r
    gu, gv, gw = torch.meshgrid(s, s, s.flip(0), indexing="ij")
    P = cen + gu[..., None] * U + gv[..., None] * V + gw[..., None] * Lt
    g = (2 * (P - torch.tensor(lo, dtype=torch.float32, device=dev)) / ext - 1)[..., [2, 1, 0]][None]
    sg = Fn.grid_sample(sigma.permute(2, 1, 0)[None, None], g, align_corners=True, padding_mode="zeros")[0, 0]  # (u, v, w)
    tau = torch.cumsum(sg, dim=2) * (2 * r / (n - 1)) - 0.5 * sg * (2 * r / (n - 1))
    # back to the volume grid: voxel x -> (u, v, w) coordinates in the light grid
    axs = [torch.linspace(float(lo[i]), float(hi[i]), sh, device=dev) for i, sh in enumerate((nx, ny, nz))]
    X = torch.stack(torch.meshgrid(*axs, indexing="ij"), -1) - cen
    cu, cv, cw = X @ U, X @ V, X @ Lt
    gb = torch.stack([(-cw) / r, cv / r, cu / r], -1)[None]          # (w index reversed: s.flip), v, u -> grid (x=w, y=v, z=u)
    taub = Fn.grid_sample(tau[None, None], gb, align_corners=True, padding_mode="border")[0, 0]
    return torch.exp(-taub)


def render(sc, B, P, E, D, lo_K, hi_K, L, ns=400, density=120.0, key=(1.0, 0.97, 0.92), amb=(0.10, 0.11, 0.14), g=0.55,
           tint=None, dev="cuda:0", haze=0.0):
    lo_w, hi_w = sc.lo_w, sc.hi_w
    x = ((B - lo_K) / (hi_K - lo_K)).clamp(0, 1.5)
    # soft fade over the last `fade` m of the volume's faces (no visible box edge where the gas meets the boundary)
    fade = 0.025
    for k in range(3):
        d = torch.as_tensor(np.minimum(sc.ax[k] - lo_w[k], hi_w[k] - sc.ax[k]), dtype=torch.float32, device=dev)
        w = (d / fade).clamp(0, 1); w = w * w * (3 - 2 * w)
        sh = [1, 1, 1]; sh[k] = -1
        x = x * w.view(sh)
    sigma = density * x ** 1.2
    if haze > 0:                                                          # soft body around the wisps: blurred, from a lower level
        xl = ((B - 0.5 * lo_K) / (hi_K - 0.5 * lo_K)).clamp(0, 1.5)
        for k in range(3):
            d = torch.as_tensor(np.minimum(sc.ax[k] - lo_w[k], hi_w[k] - sc.ax[k]), dtype=torch.float32, device=dev)
            w = (d / fade).clamp(0, 1); w = w * w * (3 - 2 * w); sh = [1, 1, 1]; sh[k] = -1
            xl = xl * w.view(sh)
        sigma = sigma + haze * density * HR.gblur(xl, 0.006 / sc.vox)
    Tl = light_transmittance(sigma, lo_w, hi_w, L, dev)
    occ = torch.exp(-0.015 * HR.gblur(sigma, 6.0) * 1.0)              # soft ambient occlusion from nearby gas
    Ls = torch.tensor(L, dtype=torch.float32, device=dev)
    # multiple-scattering octaves (Wrenninge): Tl^(b^i), weights a^i, eccentricity c^i g
    keyc = torch.tensor(key, device=dev); ambc = torch.tensor(amb, device=dev)
    vols = torch.stack([sigma, Tl, occ, P, x])                        # one 5-channel lookup per sample
    Vt = vols.permute(0, 3, 2, 1)[None].contiguous()
    lo_t = torch.tensor(lo_w, dtype=torch.float32, device=dev); hi_t = torch.tensor(hi_w, dtype=torch.float32, device=dev)
    ob = HR.occupied_box(sc, B, P, lo_K)
    out = torch.zeros(len(D), 3, device=dev)
    if ob is None:
        return out
    blo = torch.tensor(ob[0], dtype=torch.float32, device=dev); bhi = torch.tensor(ob[1], dtype=torch.float32, device=dev)
    inv = 1 / torch.where(D.abs() < 1e-9, torch.full_like(D, 1e-9), D)
    t1, t2 = (blo - E) * inv, (bhi - E) * inv
    tn = torch.minimum(t1, t2).amax(-1).clamp(min=0); tf = torch.maximum(t1, t2).amin(-1)
    idx = (tf > tn).nonzero()[:, 0]
    for c0 in range(0, len(idx), 1 << 19):
        ii = idx[c0:c0 + (1 << 19)]
        o, d, a_, b_ = E[ii], D[ii], tn[ii], tf[ii]
        dt = (b_ - a_) / ns
        cos_t = (d @ Ls)                                              # angle between view ray and light direction
        ph = sum((0.5 ** i) * hg(cos_t, g * 0.5 ** i) for i in range(3)) * 4 * math.pi
        T = torch.ones(len(ii), device=dev); col = torch.zeros(len(ii), 3, device=dev); hit = torch.zeros(len(ii), dtype=torch.bool, device=dev)
        for k in range(ns):
            pts = o + d * (a_ + (k + 0.5) * dt)[:, None]
            gg = (2 * (pts - lo_t) / (hi_t - lo_t) - 1).view(1, -1, 1, 1, 3)
            s_, tl, oc, ps, xx = Fn.grid_sample(Vt, gg, align_corners=True, padding_mode="zeros").view(5, -1)
            ms = sum((0.5 ** i) * tl ** (0.5 ** i) for i in range(3))     # octave sum of the key light's transmittance
            al = (1 - torch.exp(-s_ * dt)) * (~hit)
            Li = keyc[None] * (ms * ph)[:, None] + ambc[None] * oc[:, None]
            if tint is not None:                                          # warmer gas a little peach
                Li = Li * (1 + tint[None] * xx.clamp(0, 1)[:, None])
            col += (T * al)[:, None] * Li
            T = T * (1 - al)
            new = (ps > 0.5) & ~hit
            if bool(new.any()):                                           # the speaker: dim, lit by the key through the gas
                q = pts[new]; e = 0.006
                Pt = Vt[:, 3:4]
                def sp(qq):
                    return Fn.grid_sample(Pt, (2 * (qq - lo_t) / (hi_t - lo_t) - 1).view(1, -1, 1, 1, 3), align_corners=True).view(-1)
                grad = torch.stack([sp(q + torch.tensor(v, device=dev) * e) - sp(q - torch.tensor(v, device=dev) * e)
                                    for v in ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])], -1)
                nrm = -grad / (grad.norm(dim=-1, keepdim=True) + 1e-9)
                lam = (nrm @ Ls).clamp(min=0)
                shade = 0.04 + 0.16 * lam * tl[new]
                col[new] += (T[new] * shade)[:, None] * torch.tensor([0.80, 0.80, 0.84], device=dev)
                hit |= new; T = torch.where(new, torch.zeros_like(T), T)
            if k % 32 == 31 and bool((T < 0.003).all()):
                break
        out[ii] = col
    return out


def tone(img, exposure=1.4):
    g = img.permute(2, 0, 1)[None]
    blur = Fn.avg_pool2d(Fn.avg_pool2d(g, 15, 1, 7), 15, 1, 7)
    o = img + 0.12 * blur[0].permute(1, 2, 0)
    o = 1 - torch.exp(-exposure * o)
    return (o.clamp(0, 1) ** (1 / 1.15) * 255).round().byte()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("window"); ap.add_argument("out")
    ap.add_argument("--vol_dir", default=None); ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--az", type=float, default=90.0); ap.add_argument("--el", type=float, default=8.0)
    ap.add_argument("--dist", type=float, default=1.4); ap.add_argument("--vfov", type=float, default=34.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1080, 1440]); ap.add_argument("--ns", type=int, default=400)
    ap.add_argument("--lo", type=float, default=0.8); ap.add_argument("--hi", type=float, default=4.0)
    ap.add_argument("--keep_m", type=float, default=0.3); ap.add_argument("--raw", action="store_true")
    ap.add_argument("--density", type=float, default=120.0, help="extinction per metre at full breath level")
    ap.add_argument("--light", type=float, nargs=2, default=[150.0, 35.0], help="key light az el (deg; az as the camera's)")
    ap.add_argument("--g", type=float, default=0.55); ap.add_argument("--exposure", type=float, default=1.4)
    ap.add_argument("--tint", type=float, nargs=3, default=None, help="extra colour for the warmest gas, e.g. 0.15 -0.05 -0.15")
    ap.add_argument("--haze", type=float, default=0.0, help="soft blurred body around the wisps (fraction of density)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); dev = a.device
    torch.set_grad_enabled(False)
    sc = HR.Scene(a.window, dev, a.lo, a.hi, a.keep_m, a.vol_dir, a.raw)
    i = int(np.argmin(np.abs(sc.t - a.t)))
    B, P = sc.frame(i)
    mouth = sc.mouth(sc.t[i]); target = mouth + np.array([0, -0.03, 0.03])
    fwd, right, up = HR.camera_basis(a.az, a.el)
    W, H = a.size
    E, D = HR.view_rays(target, fwd, right, up, a.dist, W, H, a.vfov, 0.0, dev)
    lf, _, _ = HR.camera_basis(a.light[0], a.light[1]); L = -lf        # direction from the scene toward the light
    t0 = time.time()
    col = render(sc, B, P, E, D, a.lo, a.hi, L, ns=a.ns, density=a.density, g=a.g,
                 tint=torch.tensor(a.tint, device=dev) if a.tint else None, dev=dev, haze=a.haze)
    im = tone(col.view(H, W, 3), a.exposure).cpu().numpy()
    import cv2
    cv2.imwrite(a.out, im[..., ::-1])
    print(f"{a.out} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
