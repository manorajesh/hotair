"""Simulated fine detail for a v3 window: a high-resolution buoyant smoke simulation (2.5 mm) around the speaker's head,
whose large scales are locked to the reconstruction and whose small scales come from the physics. SIMULATED DETAIL:
the filaments are not measured in 3D; only their large-scale envelope, position and timing are (v3).

Per step (dt = 1 / (60 * substeps)):
  velocity   MacCormack self-advection + Boussinesq buoyancy (g dT / T0, up = -y) + vorticity confinement;
             low-pass (sigma ~ lp_mm) nudged to the fitted velocity field (bos_sl run on the real window, 24 mm) if
             given; zero inside the speaker (visual hull, 8 mm); made divergence-free with FFTs; sponge at the edges
  heat       MacCormack advection; low-pass nudged to the v3 field (Gaussian, lp_mm) with the heat added modulated by
             band-limited noise (clumpy injection -> filaments); >= 0; = v3 field inside the speaker and at the edges
Output: dT (K) float16 (frames, X, Y, Z) at the v3 frame times, plus a json with the grid.

usage: detail_sim.py WINDOW OUT_DIR [--h_mm 2.5] [--vel SL_RUN_DIR] [--t0 S --t1 S] [--substeps 2] [--save_u 2]
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as Fn
from scipy import ndimage

# inputs per window; HOTAIR_V3 / HOTAIR_SIL / HOTAIR_WEB point them elsewhere (e.g. runs/long)
V3 = os.environ.get("HOTAIR_V3", "/home/bogo/hotair_work/runs/v3")
SIL = os.environ.get("HOTAIR_SIL", "/home/bogo/hotair_work/mac_extras_2026-12-03/3d")
WEB = os.environ.get("HOTAIR_WEB", "/home/bogo/code/mano.raje.sh/public/hotair/breath/vol")


def fft_k(n, h, dev):
    kx = torch.fft.fftfreq(n[0], d=h, device=dev) * 2 * math.pi
    ky = torch.fft.fftfreq(n[1], d=h, device=dev) * 2 * math.pi
    kz = torch.fft.rfftfreq(n[2], d=h, device=dev) * 2 * math.pi
    KX, KY, KZ = torch.meshgrid(kx, ky, kz, indexing="ij")
    return KX, KY, KZ


class Sim:
    def __init__(s, lo, hi, h, dev, lp_mm, sponge_m):
        s.dev, s.h = dev, h
        s.n = [int(round((hi[i] - lo[i]) / h)) for i in range(3)]
        s.lo = np.asarray(lo, float); s.hi = s.lo + np.array(s.n) * h
        s.ax = [s.lo[i] + (np.arange(s.n[i]) + 0.5) * h for i in range(3)]
        g = [torch.linspace(-1 + 1 / s.n[i], 1 - 1 / s.n[i], s.n[i], device=dev) for i in range(3)]
        s.base = torch.stack(torch.meshgrid(*g, indexing="ij"), -1)          # normalised cell centres (align_corners=False)
        s.scale = torch.tensor([2 / (s.n[i] * h) for i in range(3)], device=dev).view(1, 1, 1, 3)
        KX, KY, KZ = fft_k(s.n, h, dev)
        s.K = (KX, KY, KZ); s.K2 = KX ** 2 + KY ** 2 + KZ ** 2; s.K2[0, 0, 0] = 1.0
        sig = lp_mm / 1000
        s.G = torch.exp(-0.5 * s.K2 * sig ** 2); s.G[0, 0, 0] = 1.0
        # sponge weight: 1 inside, 0 at the faces, over sponge_m
        w = torch.ones(s.n, device=dev)
        for i in range(3):
            d = torch.minimum(torch.arange(s.n[i], device=dev), torch.arange(s.n[i], device=dev).flip(0)).float() * h
            r = (d / sponge_m).clamp(0, 1); r = 0.5 - 0.5 * torch.cos(math.pi * r)
            shape = [1, 1, 1]; shape[i] = s.n[i]
            w = w * r.view(shape)
        s.sponge = w
        s.u = torch.zeros(3, *s.n, device=dev); s.T = torch.zeros(s.n, device=dev)

    def lowpass_big(s, x):
        if not hasattr(s, "Gb"):
            s.Gb = torch.exp(-0.5 * s.K2 * s.big ** 2); s.Gb[0, 0, 0] = 1.0
        return torch.fft.irfftn(torch.fft.rfftn(x) * s.Gb, s=s.n)

    def lowpass(s, x):
        return torch.fft.irfftn(torch.fft.rfftn(x) * s.G, s=s.n)

    def samp(s, V, pos):
        """V (C, X, Y, Z) at normalised pos (X, Y, Z, 3) -> (C, X, Y, Z)."""
        return Fn.grid_sample(V[None], pos[..., [2, 1, 0]][None], mode="bilinear", padding_mode="border",
                              align_corners=False)[0]

    def advect(s, V, u, dt):
        """MacCormack advection of V (C, X, Y, Z) by u (3, X, Y, Z) m/s, limited to the back-traced neighbourhood."""
        du = (u.permute(1, 2, 3, 0) * dt) * s.scale
        back = s.base - du
        Vf = s.samp(V, back)
        Vb = s.samp(Vf, s.base + du)
        Vc = Vf + 0.5 * (V - Vb)
        mx = s.samp(Fn.max_pool3d(V[None], 3, 1, 1)[0], back)
        mn = -s.samp(Fn.max_pool3d(-V[None], 3, 1, 1)[0], back)
        return torch.minimum(torch.maximum(Vc, mn), mx)

    def project(s):
        U = [torch.fft.rfftn(s.u[i]) for i in range(3)]
        dot = (s.K[0] * U[0] + s.K[1] * U[1] + s.K[2] * U[2]) / s.K2
        s.u = torch.stack([torch.fft.irfftn(U[i] - s.K[i] * dot, s=s.n) for i in range(3)])

    def dealias(s, x):
        """Exponential spectral filter of order 16: removes only the highest wavenumbers (grid-scale noise)."""
        if not hasattr(s, "F16"):
            kmax = math.pi / s.h
            kn = torch.sqrt(s.K2) / kmax
            s.F16 = torch.exp(-36.0 * kn.clamp(max=1.5) ** 16)
        return torch.fft.irfftn(torch.fft.rfftn(x) * s.F16, s=s.n)

    def smooth(s, x, sig_cells):
        G = torch.exp(-0.5 * s.K2 * (sig_cells * s.h) ** 2); G[0, 0, 0] = 1.0
        return torch.fft.irfftn(torch.fft.rfftn(x) * G, s=s.n)

    def vorticity_confinement(s, eps):
        u, h = torch.stack([s.smooth(s.u[k], 1.5) for k in range(3)]), s.h

        def d(f, ax):
            return (f.roll(-1, ax) - f.roll(1, ax)) / (2 * h)
        wx = d(u[2], 1) - d(u[1], 2); wy = d(u[0], 2) - d(u[2], 0); wz = d(u[1], 0) - d(u[0], 1)
        wm = torch.sqrt(wx ** 2 + wy ** 2 + wz ** 2 + 1e-12)
        nx, ny, nz = d(wm, 0), d(wm, 1), d(wm, 2)
        nn = torch.sqrt(nx ** 2 + ny ** 2 + nz ** 2 + 1e-12)
        nx, ny, nz = nx / nn, ny / nn, nz / nn
        return eps * h * torch.stack([ny * wz - nz * wy, nz * wx - nx * wz, nx * wy - ny * wx])


def band_noise(n, h, dev, lo_mm, hi_mm, gen):
    """Band-limited Gaussian noise (unit std), wavelengths between lo_mm and hi_mm."""
    x = torch.randn(*n, device=dev, generator=gen)
    KX, KY, KZ = fft_k(n, h, dev)
    k = torch.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    k1, k2 = 2 * math.pi / (hi_mm / 1000), 2 * math.pi / (lo_mm / 1000)
    band = ((k >= k1) & (k <= k2)).float()
    y = torch.fft.irfftn(torch.fft.rfftn(x) * band, s=n)
    return y / (y.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window"); ap.add_argument("out")
    ap.add_argument("--h_mm", type=float, default=2.5); ap.add_argument("--vel", default=None)
    ap.add_argument("--t0", type=float, default=None); ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--substeps", type=int, default=2); ap.add_argument("--lp_mm", type=float, default=16.0)
    ap.add_argument("--nudge_T", type=float, default=1.5, help="1/s"); ap.add_argument("--nudge_u", type=float, default=3.0)
    ap.add_argument("--vort", type=float, default=3.0); ap.add_argument("--noise_amp", type=float, default=1.0)
    ap.add_argument("--noise_mm", type=float, nargs=2, default=[8.0, 24.0]); ap.add_argument("--noise_tau", type=float, default=0.15)
    ap.add_argument("--sponge_m", type=float, default=0.04); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="source", choices=["source", "nudge"])
    ap.add_argument("--src_rate", type=float, default=12.0, help="1/s, in the shell around the speaker")
    ap.add_argument("--shell_m", type=float, default=0.02); ap.add_argument("--big_mm", type=float, default=30.0)
    ap.add_argument("--corr_rate", type=float, default=1.0, help="per s exponent of the multiplicative correction")
    ap.add_argument("--turb", type=float, default=0.08, help="m/s: kinematic curl-noise turbulence where the air is warm")
    ap.add_argument("--turb_mm", type=float, nargs=2, default=[20.0, 60.0]); ap.add_argument("--turb_tau", type=float, default=0.8)
    ap.add_argument("--box", type=float, nargs=6, default=None, help="x0 x1 y0 y1 z0 z1 (m); default: around the head")
    ap.add_argument("--save_every", type=int, default=1, help="write every n-th frame (2: 30 fps from 60)")
    ap.add_argument("--init_state", default=None, help="start from a saved state (npz from --save_state of the previous "
                    "window; resampled onto this grid), so consecutive windows make one continuous simulation")
    ap.add_argument("--save_state", default=None, help="write the final state (T, u, grid) to this npz")
    ap.add_argument("--save_u", type=int, default=0, help="also write the velocity that carries the heat (u + turbulence), "
                    "average-pooled by this factor, float16 (frames, 3, X, Y, Z) m/s, to u_detail.npy; 0 = off")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--max_frames", type=int, default=None)
    a = ap.parse_args()
    dev = a.device; h = a.h_mm / 1000
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(f"{V3}/{a.window}/full/s2/dT_volume.json"))
    tv = np.asarray(meta["times_s"]); axv = [np.asarray(x) for x in meta["axes_m"]]
    vol = np.load(f"{V3}/{a.window}/full/s2/dT_volume.npy", mmap_mode="r")
    lo_v = np.array([x[0] for x in axv]); hi_v = np.array([x[-1] for x in axv])
    wm = json.load(open(f"{WEB}/{a.window}/vol.json")); sil = np.load(f"{SIL}/{a.window}/sil.npy")
    nx8, ny8, nz8 = wm["nx"], wm["ny"], wm["nz"]; t8 = np.asarray(wm["t"])

    def hull8(tt):
        k = int(np.argmin(np.abs(t8 - tt)))
        p = np.unpackbits(sil[k], count=nx8 * ny8 * nz8).reshape(nz8, ny8, nx8).transpose(2, 1, 0)
        lab, nl = ndimage.label(p)
        if nl > 1:
            p = lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, nl + 1))))
        return p.astype(np.float32)
    i0 = int(np.argmin(np.abs(tv - (a.t0 if a.t0 is not None else tv[0]))))
    i1 = int(np.argmin(np.abs(tv - (a.t1 if a.t1 is not None else tv[-1])))) + 1
    if a.max_frames:
        i1 = min(i1, i0 + a.max_frames)
    # the box around the head (face to -z, up = -y)
    p8 = hull8(tv[(i0 + i1) // 2]) > 0.5
    ax8 = [np.linspace(lo_v[i], hi_v[i], p8.shape[i]) for i in range(3)]
    X8, Y8, Z8 = np.meshgrid(*ax8, indexing="ij")
    top = Y8[p8].min(); hm = p8 & (Y8 < top + 0.2); hx = X8[hm].mean(); my = top + 0.14
    ring = p8 & (np.abs(Y8 - my) < 0.02) & (np.abs(X8 - hx) < 0.08)
    mouth = np.array([hx, my, Z8[ring].min() - 0.01])
    if a.box:
        lo = np.array(a.box[0::2]); hi = np.array(a.box[1::2])
    else:
        lo = np.array([hx - 0.22, my - 0.50, mouth[2] - 0.30]); hi = np.array([hx + 0.22, my + 0.18, mouth[2] + 0.24])
    lo = np.maximum(lo, lo_v); hi = np.minimum(hi, hi_v)
    S = Sim(lo, hi, h, dev, a.lp_mm, a.sponge_m)
    S.big = a.big_mm / 1000
    N = int(np.prod(S.n))
    print(f"{a.window}: frames {i0}..{i1 - 1} ({tv[i0]:.2f}-{tv[i1 - 1]:.2f} s), mouth {mouth.round(3)}, box {S.lo.round(3)} "
          f"- {S.hi.round(3)} m, grid {S.n} = {N / 1e6:.1f} M cells at {a.h_mm} mm", flush=True)

    # sampling the v3 field and the hull onto the sim grid
    Gw = torch.stack(torch.meshgrid(*[torch.tensor(x, dtype=torch.float32, device=dev) for x in S.ax], indexing="ij"), -1)
    lo_t = torch.tensor(lo_v, dtype=torch.float32, device=dev); hi_t = torch.tensor(hi_v, dtype=torch.float32, device=dev)
    gv = (2 * (Gw - lo_t) / (hi_t - lo_t) - 1)[..., [2, 1, 0]][None]

    def v3_at(i):
        V = torch.as_tensor(np.asarray(vol[i]), device=dev).float()[None, None]
        return Fn.grid_sample(V, gv, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]

    def hull_at(tt):
        P = torch.tensor(hull8(tt), device=dev)[None, None]
        return Fn.grid_sample(P, gv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0] > 0.5

    # fitted velocity (bos_sl run on this window): explicit grid over the prep box, linear in time
    vel = None
    if a.vel:
        ck = torch.load(os.path.join(a.vel, "bos_field.pt"), map_location=dev, weights_only=False)
        prep = torch.load(os.path.join(a.vel, "prep.pt"), weights_only=False, mmap=True)
        vel = ck["state"]["vel"].float()                                  # (nt, 3, Xv, Yv, Zv)
        plo, phi = np.asarray(prep["lo"]), np.asarray(prep["hi"]); pt0, pt1 = float(prep["t0"]), float(prep["t1"])
        gvel = (2 * (Gw - torch.tensor(plo, dtype=torch.float32, device=dev)) /
                torch.tensor(phi - plo, dtype=torch.float32, device=dev) - 1)[..., [2, 1, 0]][None]
        print(f"  velocity from {a.vel}: {tuple(vel.shape)}, rms {float(vel.norm(dim=1).pow(2).mean().sqrt()):.3f} m/s", flush=True)

    def vel_at(tt):
        if vel is None:
            return None
        nt = vel.shape[0]; f = np.clip((tt - pt0) / (pt1 - pt0), 0, 1) * (nt - 1)
        k = min(int(f), nt - 2); w = f - k
        V = vel[k] * (1 - w) + vel[k + 1] * w
        return Fn.grid_sample(V[None], gvel, mode="bilinear", padding_mode="border", align_corners=True)[0]

    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    nz_a = band_noise(S.n, h, dev, *a.noise_mm, gen); nz_b = band_noise(S.n, h, dev, *a.noise_mm, gen)

    def curl_noise():
        A = [band_noise(S.n, h, dev, *a.turb_mm, gen) for _ in range(3)]

        def d(f, ax):
            return (f.roll(-1, ax) - f.roll(1, ax)) / (2 * h)
        c = torch.stack([d(A[2], 1) - d(A[1], 2), d(A[0], 2) - d(A[2], 0), d(A[1], 0) - d(A[0], 1)])
        return c / (c.norm(dim=0).pow(2).mean().sqrt() + 1e-9)
    tb_a, tb_b, turb_t = curl_noise(), curl_noise(), 0.0
    T0K = 293.15; g = 9.81
    fr_w = list(range(i0, i1, a.save_every))
    out = np.lib.format.open_memmap(os.path.join(a.out, "dT_detail.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(fr_w), *S.n))
    uout = None
    if a.save_u:
        nu = tuple(n_ // a.save_u for n_ in S.n)
        uout = np.lib.format.open_memmap(os.path.join(a.out, "u_detail.npy"), mode="w+", dtype=np.float16,
                                         shape=(i1 - i0, 3, *nu))
    Tc = v3_at(i0); S.T = Tc.clone()
    Uc = vel_at(tv[i0]); S.u = Uc.clone() if Uc is not None else torch.zeros(3, *S.n, device=dev)
    if a.init_state:                                                      # continue the previous window's simulation
        st = np.load(a.init_state)
        olo, oh, on = np.asarray(st["lo"]), float(st["h"]), np.asarray(st["n"])
        ohi = olo + on * oh
        G = torch.stack(torch.meshgrid(*[torch.tensor(x, dtype=torch.float32, device=dev) for x in S.ax], indexing="ij"), -1)
        gq = (2 * (G - torch.tensor(olo, dtype=torch.float32, device=dev)) / torch.tensor(ohi - olo, dtype=torch.float32, device=dev) - 1)
        gq = gq[..., [2, 1, 0]][None]                                       # align_corners=False: cell centres
        inside = ((gq.abs() <= 1).all(-1))[0]
        To = torch.as_tensor(st["T"], device=dev).float()[None, None]
        Uo = torch.as_tensor(st["u"], device=dev).float()[None]
        Ti = Fn.grid_sample(To, gq, align_corners=False, padding_mode="border")[0, 0]
        Ui = Fn.grid_sample(Uo, gq, align_corners=False, padding_mode="border")[0]
        S.T = torch.where(inside, Ti, S.T); S.u = torch.where(inside[None], Ui, S.u)
        print(f"  continued from {a.init_state} (t {float(st['t']):.3f} s; this window starts {tv[i0]:.3f} s; "
              f"{float(inside.float().mean()) * 100:.0f}% of the grid inside the old one)", flush=True)
    t_start = time.time(); dt_f = float(np.median(np.diff(tv)))
    noise_t = 0.0
    for n, i in enumerate(range(i0, i1)):
        Tc_next = v3_at(min(i + 1, len(tv) - 1)); solid = hull_at(tv[i])
        Tc_lp = S.lowpass(Tc); Tc_big = S.lowpass_big(Tc)
        hs = solid.float()[None, None]
        rr = max(1, int(round(a.shell_m / h)))
        shell = (Fn.max_pool3d(hs, 2 * rr + 1, 1, rr)[0, 0] > 0.5) & ~solid
        for j in range(a.substeps):
            dt = dt_f / a.substeps
            tt = tv[i] + j * dt
            # velocity
            S.u = S.advect(S.u, S.u, dt)
            S.u[1] -= dt * g * S.T / T0K                                     # buoyancy (up = -y)
            S.u += dt * S.vorticity_confinement(a.vort)
            Uc = vel_at(tt)
            if Uc is not None:
                S.u += dt * a.nudge_u * (Uc - torch.stack([S.lowpass(S.u[k]) for k in range(3)]))
                S.u = S.sponge * S.u + (1 - S.sponge) * Uc
            else:
                S.u = S.sponge * S.u
            S.u = S.u * (~solid)
            S.u = torch.stack([S.dealias(S.u[k]) for k in range(3)])
            S.project()
            # heat: carried by the flow plus kinematic turbulence where the reconstruction is warm
            turb_t += dt
            if turb_t > a.turb_tau:
                tb_a, tb_b, turb_t = tb_b, curl_noise(), 0.0
            wt = turb_t / a.turb_tau
            ut = ((1 - wt) * tb_a + wt * tb_b) / math.sqrt((1 - wt) ** 2 + wt ** 2)
            warmth = (Tc_lp / 2.0).clamp(0, 1)
            S.T = S.advect(S.T[None], S.u + a.turb * warmth * ut, dt)[0]
            noise_t += dt
            if noise_t > a.noise_tau:                                         # cross-fade to fresh noise
                nz_a, nz_b, noise_t = nz_b, band_noise(S.n, h, dev, *a.noise_mm, gen), 0.0
            wgt = noise_t / a.noise_tau
            nz = (1 - wgt) * nz_a + wgt * nz_b
            nz = nz / math.sqrt((1 - wgt) ** 2 + wgt ** 2)
            if a.mode == "nudge":
                dT = Tc_lp - S.lowpass(S.T)
                add = torch.where(dT > 0, dT * (1 + a.noise_amp * nz).clamp(min=0), dT)
                S.T = (S.T + dt * a.nudge_T * add).clamp(min=0)
            else:
                # sources: clumpy heat only in the shell around the speaker, where the reconstruction is warmer
                T_lp = S.lowpass(S.T)
                dT = (Tc_lp - T_lp).clamp(min=0)
                S.T = S.T + dt * a.src_rate * shell * dT * (1 + a.noise_amp * nz).clamp(min=0)
                # elsewhere: multiplicative large-scale correction (keeps the fine structure, follows the envelope)
                r = ((Tc_big + 0.05) / (S.lowpass_big(S.T) + 0.05)).clamp(1 / 3, 3)
                S.T = (S.T * r ** (a.corr_rate * dt)).clamp(min=0)
            S.T = S.dealias(S.T).clamp(min=0)                                 # removes grid-scale noise only
            S.T = torch.where(solid, Tc, S.T)
            S.T = S.sponge * S.T + (1 - S.sponge) * Tc
        if n % a.save_every == 0:
            out[n // a.save_every] = S.T.half().cpu().numpy()
        if uout is not None:                                                 # the last substep's heat-carrying velocity
            ue = S.u + a.turb * warmth * ut
            f_ = a.save_u
            ue = Fn.avg_pool3d(ue[None, :, :ue.shape[1] // f_ * f_, :ue.shape[2] // f_ * f_, :ue.shape[3] // f_ * f_], f_)[0]
            uout[n] = ue.half().cpu().numpy()
        Tc = Tc_next
        if n % 20 == 0:
            el = time.time() - t_start
            um = float(S.u.norm(dim=0).max())
            print(f"  frame {n + 1}/{i1 - i0} t={tv[i]:.2f}: dT max {float(S.T.max()):.1f} K mean {float(S.T.mean()):.3f} "
                  f"(v3 {float(Tc.mean()):.3f}); |u| max {um:.2f} m/s; {el / (n + 1):.2f} s/frame", flush=True)
    out.flush()
    if a.save_state:
        np.savez(a.save_state, T=S.T.half().cpu().numpy(), u=S.u.half().cpu().numpy(), lo=S.lo, h=h, n=np.array(S.n),
                 t=tv[i1 - 1] + dt_f)
    if uout is not None:
        uout.flush()
    json.dump(dict(window=a.window, kind="SIMULATED DETAIL (large scales locked to v3; filaments simulated)",
                   times_s=tv[fr_w].tolist(), axes_m=[x.tolist() for x in S.ax], vox_mm=a.h_mm, lo=S.lo.tolist(),
                   hi=S.hi.tolist(), layout="(time, x, y, z) float16, K above ambient", mouth=mouth.tolist(),
                   u_layout=(f"u_detail.npy: (time, 3, x, y, z) float16 m/s, the heat-carrying velocity (flow + warm-air "
                             f"turbulence), average-pooled by {a.save_u} (cell centres at lo + h * {a.save_u} * (i + 0.5) - h / 2)")
                   if a.save_u else None,
                   args=vars(a), method=__doc__), open(os.path.join(a.out, "dT_detail.json"), "w"), indent=1)
    print(f"wrote {a.out}/dT_detail.npy in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
