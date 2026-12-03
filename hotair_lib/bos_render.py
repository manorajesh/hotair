"""Outputs of a BOS field run: dT volume, slices, orbit, seen-vs-predicted per camera, residual maps, metrics.

Videos are written twice from the same frames: a ProRes 422 HQ master (.mov) and an H.264 viewing copy (.mp4).
"""
import json
import math
import os
import subprocess
import time

import cv2
import numpy as np

from .bos_field import Data, Rig, export_volume, load, predict_frame, settings

FFMPEG = "ffmpeg"


class VideoOut:
    """Raw BGR frames -> ProRes 422 HQ master + H.264 high-quality viewing copy."""

    def __init__(self, path_noext, w, h, fps):
        w2, h2 = w + (w % 2), h + (h % 2)
        self.w, self.h, self.pad = w, h, (w2 != w or h2 != h)
        self.p = subprocess.Popen(
            [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}", "-r", f"{fps:.6f}", "-i", "-",
             "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0", path_noext + ".mov",
             "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             path_noext + ".mp4"], stdin=subprocess.PIPE)
        self.w2, self.h2 = w2, h2

    def write(self, img):
        if self.pad:
            img = cv2.copyMakeBorder(img, 0, self.h2 - img.shape[0], 0, self.w2 - img.shape[1], cv2.BORDER_CONSTANT)
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def _lut(name):
    import matplotlib
    cm = matplotlib.colormaps[name]
    return (cm(np.linspace(0, 1, 256))[:, :3][:, ::-1] * 255).astype(np.uint8)   # BGR


LUT_HEAT, LUT_DIV = _lut("inferno"), _lut("RdBu_r")


def colorize(a, lim, lut, signed=False):
    x = (a / lim + 1) / 2 if signed else a / lim
    return lut[np.clip(x * 255, 0, 255).astype(np.uint8)]


def label(img, text, org=(10, 28), scale=0.7):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def colorbar(h, lim, lut, unit, signed=False, w=70):
    bar = np.zeros((h, w, 3), np.uint8)
    ramp = np.linspace(1, -1 if signed else 0, h - 40)
    bar[20:h - 20, 8:26] = colorize(ramp[:, None] * lim, lim, lut, signed)[:, :, :] if True else 0
    for frac in ([1, 0.5, 0, -0.5, -1] if signed else [1, 0.5, 0]):
        y = int(20 + (1 - (frac + (1 if signed else 0)) / (2 if signed else 1)) * (h - 41))
        cv2.putText(bar, f"{frac * lim:.3g}", (28, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, unit, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


# ---------------------------------------------------------------- volume rendering
def look_at(eye, target, up=(0, -1, 0)):
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(np.array(up, float), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])          # world -> camera rotation


def render_volume(vol_t, lo, hi, eye, target, W, H, fov_deg, lim, ns=320, device="cuda:0", density=6.0):
    """Emission-absorption render of one dT volume (X, Y, Z numpy or torch) -> BGR uint8."""
    import torch
    import torch.nn.functional as Fn
    v = torch.as_tensor(vol_t, device=device).float().permute(2, 1, 0)[None, None]   # (1,1,Z,Y,X)
    R = look_at(np.asarray(eye, float), np.asarray(target, float))
    f = 0.5 * W / math.tan(math.radians(fov_deg) / 2)
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    dc = torch.stack([(xs - W / 2 + 0.5) / f, (ys - H / 2 + 0.5) / f, torch.ones_like(xs, dtype=torch.float32)], -1).view(-1, 3)
    Rt = torch.tensor(R, dtype=torch.float32, device=device)
    d = dc @ Rt
    d = d / d.norm(dim=-1, keepdim=True)
    o = torch.tensor(eye, dtype=torch.float32, device=device).expand_as(d)
    lo_t, hi_t = torch.tensor(lo, dtype=torch.float32, device=device), torch.tensor(hi, dtype=torch.float32, device=device)
    inv = 1 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1, t2 = (lo_t - o) * inv, (hi_t - o) * inv
    tn = torch.minimum(t1, t2).amax(-1).clamp(min=0)
    tf = torch.maximum(torch.maximum(t1, t2).amin(-1), tn)
    lut = torch.tensor(LUT_HEAT[:, ::-1].copy(), dtype=torch.float32, device=device) / 255   # RGB
    acc = torch.zeros(len(d), 3, device=device)
    trans = torch.ones(len(d), device=device)
    dt = (tf - tn) / ns
    diag = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    for i in range(ns):
        p = o + d * (tn + (i + 0.5) * dt)[:, None]
        g = ((p - lo_t) / (hi_t - lo_t) * 2 - 1).view(1, -1, 1, 1, 3)
        val = Fn.grid_sample(v, g, align_corners=True, padding_mode="zeros").view(-1)
        x = (val / lim).clamp(0, 1)
        alpha = 1 - torch.exp(-density * x * dt / diag * 4)
        col = lut[(x * 255).long()]
        acc += (trans * alpha)[:, None] * col
        trans = trans * (1 - alpha)
    bg = torch.tensor([0.06, 0.06, 0.08], device=device)
    img = acc + trans[:, None] * bg
    img = (img.clamp(0, 1) * 255).byte().view(H, W, 3).cpu().numpy()[:, :, ::-1].copy()
    # box wireframe
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pc = (R @ (corners - np.asarray(eye)).T).T
    uv = np.c_[pc[:, 0] / pc[:, 2] * f + W / 2 - 0.5, pc[:, 1] / pc[:, 2] * f + H / 2 - 0.5]
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count("1") == 1:
                cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), (90, 90, 90), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- main
def render_all(outdir, cfg=None, log=print, device="cuda:0"):
    import torch
    s = settings(cfg)
    rc = dict(export_vox_mm=2.0, check_every=1, check_ns=192, orbit_size=[1280, 720], orbit_ns=320, orbit_loops=1,
              fps=None, videos=True)
    rc.update((cfg or {}).get("render", {}))
    prep = torch.load(os.path.join(outdir, "prep.pt"), weights_only=False, mmap=True)
    model, ck = load(outdir, prep, device)
    rig = Rig(prep, device)
    data = Data(prep, rig, device)
    s = ck["settings"]
    h = s["fd_mm"] / 1000
    t_start = time.time()
    # -- times: the fastest camera's frames
    cf = max(data.cams, key=lambda c: c["T"])
    times = np.asarray(prep["cams"][cf["name"]]["t"], np.float64)
    fps = rc["fps"] or 1.0 / float(np.median(np.diff(times)))
    log(f"RENDER {outdir}: {len(times)} frames at {fps:.3f} fps ({cf['name']}'s frame times)")
    # -- volume
    vol, ax = export_volume(model, rig, prep, times, rc["export_vox_mm"])
    np.save(os.path.join(outdir, "dT_volume.npy"), vol)
    json.dump(dict(axes_m=[a.tolist() for a in ax], times_s=times.tolist(), units="kelvin above ambient",
                   layout="(time, x, y, z) float16; world frame of calib/cameras.json; y as in that frame",
                   vox_mm=rc["export_vox_mm"]), open(os.path.join(outdir, "dT_volume.json"), "w"))
    v32 = vol.astype(np.float32)
    lim = max(float(np.percentile(v32[v32 > 0.01], 99.7)) if (v32 > 0.01).any() else 1.0, 0.05)
    log(f"  dT volume {vol.shape} ({rc['export_vox_mm']} mm): max {v32.max():.2f} K, 99.7th pct of warm voxels {lim:.2f} K, "
        f"heat integral mean {v32.sum((1, 2, 3)).mean() * (rc['export_vox_mm'] / 1000) ** 3 * 1e6:.1f} K.cm^3")
    # -- occupancy (where dT can be non-zero at any time, dilated ~1 cm): rays only sample there
    vm = torch.tensor(v32.max(0), device=device)
    occ = (vm > max(0.02, 0.01 * float(vm.max()))).float()[None, None]
    r = max(1, int(round(10 / rc["export_vox_mm"])))
    occ = torch.nn.functional.max_pool3d(occ, 2 * r + 1, 1, r).permute(0, 1, 4, 3, 2).contiguous()   # (1,1,Z,Y,X)
    log(f"  occupied: {float(occ.mean()) * 100:.1f}% of the box (rays sample only there for the checks)")
    # -- seen vs predicted per camera
    metrics = {}
    preds = {}
    for c in data.cams:
        idx = list(range(0, c["T"], rc["check_every"]))
        tc = time.time()
        P = np.stack([predict_frame(model, rig, c, i, ns=rc["check_ns"], h=h, occ=occ).cpu().numpy() for i in idx])
        log(f"  {c['name']}: predicted {len(idx)} frames of {c['W']}x{c['H']} bins in {time.time() - tc:.0f} s")
        nper = ck.get("nper", 0)
        names = ck.get("nuisance_names") or [cc["name"] for cc in data.cams]
        held_out = c["name"] not in names
        if nper and not held_out:
            nu = ck["nuisance"][names.index(c["name"])].cpu().numpy()[idx]
            un = (c["u"].cpu().numpy() - c["u"].cpu().numpy().mean()) / (c["u"].cpu().numpy().std() + 1e-6)
            vn = (c["v"].cpu().numpy() - c["v"].cpu().numpy().mean()) / (c["v"].cpu().numpy().std() + 1e-6)
            nu_img = nu[:, None, None, 0:2] + (nu[:, None, None, 2:4] * un[None, None, :, None] + nu[:, None, None, 4:6] * vn[None, :, None, None] if nper == 6 else 0)
        else:
            nu_img = 0
        M = c["D"][idx].float().cpu().numpy()
        Wt = c["Wt"][idx].float().cpu().numpy()
        sel = Wt > 0.5
        extra = {}
        if held_out:
            # leave-one-camera-out: the field never saw this camera. Its per-frame affine shake term (6 numbers per
            # frame vs ~50k bins) is alignment, not air, so fit it by least squares to (measured - predicted); report
            # the scores both with and without it.
            un = (c["u"].cpu().numpy() - c["u"].cpu().numpy().mean()) / (c["u"].cpu().numpy().std() + 1e-6)
            vn = (c["v"].cpu().numpy() - c["v"].cpu().numpy().mean()) / (c["v"].cpu().numpy().std() + 1e-6)
            UU, VV = np.meshgrid(un, vn)
            nu_img = np.zeros_like(P)
            for j in range(len(idx)):
                m = sel[j]
                if m.sum() < 50:
                    continue
                A = np.stack([np.ones(m.sum()), UU[m], VV[m]], 1)
                for comp in (0, 1):
                    coef, *_ = np.linalg.lstsq(A, (M[j, ..., comp] - P[j, ..., comp])[m], rcond=None)
                    nu_img[j, ..., comp] = coef[0] + coef[1] * UU + coef[2] * VV
            a0, b0 = P[sel].ravel(), M[sel].ravel()
            mag0 = np.linalg.norm(P, axis=-1)
            st0 = sel & (mag0 > np.percentile(mag0[sel], 99))
            extra = dict(held_out=True, corr_no_affine=float(np.corrcoef(a0, b0)[0, 1]),
                         corr_strongest_1pct_no_affine=float(np.corrcoef(P[st0].ravel(), M[st0].ravel())[0, 1]),
                         slope_no_affine=float((a0 * b0).sum() / max((a0 * a0).sum(), 1e-12)))
        Pn = P + nu_img
        a, b = Pn[sel].ravel(), M[sel].ravel()
        corr = float(np.corrcoef(a, b)[0, 1])
        slope = float((a * b).sum() / max((a * a).sum(), 1e-12))
        # on the strongest predicted signal only
        mag = np.linalg.norm(P, axis=-1)
        strong = sel & (mag > np.percentile(mag[sel], 99))
        corr_s = float(np.corrcoef(Pn[strong].ravel(), M[strong].ravel())[0, 1]) if strong.sum() > 10 else float("nan")
        res = (M - Pn) / c["sigma"]
        chi = float(np.sqrt((res[sel] ** 2).mean()))
        metrics[c["name"]] = dict(corr=corr, corr_strongest_1pct=corr_s, slope_measured_on_predicted=slope,
                                  residual_rms_sigma=chi, sigma_px=c["sigma"], frames_checked=len(idx), **extra)
        log(f"  {c['name']}{' (HELD OUT)' if held_out else ''}: seen vs predicted corr {corr:.3f} (all), {corr_s:.3f} "
            f"(strongest 1%), slope {slope:.2f}, residual RMS {chi:.2f} sigma"
            + (f"; without the affine term: corr {extra['corr_no_affine']:.3f}, {extra['corr_strongest_1pct_no_affine']:.3f}, "
               f"slope {extra['slope_no_affine']:.2f}" if held_out else ""))
        preds[c["name"]] = (idx, P, M, Wt, res)
        # residual maps (time RMS, standardised) and predicted-signal RMS
        rr = np.sqrt(np.nanmean(np.where(sel[..., None], res, np.nan) ** 2, axis=(0, 3)))
        sg = np.sqrt((P ** 2).sum(-1).mean(0)) / c["sigma"]
        mm = np.sqrt((np.where(sel[..., None], M, 0) ** 2).sum(-1).mean(0)) / c["sigma"]
        tiles = [label(cv2.resize(colorize(mm, 3, LUT_HEAT), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) if mm.shape[1] < 600 else colorize(mm, 3, LUT_HEAT), "measured |D| RMS / sigma"),
                 label(cv2.resize(colorize(sg, 3, LUT_HEAT), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) if sg.shape[1] < 600 else colorize(sg, 3, LUT_HEAT), "predicted |D| RMS / sigma"),
                 label(cv2.resize(colorize(np.nan_to_num(rr), 3, LUT_HEAT), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) if rr.shape[1] < 600 else colorize(np.nan_to_num(rr), 3, LUT_HEAT), "residual RMS / sigma (1 = noise)")]
        cv2.imwrite(os.path.join(outdir, f"residual_map_{c['name']}.png"), np.hstack(tiles + [colorbar(tiles[0].shape[0], 3, LUT_HEAT, "x sigma")]))
    json.dump(metrics, open(os.path.join(outdir, "metrics.json"), "w"), indent=1)
    if not rc["videos"]:
        return metrics
    # -- seen vs predicted videos: rows dx, dy; columns measured, predicted, residual
    for k, (idx, P, M, Wt, res) in preds.items():
        c = next(c for c in data.cams if c["name"] == k)
        lim_d = max(float(np.percentile(np.abs(P), 99.9)), 2 * c["sigma"])
        H, W = P.shape[1:3]
        sc = max(1, int(round(640 / W)))
        cam_fps = 1.0 / float(np.median(np.diff(np.asarray(prep["cams"][k]["t"])))) / rc["check_every"]
        vo = None
        for j in range(len(idx)):
            rows = []
            for comp, name in ((0, "dx"), (1, "dy")):
                m = np.where(Wt[j] > 0.5, M[j, ..., comp], 0)
                tiles = [colorize(m, lim_d, LUT_DIV, True), colorize(P[j, ..., comp], lim_d, LUT_DIV, True),
                         colorize(np.where(Wt[j] > 0.5, res[j, ..., comp] * c["sigma"], 0), lim_d, LUT_DIV, True)]
                tiles = [cv2.resize(t, (W * sc, H * sc), interpolation=cv2.INTER_NEAREST) for t in tiles]
                for t, lab in zip(tiles, ("measured", "predicted", "residual")):
                    label(t, f"{k} {name} {lab}")
                rows.append(np.hstack(tiles))
            frame = np.vstack(rows)
            frame = np.hstack([frame, colorbar(frame.shape[0], lim_d, LUT_DIV, "px", True)])
            label(frame, f"t = {float(prep['cams'][k]['t'][idx[j]]):.3f} s", (10, frame.shape[0] - 12))
            if vo is None:
                vo = VideoOut(os.path.join(outdir, f"check_seen_vs_predicted_{k}"), frame.shape[1], frame.shape[0], cam_fps)
            vo.write(frame)
            if j == len(idx) // 2:
                cv2.imwrite(os.path.join(outdir, f"check_seen_vs_predicted_{k}.png"), frame)
        vo.close()
    # -- slices through the hottest point (time-averaged)
    mean_v = v32.mean(0)
    ix, iy, iz = np.unravel_index(np.argmax(mean_v), mean_v.shape)
    sc = 3
    vo = None
    for ti in range(len(times)):
        a = colorize(v32[ti][:, :, iz].T, lim, LUT_HEAT)     # xy (y down)
        b = colorize(v32[ti][:, iy, :].T, lim, LUT_HEAT)     # xz (z down the image)
        cc = colorize(v32[ti][ix, :, :], lim, LUT_HEAT)      # yz: rows y, cols z
        tiles = [cv2.resize(x, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR) for x in (a, b, cc)]
        label(tiles[0], f"x-y at z = {ax[2][iz]:+.3f} m")
        label(tiles[1], f"x-z at y = {ax[1][iy]:+.3f} m")
        label(tiles[2], f"z-y at x = {ax[0][ix]:+.3f} m")
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
        frame = np.hstack(tiles + [colorbar(hmax, lim, LUT_HEAT, "K")])
        label(frame, f"dT (K)  t = {times[ti]:.3f} s", (10, hmax - 12))
        if vo is None:
            vo = VideoOut(os.path.join(outdir, "slices"), frame.shape[1], frame.shape[0], fps)
        vo.write(frame)
        if ti == len(times) // 2:
            cv2.imwrite(os.path.join(outdir, "slices.png"), frame)
    vo.close()
    # -- orbit (volume rendering of dT, one turn over the window)
    lo, hi = np.asarray(prep["lo"]), np.asarray(prep["hi"])
    cen = (lo + hi) / 2
    rad = 2.6 * float(np.linalg.norm(hi - lo)) / 2
    W, H = rc["orbit_size"]
    vo = VideoOut(os.path.join(outdir, "orbit"), W, H, fps)
    stills = []
    for ti in range(len(times)):
        ang = 2 * math.pi * rc["orbit_loops"] * ti / len(times)
        eye = cen + rad * np.array([math.sin(ang), -0.25, -math.cos(ang)])
        img = render_volume(vol[ti], lo, hi, eye, cen, W, H, 40, lim, ns=rc["orbit_ns"], device=device)
        label(img, f"dT  t = {times[ti]:.3f} s   max {v32[ti].max():.2f} K", (12, 30))
        img = np.hstack([img[:, :W - 70], colorbar(H, lim, LUT_HEAT, "K")])
        vo.write(img)
        if ti % max(1, len(times) // 4) == 0:
            stills.append(cv2.resize(img, (W // 2, H // 2)))
    vo.close()
    cv2.imwrite(os.path.join(outdir, "orbit_stills.png"), np.vstack([np.hstack(stills[i:i + 2]) for i in range(0, len(stills) - 1, 2)]))
    log(f"  wrote dT_volume.npy/.json, metrics.json, residual_map_*.png, check_seen_vs_predicted_*.mov/.mp4, slices.mov/.mp4, "
        f"orbit.mov/.mp4 in {time.time() - t_start:.0f} s")
    return metrics
