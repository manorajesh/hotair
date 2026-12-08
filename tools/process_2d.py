"""Process video, stages 1-2 (CPU): the three synced phone views, raw and as schlieren (BOS), in matching crops.

For each output time (30 fps over [t0, t1], reference clock) and camera L, C, R:
  raw   the camera's frame nearest in reference time (decoded from the raw clip with the sync offset), cropped; only the
        dot board is shown (outside it fades to black: nothing is measured there, and it keeps stray text out)
  bos   the same crop of the BOS displacement |(dx, dy)| (moving average over `avg` frames, minus the static median,
        in units of the camera's noise as bos2d_video.py), in the brochure's pastel peach, the speaker a dim silhouette
Crop: portrait 640:1080 around each camera's projection of the speaker's mean mouth position (fixed over the clip).
Out: OUT/raw.mp4 and OUT/bos.mp4 (1920x1080, L | C | R, no text), OUT/process_2d.json.

usage: process_2d.py OUT [--pkg PKG] [--window long22] [--t0 330.6 --t1 335.0]
"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hotair_lib.package import Package

PKG = "/home/bogo/hotair_work/runs/long/pkg"        # take-flow (v2): compact, read frame by frame
RAW = "/home/bogo/hotair_work/raw"
V2D = "/home/bogo/hotair_work/runs/present/video2d"
TRACK = "/home/bogo/hotair_work/runs/long/mouth_track.json"
FRONT = np.array((1.0, 0.66, 0.56), np.float32)
PW, PH = 640, 1080


def tinted(x, tint=FRONT):
    P = np.stack([np.zeros(3, np.float32), 0.5 * tint, tint, 0.75 * tint + 0.25, 0.5 * tint + 0.5])
    X = np.array([0.0, 0.15, 0.5, 0.8, 1.0], np.float32)
    x = np.clip(x, 0, 1).astype(np.float32)
    return np.stack([np.interp(x, X, P[:, c]) for c in range(3)], -1)


def grab(clips, off, cam, t_ref):
    """Raw RGB frames of `cam` covering reference times t_ref (sorted): {nearest frame time: image}."""
    cl = sorted([c for c in clips if c["camera"] == cam and c["recording"] == "takes"], key=lambda c: c["start_on_camera_timeline_s"])
    tc0, tc1 = t_ref[0] + off - 0.1, t_ref[-1] + off + 0.1
    F, T = [], []
    for j, c in enumerate(cl):
        s0 = c["start_on_camera_timeline_s"]; s1 = cl[j + 1]["start_on_camera_timeline_s"] if j + 1 < len(cl) else 1e9
        a0, a1 = max(tc0, s0), min(tc1, s1)
        if a1 <= a0:
            continue
        fps = eval(c["fps"]); k0 = int(np.ceil((a0 - s0) * fps - 1e-6)); n = int((a1 - s0) * fps) - k0 + 1
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{k0 / fps:.6f}", "-i", os.path.join(RAW, c["filename"]), "-frames:v", str(n),
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        b = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL).stdout
        fr = np.frombuffer(b, np.uint8); fr = fr[: len(fr) // (3840 * 2160 * 3) * 3840 * 2160 * 3].reshape(-1, 2160, 3840, 3)
        F.append(fr); T.append(s0 + (k0 + np.arange(len(fr))) / fps - off)
    return np.concatenate(F), np.concatenate(T)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--pkg", default=PKG)
    ap.add_argument("--window", default="long22"); ap.add_argument("--t0", type=float, default=330.6)
    ap.add_argument("--t1", type=float, default=335.0); ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--height_m", type=float, default=1.05, help="height of the crop at the mouth's depth (m)")
    ap.add_argument("--dim_sil", type=float, default=0.07)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    J = lambda p: json.load(open(os.path.join(a.pkg, p)))
    cams, offs, clips = J("calib/cameras.json")["cameras"], J("sync/offsets.json")["takes"], J("raw_clips.json")["clips"]
    tr = json.load(open(TRACK)); tt = np.asarray(tr["t"]); M = np.asarray(tr["mouth"])
    sel = (tt >= a.t0) & (tt <= a.t1); mouth = M[sel].mean(0)
    times = np.arange(a.t0, a.t1, 1 / a.fps)
    P = Package(a.pkg)
    panels_raw, panels_bos, meta = {}, {}, {}
    for cam in ("L", "C", "R"):
        c = cams[cam]; R, t = np.array(c["R"]), np.array(c["t"])
        q = R @ mouth + t; u = c["fx"] * q[0] / q[2] + c["cx"]; v = c["fy"] * q[1] / q[2] + c["cy"]
        h = int(min(2160, c["fy"] * a.height_m / q[2])); w = int(h * PW / PH)
        x0 = int(np.clip(u - 0.42 * w, 0, 3840 - w)); y0 = int(np.clip(v - 0.40 * h, 0, 2160 - h))   # mouth a bit right of centre, upper half
        m2 = json.load(open(f"{V2D}/hero3/hero3_{cam}.json"))              # display settings of the 2D BOS videos
        avg, blur, lo, hi = m2["avg"], m2["blur_px"], m2["lo_sigma"], m2["hi_sigma"]
        F = P.flow(a.window, cams=[cam])[cam]
        sx = F.scale_xy[0]                                              # flow px -> native px
        print(cam, f"crop x{x0} y{y0} {w}x{h}; flow {F.W}x{F.H} (x{sx:.2f}), {len(F.t)} frames", flush=True)
        # static median of the field (room / board refraction) over the clip, and the board region
        idx_all = [i for i in range(len(F.t)) if F.usable[i] and a.t0 - 0.5 <= F.t[i] <= a.t1 + 0.5]
        S = []; anyv = np.zeros((F.H, F.W), bool)
        for i in idx_all[::6]:
            dx, dy, _, val = F.frame(i); S.append(np.stack([dx, dy])); anyv |= val
        med = np.median(np.stack(S), 0)
        # noise of the blurred field, from the clip itself (median |d| of median-subtracted frames ~ 1.18 sigma)
        nb = []
        for i in idx_all[::15][:12]:
            dx, dy, _, val = F.frame(i)
            mx = cv2.GaussianBlur(dx - med[0], (0, 0), blur / sx); my = cv2.GaussianBlur(dy - med[1], (0, 0), blur / sx)
            nb.append(np.median(np.hypot(mx, my)[val]))
        noise_b = float(np.median(nb)) / 1.18
        board_u8 = np.zeros((F.H, F.W), np.uint8)
        cv2.fillPoly(board_u8, [cv2.convexHull(cv2.findNonZero(anyv.astype(np.uint8)))], 1)
        board = board_u8 > 0
        # raw panels show only the board (where BOS measures); outside it fades to black (soft edge, 25 native px)
        inner = cv2.erode(board_u8, np.ones((int(90 / sx) | 1, int(90 / sx) | 1), np.uint8))   # off the board's printed edge labels
        bmask = cv2.resize(cv2.GaussianBlur(inner.astype(np.float32), (0, 0), 25 / sx), (3840, 2160))[y0:y0 + h, x0:x0 + w]
        bmask = cv2.resize(bmask, (PW, PH), interpolation=cv2.INTER_AREA)[..., None]
        raw, traw = grab(clips, offs[cam]["offset_s"], cam, times)
        R_, B_ = [], []
        for tq in times:
            # raw
            fr = raw[int(np.argmin(np.abs(traw - tq)))][y0:y0 + h, x0:x0 + w]
            R_.append((cv2.resize(fr, (PW, PH), interpolation=cv2.INTER_AREA) * bmask).astype(np.uint8))
            # bos: moving average of `avg` usable frames around tq (never across a damaged frame)
            i = int(np.argmin(np.abs(F.t - tq))); half = avg // 2
            idx = [j for j in range(i - half, i + half + 1) if 0 <= j < len(F.t)]
            if not all(F.usable[j] for j in idx):
                B_.append(np.zeros((PH, PW, 3), np.uint8)); continue
            fr_ = [F.frame(j) for j in idx]
            dx = np.mean([f[0] for f in fr_], 0) - med[0]; dy = np.mean([f[1] for f in fr_], 0) - med[1]
            valid = np.all([f[3] for f in fr_], 0)
            wv = valid.astype(np.float32); den = cv2.GaussianBlur(wv, (0, 0), blur / sx)
            mx = cv2.GaussianBlur(dx * wv, (0, 0), blur / sx) / np.maximum(den, 1e-3)
            my = cv2.GaussianBlur(dy * wv, (0, 0), blur / sx) / np.maximum(den, 1e-3)
            x = np.clip((np.hypot(mx, my) / noise_b - lo) / (hi - lo), 0, 1) * valid
            glow = tinted(x ** 0.7) * (x ** 0.6)[..., None]
            img = glow + 0.35 * cv2.GaussianBlur(glow, (0, 0), 6 / sx)
            sil = cv2.GaussianBlur((board & ~valid).astype(np.float32), (0, 0), 4 / sx)
            img = img + (a.dim_sil * sil)[..., None]
            img = (np.clip(1 - np.exp(-1.8 * img), 0, 1) * 255).astype(np.uint8)
            # crop in flow pixels, then to the panel
            fx0, fy0, fw, fh = int(x0 / sx), int(y0 / sx), int(w / sx), int(h / sx)
            B_.append(cv2.resize(img[fy0:fy0 + fh, fx0:fx0 + fw], (PW, PH), interpolation=cv2.INTER_AREA))
        panels_raw[cam], panels_bos[cam] = R_, B_
        meta[cam] = dict(crop=[x0, y0, w, h], mouth_px=[float(u), float(v)], depth_m=float(q[2]), noise_blurred_px=noise_b)
        print(cam, f"noise (blurred) {noise_b:.4f} px", flush=True)
        del raw
    for name, Pn in (("raw", panels_raw), ("bos", panels_bos)):
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * PW}x{PH}", "-r", f"{a.fps}",
                               "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p",
                               f"{a.out}/{name}.mp4"], stdin=subprocess.PIPE)
        for k in range(len(times)):
            ff.stdin.write(np.hstack([Pn[c][k] for c in ("L", "C", "R")]).tobytes())
        ff.stdin.close(); ff.wait()
    json.dump(dict(t0=a.t0, t1=a.t1, fps=a.fps, frames=len(times), mouth=mouth.tolist(), cams=meta, window=a.window,
                   note=__doc__), open(f"{a.out}/process_2d.json", "w"), indent=1)
    print("wrote", f"{a.out}/raw.mp4", f"{a.out}/bos.mp4", len(times), "frames")


if __name__ == "__main__":
    main()
