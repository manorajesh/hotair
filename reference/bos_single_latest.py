#!/usr/bin/env python3
"""
Hot Air: single-camera BOS (background-oriented schlieren) for speech and breath.

Turns a video of someone speaking in front of a printed dot background into a video of the air.

  python bos_single.py MVI_1671.MP4 --ref 2 6
  python bos_single.py MVI_1671.MP4 --ref 2 6 --start 8 --end 40 --width 1920

--ref A B     seconds where the background is empty and the light is steady (needed)
--start/--end part of the clip to process (default: after the reference to the end)
--width       processing width; 1920 is a good balance for 4K footage (default 1920)
--gain        shift in pixels that maps to full black/white (default: automatic from the noise)
--smooth      frames averaged together (default 3)

Outputs, next to the video:
  <name>_side.mp4      camera | air, side by side
  <name>_air.mp4       air only (grey: light/dark = air bending light; people are black)
  <name>_heat.mp4      strength of the bending, in colour
  <name>_stills.png    the six strongest moments
  <name>_activity.csv  per-frame strength, to find the best moments

What it does per frame: brightness-matches the frame to the reference, measures how far every dot moved
(DIS optical flow), removes camera shake (whole-frame drift and the row-by-row wobble a rolling shutter
turns vibration into), masks anything dark in front of the background (people, hands), and averages a
few frames to calm sensor and compression noise.

Needs: pip install opencv-python numpy   and ffmpeg on your PATH.
"""
import argparse
import collections
import json
import os
import subprocess
import sys

import cv2
import numpy as np


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    n, d = s["avg_frame_rate"].split("/")
    return s["width"], s["height"], float(n) / float(d), float(j["format"]["duration"])


def _frames_one(path, start, dur, W, H):
    hw = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []
    p = subprocess.Popen(["ffmpeg", "-v", "error"] + hw + ["-ss", f"{max(start, 0):.3f}", "-i", path, "-t", f"{dur:.3f}",
                          "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = W * H
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W)
    p.wait()


PARTS = []      # [(path, start_on_timeline, duration)] filled in main()


def frames(_path, start, dur, W, H):
    """Frames from `start` for `dur` seconds on the joined timeline of all input pieces."""
    end = start + dur
    for path, t0, d in PARTS:
        a, b = max(start, t0), min(end, t0 + d)
        if b > a + 1e-6:
            yield from _frames_one(path, a - t0, b - a, W, H)


class Writer:
    def __init__(self, path, w, h, fps):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                   "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                                   "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def remove_shake(a, valid):
    """Subtract each row's and column's median shift (over background pixels only)."""
    m = np.where(valid, a, np.nan)
    with np.errstate(all="ignore"):
        r = np.nanmedian(m, axis=1, keepdims=True)
    a = a - np.nan_to_num(r)
    m = np.where(valid, a, np.nan)
    with np.errstate(all="ignore"):
        c = np.nanmedian(m, axis=0, keepdims=True)
    return a - np.nan_to_num(c)


def label(img, text):
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="+", help="one clip, or several pieces of one take in order")
    ap.add_argument("--ref", nargs=2, type=float, required=True)
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--gain", type=float)
    ap.add_argument("--smooth", type=int, default=3)
    a = ap.parse_args()

    t = 0.0
    for v in a.video:
        w0, h0, fps, d = probe(v)
        PARTS.append((v, t, d))
        t += d
    dur = t
    a.video = a.video[0]
    W = a.width
    H = int(round(h0 * W / w0 / 2) * 2)
    OW, OH = 960, int(round(h0 * 960 / w0 / 2) * 2)
    start = a.start if a.start is not None else a.ref[1]
    end = min(a.end if a.end is not None else dur, dur)
    base = os.path.splitext(a.video)[0].rstrip("_0123456789") or "bos"

    nref = int((a.ref[1] - a.ref[0]) * fps)
    step = max(1, nref // 40)                       # ~40 frames spread over the reference stretch is plenty
    ref = np.median(np.stack([f.astype(np.float32) for i, f in enumerate(frames(a.video, a.ref[0], a.ref[1] - a.ref[0], W, H))
                              if i % step == 0]), 0)
    ref8 = np.clip(ref, 0, 255).astype(np.uint8)
    msig = 8 * W / 1920
    refb = cv2.GaussianBlur(ref, (0, 0), msig)          # masks are judged on blurred images, so the dots don't count
    hp = ref - cv2.GaussianBlur(ref, (0, 0), 3 * W / 1920)
    tex = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), msig))
    lit = (refb > 0.25 * np.percentile(refb, 99)) & (tex > 0.35 * np.percentile(tex, 95))   # textured background only
    lit &= cv2.dilate((ref > 235).astype(np.uint8), np.ones((31, 31), np.uint8)) == 0        # not lamps or glare
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    sig = 2.5 * W / 1920

    def measure(f):
        g = f.astype(np.float32)
        valid = lit & (cv2.GaussianBlur(g, (0, 0), msig) > 0.6 * refb)
        k = ref[valid].mean() / max(g[valid].mean(), 1) if valid.any() else 1.0
        fl = dis.calc(ref8, np.clip(g * k, 0, 255).astype(np.uint8), None)
        dx = cv2.GaussianBlur(fl[..., 0], (0, 0), sig)
        dy = cv2.GaussianBlur(fl[..., 1], (0, 0), sig)
        edge = max(9, int(round(21 * W / 1920)))
        v = cv2.erode(valid.astype(np.uint8), np.ones((edge, edge), np.uint8)) > 0
        dx, dy = remove_shake(dx, v), remove_shake(dy, v)
        return (cv2.resize(dx, (OW, OH), interpolation=cv2.INTER_AREA), cv2.resize(dy, (OW, OH), interpolation=cv2.INTER_AREA),
                cv2.resize(v.astype(np.uint8), (OW, OH), interpolation=cv2.INTER_NEAREST) > 0,
                cv2.resize(f, (OW, OH), interpolation=cv2.INTER_AREA))

    gain = a.gain
    if gain is None:      # noise level from the reference stretch itself -> show noise at about 1/6 of full scale
        noise = [np.std(dx[v]) for dx, _, v, _ in (measure(f) for f in list(frames(a.video, a.ref[0], min(1.0, a.ref[1] - a.ref[0]), W, H))[::5])]
        gain = max(6 * float(np.median(noise)), 0.03)
    print(f"{a.video}: {dur:.1f}s, {fps:.2f} fps; reference {a.ref[0]}-{a.ref[1]}s; processing {start:.1f}-{end:.1f}s; "
          f"full scale = {gain:.3f} px shift")

    ws = Writer(base + "_side.mp4", 2 * OW, OH, fps)
    wa = Writer(base + "_air.mp4", OW, OH, fps)
    wh = Writer(base + "_heat.mp4", OW, OH, fps)
    buf = collections.deque(maxlen=max(1, a.smooth))
    act, keep = [], []
    for i, f in enumerate(frames(a.video, start, end - start, W, H)):
        t = start + i / fps
        dx, dy, v, small = measure(f)
        buf.append((dx, dy))
        cx = np.mean([b[0] for b in buf], 0)
        cy = np.mean([b[1] for b in buf], 0)
        air = np.clip(128 + 127 * cx / gain, 0, 255).astype(np.uint8)
        air[~v] = 0
        mag = np.hypot(cx, cy) * v
        heat = cv2.applyColorMap(np.clip(255 * mag / (1.5 * gain), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~v] = 0
        cam = label(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), f"camera  {t:.2f}s")
        airc = label(cv2.cvtColor(air, cv2.COLOR_GRAY2BGR), f"air  {t:.2f}s")
        ws.write(np.hstack([cam, airc]))
        wa.write(cv2.cvtColor(air, cv2.COLOR_GRAY2BGR))
        wh.write(heat)
        score = float(np.percentile(mag[v], 99.5)) if v.sum() > 1000 else 0.0
        act.append((t, score))
        keep.append((score, t, np.hstack([airc, heat])))
        keep = sorted(keep, key=lambda x: -x[0])[:40]
        if i % 60 == 0:
            print(f"  {t:6.1f}s  strength {score:.3f}", flush=True)
    for w in (ws, wa, wh):
        w.close()
    picks = []
    for s, t, im in keep:
        if all(abs(t - u) > 1.0 for u, _ in picks):
            picks.append((t, im))
        if len(picks) == 6:
            break
    picks.sort(key=lambda x: x[0])
    cv2.imwrite(base + "_stills.png", np.vstack([im for _, im in picks]))
    with open(base + "_activity.csv", "w") as fh:
        fh.write("time_s,strength_px\n")
        fh.writelines(f"{t:.3f},{s:.4f}\n" for t, s in act)
    print(f"done: {base}_side.mp4, _air.mp4, _heat.mp4, _stills.png, _activity.csv")


if __name__ == "__main__":
    main()
