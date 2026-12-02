#!/usr/bin/env python3
"""
Hot Air: single-camera BOS (background-oriented schlieren) for speech and breath.

Turns a video of someone speaking in front of a printed dot background into a video of the air.

  python tools/bos_single.py CLIP.MP4                       # find the empty-sheet stretches itself
  python tools/bos_single.py CLIP.MP4 --find-only           # just show which stretches it would use
  python tools/bos_single.py CLIP.MP4 --ref 2 6             # reference from 2-6 s only
  python tools/bos_single.py CLIP.MP4 --ref 21 25 --ref-end 58 61 --out local/out
  python tools/bos_single.py A.MP4 B.MP4 C.MP4 --out local/out

--ref A B      empty sheet, steady light, before the speaker (default: found automatically)
--ref-end A B  empty sheet after the speaker; if there is one, the reference is blended linearly in
               time between the two, which cancels slow light drift (default: found automatically)
--start/--end  part of the clip to process (default: the whole clip)
--width        processing width; 1920 for 4K footage (default 1920)
--gain         shift in pixels that maps to full black/white (default: automatic from the noise)
--smooth       frames averaged together (default 3)
--mask-grow    pixels (at --width) the foreground mask is widened by, against the halo (default 12)
--edge-band    pixels beyond that where extreme shifts are dropped (default 24)
--jobs         parallel workers (default: CPU cores - 2)
--out          output folder (default: next to the video)

Outputs:
  <name>_side.mp4      camera | air, side by side
  <name>_air.mp4       air only (grey: light/dark = air bending light; people are black)
  <name>_heat.mp4      strength of the bending, in colour
  <name>_stills.png    the six strongest moments
  <name>_activity.csv  per-frame strength (px) and what the frame is (empty / speaker / damaged)
  <name>_empty.png     the empty-sheet search: brightness, darkness, change, and what was picked
  <name>_summary.json  noise vs speech level and the clearest moments

Per frame: the frame and the reference are locally contrast-normalised (so shadows and light drift do
not look like motion), DIS optical flow measures how far every dot moved, anything dark in front of
the background (people, hands) is masked and the mask widened, the flow is smoothed over background
pixels only (so garbage flow on the head cannot leak into the air next to it), camera shake is removed
(whole-frame drift and the row-by-row wobble a rolling shutter turns vibration into), and a few frames
are averaged. Frames hit by damaged packets in the file are found from the bitstream and flagged.

Needs: pip install opencv-python numpy   and ffmpeg on your PATH.
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np


# ----------------------------------------------------------------------------------------- video io

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    n, d = s["avg_frame_rate"].split("/")
    return s["width"], s["height"], float(n) / float(d), float(j["format"]["duration"])


def damaged_spans(path, fps):
    """Find video packets whose H.264 data is broken (zeroed blocks, bad NAL lengths) and return the
    display-time spans they spoil. A broken non-reference frame spoils itself; a broken reference
    frame spoils everything up to the next keyframe (and the B-frames just before it)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time,pos,size,flags", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    pk = []
    for line in out.splitlines():
        f = line.split(",")
        try:
            pk.append((float(f[0]), int(f[1]), int(f[2]), "K" in f[3]))
        except (ValueError, IndexError):
            pass
    keys = sorted(t for t, _, _, k in pk if k)
    spans = []
    with open(path, "rb") as fh:
        for t, size, pos, key in pk:
            fh.seek(pos)
            d = fh.read(size)
            o, bad, ref = 0, False, 1
            while o + 4 <= size:
                n = int.from_bytes(d[o:o + 4], "big")
                if n == 0 or o + 4 + n > size:
                    bad = True
                    break
                nal = d[o + 4:o + 4 + n]
                if nal[0] & 31 in (1, 5):
                    ref = (nal[0] >> 5) & 3
                if b"\0\0\0" in nal:            # impossible in valid NAL payloads (emulation prevention)
                    bad = True
                    break
                o += 4 + n
            if not bad:
                continue
            if ref == 0 and not key:
                spans.append((t, t))
            else:
                nxt = next((k for k in keys if k > t + 1e-6), t + 1.0)
                spans.append((t - 3 / fps, nxt - 0.5 / fps))
    return spans


def frames(path, start, dur, W, H, hw=True, threads=0):
    pre = ["-hwaccel", "videotoolbox"] if (hw and sys.platform == "darwin") else ["-threads", str(threads)]
    p = subprocess.Popen(["ffmpeg", "-v", "error"] + pre + ["-ss", f"{max(start, 0):.3f}", "-i", path,
                          "-t", f"{dur:.3f}", "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "gray",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = W * H
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W)
    p.stdout.close()
    p.wait()


class Writer:
    def __init__(self, path, w, h, fps):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                   "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                                   "-threads", "2", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def concat(parts, out):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
        lst = fh.name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    os.remove(lst)
    for p in parts:
        os.remove(p)


# ------------------------------------------------------------------------------- empty-sheet search

def find_empty(path, fps, dur, hw, damaged, png=None):
    """Per frame at 480 px: share of the lit scene that is dark (someone in front), mean brightness of
    the lit scene, and frame-to-frame change. Empty = nothing dark, brightness at its usual level, change
    at the quiet level, not damaged. Returns the empty runs and the stretches picked as references."""
    w0, h0, _, _ = probe(path)
    W, H = 480, int(round(h0 * 480 / w0 / 2) * 2)
    F = np.stack([cv2.GaussianBlur(f.astype(np.float32), (0, 0), 2) for f in frames(path, 0, dur + 1, W, H, hw)])
    t = np.arange(len(F)) / fps
    bg = np.percentile(F[::4], 90, axis=0)                     # what the scene looks like when empty
    lit = bg > 0.25 * np.percentile(bg, 99)
    dark = ((F < 0.6 * bg) & lit).mean((1, 2))
    bright = F[:, lit].mean(1)
    chg = np.r_[0, np.abs(np.diff(F, axis=0)).mean((1, 2))]
    chg_s = np.convolve(chg, np.ones(15) / 15, mode="same")
    clear = dark < 0.001
    bad = np.zeros(len(F), bool)
    for a, b in damaged:
        bad |= (t >= a - 0.6 / fps) & (t <= b + 0.6 / fps)
    q = np.median(chg_s[clear & ~bad]) if (clear & ~bad).any() else np.median(chg_s)
    bmed = np.median(bright[clear]) if clear.any() else np.median(bright)
    # a little slack around anyone entering/leaving: dilate the "occupied" frames by 0.3 s
    occ = ~clear
    k = int(0.3 * fps)
    occ = np.convolve(occ.astype(float), np.ones(2 * k + 1), mode="same") > 0
    empty = ~occ & (chg_s < 1.6 * q) & (np.abs(bright - bmed) < 0.02 * bmed)
    # runs of empty frames (damaged frames are allowed inside a run, but are never used)
    ok = empty | (bad & ~occ)
    runs, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if (j - i) / fps >= 1.5:
                runs.append((t[i], t[j - 1]))
            i = j
        else:
            i += 1
    occupied = [(t[i]) for i in np.flatnonzero(occ)]
    first_occ = occupied[0] if occupied else None
    # the speaker = the longest occupied stretch; references = the empty runs either side of it
    spk = None
    if occupied:
        o = occ.astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, o, 0]))
        segs = [(t[edges[n]], t[min(edges[n + 1], len(t)) - 1]) for n in range(0, len(edges), 2)]
        spk = max(segs, key=lambda s: s[1] - s[0])
    before = [r for r in runs if spk is None or r[1] <= spk[0]]
    after = [r for r in runs if spk is not None and r[0] >= spk[1]]
    start_run = max(before, key=lambda r: r[1] - r[0]) if before else None
    end_run = max(after, key=lambda r: r[1] - r[0]) if after else None
    ref_len = 4.0
    pick = {}
    if start_run:     # the last few seconds before the speaker: closest in time, so least drift
        pick["ref"] = (max(start_run[0], start_run[1] - ref_len), start_run[1])
    if end_run:
        pick["ref_end"] = (end_run[0], min(end_run[1], end_run[0] + ref_len))
    res = dict(runs=runs, speaker=spk, start_run=start_run, end_run=end_run, first_occupied=first_occ,
               t=t, dark=dark, bright=bright, chg=chg_s, empty=empty, bad=bad, occupied=~clear, **pick)
    if png:
        plot_empty(res, png)
    return res


def plot_empty(r, png):
    t, Wp, rows = r["t"], 1400, [("dark share (%)", 100 * r["dark"]), ("brightness", r["bright"]),
                                 ("frame-to-frame change", r["chg"])]
    hh, pad = 140, 30
    img = np.full((pad + len(rows) * (hh + pad), Wp + 160, 3), 255, np.uint8)
    T = t[-1] if len(t) else 1
    X = lambda s: int(150 + s / T * (Wp - 10))
    for n, (name, y) in enumerate(rows):
        y0 = pad + n * (hh + pad)
        for key, col in (("ref", (90, 170, 90)), ("ref_end", (90, 170, 90))):
            if key in r:
                cv2.rectangle(img, (X(r[key][0]), y0), (X(r[key][1]), y0 + hh), (200, 235, 200), -1)
        for a, b in r["runs"]:
            cv2.rectangle(img, (X(a), y0 + hh - 6), (X(b), y0 + hh), (120, 120, 120), -1)
        for i in np.flatnonzero(r["bad"]):
            cv2.line(img, (X(t[i]), y0), (X(t[i]), y0 + hh), (80, 80, 230), 1)
        lo, hi = np.percentile(y, 0.5), np.percentile(y, 99.5)
        hi = hi if hi > lo else lo + 1
        pts = np.stack([[X(a) for a in t], [int(y0 + hh - 8 - (v - lo) / (hi - lo) * (hh - 16)) for v in y]], 1)
        cv2.polylines(img, [pts.astype(np.int32)], False, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(img, name, (8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"{lo:.2f}-{hi:.2f}", (8, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    for s in range(0, int(T) + 1, 5):
        cv2.putText(img, f"{s}s", (X(s) - 8, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "green = reference, grey bar = empty run, red = damaged frames", (150, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(png, img)


# ------------------------------------------------------------------------------------- measurement

def disk(r):
    r = max(int(round(r)), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def masked_median(a, valid, axis, step=4):
    """Median of a over valid pixels along an axis, on every step-th line across it (fast, same answer)."""
    if axis == 1:
        m = np.where(valid[:, ::step], a[:, ::step], np.nan)
    else:
        m = np.where(valid[::step, :], a[::step, :], np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = np.nanmedian(m, axis=axis, keepdims=True)
    return np.nan_to_num(r)


def remove_shake(a, valid):
    """Subtract each row's and each column's median shift (over background pixels only)."""
    a = a - masked_median(a, valid, 1)
    return a - masked_median(a, valid, 0)


def dot_texture(ref, s):
    """Where the reference has dot texture (the sheet), as opposed to plain wall: flow is only meaningful
    there. Local high-pass energy, thresholded halfway between wall and sheet, keeping big blobs only."""
    hp = ref - cv2.GaussianBlur(ref, (0, 0), 1.5 * s)
    e = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 10 * s))
    lo, hi = np.percentile(e, 20), np.percentile(e, 98)
    m = (e > lo + 0.4 * (hi - lo)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(10 * s))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 0.01 * m.size:
            keep[lab == i] = 1
    return cv2.erode(keep, disk(6 * s)) > 0


def local_norm(g, s):
    """Divide out the local brightness so shadows and light drift don't read as motion."""
    m = cv2.GaussianBlur(g, (0, 0), s)
    return np.clip(g / np.maximum(m, 1.0) * 110.0, 0, 255).astype(np.uint8)


def translate(img, sx, sy):
    """Sub-pixel shift (bicubic)."""
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


class Measurer:
    def __init__(self, refs, W, H, OW, OH, mask_grow, edge_band, edge_thr):
        """refs: [(time, image)]: one reference, or two (start and end) whose flows are blended in time."""
        cv2.setNumThreads(1)
        self.refs, self.W, self.H, self.OW, self.OH = refs, W, H, OW, OH
        s = W / 1920
        self.msig, self.sig, self.nsig = 8 * s, 2.5 * s, 6 * s
        self.refr = [r for _, r in refs]
        self.refb = [cv2.GaussianBlur(r, (0, 0), self.msig) for r in self.refr]
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        rb = np.minimum.reduce(self.refb)
        lit = rb > 0.35 * np.percentile(rb, 99)                            # bright enough to be background
        self.lit = (cv2.erode(lit.astype(np.uint8), disk(4 * s)) > 0) & dot_texture(self.refr[0], s)
        if self.lit.mean() < 0.02:                                         # no dots found: fall back to brightness
            self.lit = lit
        self.grow, self.band = disk(mask_grow * s), disk((mask_grow + edge_band) * s)
        self.edge_thr = edge_thr
        self.dark = 0.45
        self.fillk = disk(4 * s)
        self.reset()

    def reset(self):
        """Forget the tracked camera position (call before jumping in time)."""
        self.shift = [None] * len(self.refs)

    def weights(self, t):
        """Weight of each reference at time t: linear in time between the start and end references."""
        if len(self.refs) == 1:
            return [1.0]
        (ta, _), (tb, _) = self.refs
        w = float(np.clip((t - ta) / (tb - ta), 0, 1))
        return [1 - w, w]

    def flow_vs(self, n, g, fill, v, k):
        """Flow of frame g against reference n. The camera creeps (tripod, floor), and the flow is least biased
        near zero shift, so frame and reference are first moved half-way each by the shift tracked from the
        previous frame. The person and the plain wall are replaced by the (moved) reference, so the coarse
        levels of the flow see a perfect match there and nothing gets dragged along the silhouette."""
        ref = self.refr[n]
        if self.shift[n] is None:                                          # first frame: measure it
            fl = self.dis.calc(local_norm(ref, self.nsig), local_norm(np.where(fill, ref * k, g), self.nsig), None)
            self.shift[n] = (float(np.median(fl[..., 0][v])), float(np.median(fl[..., 1][v]))) if v.any() else (0.0, 0.0)
        sx, sy = self.shift[n]
        rm = translate(ref, sx / 2, sy / 2)
        gm = np.where(fill, rm * k, translate(g, -sx / 2, -sy / 2))
        fl = self.dis.calc(local_norm(rm, self.nsig), local_norm(gm, self.nsig), None)
        if v.any():
            self.shift[n] = (sx + float(np.median(fl[..., 0][v])), sy + float(np.median(fl[..., 1][v])))
        return fl

    def __call__(self, f, t):
        g = f.astype(np.float32)
        ws = self.weights(t)
        refb = sum(w * r for w, r in zip(ws, self.refb))
        ratio = cv2.GaussianBlur(g, (0, 0), self.msig) / np.maximum(refb, 1.0)
        k = float(np.median(ratio[self.lit])) if self.lit.any() else 1.0      # overall light level vs the reference
        fg = self.lit & (ratio < self.dark * k)                                # much darker = someone in front
        fg8 = fg.astype(np.uint8)
        near = cv2.dilate(fg8, self.grow) > 0                                  # widened mask
        v = ~near & self.lit
        fill = ~self.lit | (cv2.dilate(fg8, self.fillk) > 0)
        fl = None
        for n, w in enumerate(ws):                                             # blend the flows, not the images
            if w < 1e-3:
                self.shift[n] = None                                           # re-measure when it comes back in
                continue
            fn = self.flow_vs(n, g, fill, v, k) * w
            fl = fn if fl is None else fl + fn
        # smooth over background pixels only (normalised convolution): flow on the head can't leak out
        vf = v.astype(np.float32)
        den = cv2.GaussianBlur(vf, (0, 0), self.sig) + 1e-6
        dx = cv2.GaussianBlur(fl[..., 0] * vf, (0, 0), self.sig) / den
        dy = cv2.GaussianBlur(fl[..., 1] * vf, (0, 0), self.sig) / den
        dx, dy = remove_shake(dx, v), remove_shake(dy, v)
        dx[~v] = 0
        dy[~v] = 0
        if self.edge_thr and fg.any():                                         # drop extreme shifts near the edge
            band = v & (cv2.dilate(fg8, self.band) > 0)
            drop = band & (np.hypot(dx, dy) > self.edge_thr)
            drop = cv2.dilate(drop.astype(np.uint8), disk(2)) > 0
            v &= ~drop
            dx[~v] = 0
            dy[~v] = 0
        r = lambda a: cv2.resize(a, (self.OW, self.OH), interpolation=cv2.INTER_AREA)
        return (r(dx), r(dy), cv2.resize(v.astype(np.uint8), (self.OW, self.OH), interpolation=cv2.INTER_NEAREST) > 0,
                r(f), float(fg[self.lit].mean()) if self.lit.any() else 0.0)


def label(img, text):
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def component(cx, cy, v, comp):
    """The signed quantity shown in the grey 'air' view. A breath jet leaving a profile speaker runs
    sideways, so it bends light up/down: 'y' shows it best. 'div' (dx/dx + dy/dy) is direction-free,
    like a shadowgram, but noisier."""
    if comp == "x":
        return cx
    if comp == "y":
        return cy
    d = np.gradient(cx, axis=1) + np.gradient(cy, axis=0)
    return cv2.GaussianBlur(d, (0, 0), 1.0) * v


def score_of(mag, v):
    """Strength: 99.5th percentile of the shift over the background (same measure as the R50 tests)."""
    return float(np.percentile(mag[v], 99.5)) if v.sum() > 1000 else 0.0


def plume_of(cx, cy, v, s):
    """Plume: 99.9th percentile of the shift after blurring the (signed) field over ~10 px: a coherent
    plume survives the blur, pixel noise doesn't. Better than strength at finding small jets."""
    if v.sum() <= 1000:
        return 0.0
    vf = v.astype(np.float32)
    den = cv2.GaussianBlur(vf, (0, 0), s) + 1e-6
    bx = cv2.GaussianBlur(cx * vf, (0, 0), s) / den
    by = cv2.GaussianBlur(cy * vf, (0, 0), s) / den
    inner = cv2.erode(v.astype(np.uint8), disk(s)) > 0
    return float(np.percentile(np.hypot(bx, by)[inner], 99.9)) if inner.sum() > 1000 else 0.0


# ------------------------------------------------------------------------------------------ worker

def run_chunk(job):
    (path, i0, i1, fps, W, H, OW, OH, refs_npz, opts, gain, damaged, hw, tmpdir, k) = job
    spk = opts.get("speaker")
    z = np.load(refs_npz)
    refs = [(float(z[f"t{n}"]), z[f"r{n}"]) for n in range(int(z["n"]))]
    meas = Measurer(refs, W, H, OW, OH, opts["mask_grow"], opts["edge_band"], opts["edge_thr"])
    warm = max(0, opts["smooth"] - 1) if i0 > 0 else 0
    ws = Writer(f"{tmpdir}/side_{k:03d}.mp4", 2 * OW, OH, fps)
    wa = Writer(f"{tmpdir}/air_{k:03d}.mp4", OW, OH, fps)
    wh = Writer(f"{tmpdir}/heat_{k:03d}.mp4", OW, OH, fps)
    buf = collections.deque(maxlen=max(1, opts["smooth"]))
    act, keep = [], []
    is_bad = lambda t: any(a - 0.6 / fps <= t <= b + 0.6 / fps for a, b in damaged)
    n_want = i1 - i0 + warm
    for j, f in enumerate(frames(path, (i0 - warm) / fps, (n_want + 0.5) / fps, W, H, hw, threads=2)):
        if j >= n_want:
            break
        i = i0 - warm + j
        t = i / fps
        bad = is_bad(t)
        dx, dy, v, small, fgshare = meas(f, t)
        if not bad:
            buf.append((dx, dy, v))
        if j < warm:
            continue
        if buf:
            cx = np.mean([b[0] for b in buf], 0)
            cy = np.mean([b[1] for b in buf], 0)
            v = v & np.logical_and.reduce([b[2] for b in buf])
        else:
            cx, cy = dx, dy
        air = np.clip(128 + 127 * component(cx, cy, v, opts["component"]) / opts["air_gain"], 0, 255).astype(np.uint8)
        air[~v] = 0
        mag = np.hypot(cx, cy) * v
        heat = cv2.applyColorMap(np.clip(255 * mag / (1.5 * gain), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~v] = 0
        tag = "  DAMAGED FRAME" if bad else ""
        cam = label(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), f"camera  {t:.2f}s")
        airc = label(cv2.cvtColor(air, cv2.COLOR_GRAY2BGR), f"air  {t:.2f}s{tag}")
        if bad:
            airc[v] = (airc[v] * 0.4).astype(np.uint8)
        ws.write(np.hstack([cam, airc]))
        wa.write(cv2.cvtColor(air, cv2.COLOR_GRAY2BGR))
        wh.write(heat)
        score = score_of(mag, v)
        plume = plume_of(cx, cy, v, 4.0 * OW / 960)
        act.append((t, score, bad, fgshare, plume))
        if not bad and (spk is None or spk[0] <= t <= spk[1]):
            keep.append((plume, t, np.hstack([airc, label(heat.copy(), f"plume {plume:.3f} px  strength {score:.3f} px")])))
            if len(keep) > 80:
                keep = sorted(keep, key=lambda x: -x[0])[:40]
    for w in (ws, wa, wh):
        w.close()
    keep = sorted(keep, key=lambda x: -x[0])[:40]
    return k, act, keep


# -------------------------------------------------------------------------------------------- main

def median_ref(path, a, b, W, H, hw, damaged, fps, maxn=120):
    fr = [f for n, f in enumerate(frames(path, a, b - a, W, H, hw))
          if not any(x - 0.6 / fps <= a + n / fps <= y + 0.6 / fps for x, y in damaged)]
    step = max(1, len(fr) // maxn)
    return np.median(np.stack(fr[::step]), 0).astype(np.float32)


def process(path, a):
    w0, h0, fps, dur = probe(path)
    W = a.width
    H = int(round(h0 * W / w0 / 2) * 2)
    OW = a.view_width
    OH = int(round(h0 * OW / w0 / 2) * 2)
    out = a.out or os.path.dirname(os.path.abspath(path))
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, os.path.splitext(os.path.basename(path))[0])

    damaged = damaged_spans(path, fps)
    hw = {"auto": not damaged, "hw": True, "sw": False}[a.decoder]
    print(f"{path}: {dur:.1f}s, {w0}x{h0} @ {fps:.2f} fps, processing at {W}x{H}, decoder "
          f"{'VideoToolbox' if hw else 'software'}")
    if damaged:
        print(f"  {len(damaged)} damaged packet(s) in the file; frames flagged at: " +
              ", ".join(f"{x:.2f}" + (f"-{y:.2f}" if y > x else "") + "s" for x, y in damaged))

    fe = find_empty(path, fps, dur, hw, damaged, png=base + "_empty.png")
    print("  empty-sheet runs: " + (", ".join(f"{x:.1f}-{y:.1f}s" for x, y in fe["runs"]) or "none"))
    if fe["speaker"]:
        print(f"  someone in front of the sheet: {fe['speaker'][0]:.1f}-{fe['speaker'][1]:.1f}s (longest stretch)")
    ref = tuple(a.ref) if a.ref else fe.get("ref")
    ref_end = tuple(a.ref_end) if a.ref_end else (None if a.ref else fe.get("ref_end"))
    if a.no_ref_end:
        ref_end = None
    if not ref:
        sys.exit(f"  no empty-sheet stretch found in {path}; pass --ref A B")
    print(f"  reference: {ref[0]:.2f}-{ref[1]:.2f}s" +
          (f", end reference: {ref_end[0]:.2f}-{ref_end[1]:.2f}s (flows blended linearly in time)" if ref_end else ", no end reference"))
    if a.find_only:
        return None

    refs = [((ref[0] + ref[1]) / 2, median_ref(path, ref[0], ref[1], W, H, hw, damaged, fps))]
    if ref_end:
        refs.append(((ref_end[0] + ref_end[1]) / 2, median_ref(path, ref_end[0], ref_end[1], W, H, hw, damaged, fps)))
    tmp = tempfile.mkdtemp(prefix="bos_", dir=out)
    refs_npz = f"{tmp}/refs.npz"
    np.savez(refs_npz, n=len(refs), **{f"t{n}": r[0] for n, r in enumerate(refs)}, **{f"r{n}": r[1] for n, r in enumerate(refs)})

    # noise frames: empty, not damaged, not used for a reference (held out, so the number is honest)
    t = fe["t"]
    used = np.zeros(len(t), bool)
    for x, y in [ref] + ([ref_end] if ref_end else []):
        used |= (t >= x) & (t <= y)
    held = fe["empty"] & ~fe["bad"] & ~used
    held &= ~((t < 0.5) | (t > dur - 0.5))
    noise_t = t[held]

    opts = dict(smooth=a.smooth, mask_grow=a.mask_grow, edge_band=a.edge_band, edge_thr=0.0, component=a.component,
                speaker=fe["speaker"])
    gain = a.gain
    if gain is None:      # noise level -> show noise at about 1/6 of full scale
        meas = Measurer(refs, W, H, OW, OH, a.mask_grow, a.edge_band, 0.0)
        ts = noise_t[np.linspace(0, len(noise_t) - 1, 12).astype(int)] if len(noise_t) else \
            np.linspace(ref[0], ref[1], 12)
        sd = []
        for tt in ts:
            f = next(frames(path, tt, 1.5 / fps, W, H, hw))
            meas.reset()
            dx, dy, v, _, _ = meas(f, tt)
            sd.append((np.std(np.hypot(dx, dy)[v]), np.std(component(dx, dy, v, a.component)[v])))
        sd = np.median(np.array(sd), 0)
        gain = max(6 * float(sd[0]) * 1.5, 0.02)       # heat: noise at ~1/6 of full scale
        opts["air_gain"] = max(6 * float(sd[1]), 1e-4)  # air: noise at ~1/6 of full scale
    else:
        opts["air_gain"] = gain
    opts["edge_thr"] = a.edge_thr if a.edge_thr is not None else 4 * gain
    start = max(0.0, a.start if a.start is not None else 0.0)
    end = min(a.end if a.end is not None else dur, dur)
    i0, i1 = int(round(start * fps)), int(end * fps)
    print(f"  processing {start:.1f}-{end:.1f}s; full scale = {gain:.3f} px shift; edge drop above "
          f"{opts['edge_thr']:.3f} px; {a.jobs} workers")

    nchunk = max(1, min(a.jobs * 2, (i1 - i0) // 60))
    cuts = np.linspace(i0, i1, nchunk + 1).astype(int)
    jobs = [(path, int(cuts[k]), int(cuts[k + 1]), fps, W, H, OW, OH, refs_npz, opts, gain, damaged, hw, tmp, k)
            for k in range(nchunk)]
    res = {}
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for k, act, keep in pool.imap_unordered(run_chunk, jobs):
            res[k] = (act, keep)
            print(f"  chunk {len(res)}/{nchunk} done", flush=True)
    for name in ("side", "air", "heat"):
        concat([f"{tmp}/{name}_{k:03d}.mp4" for k in range(nchunk)], f"{base}_{name}.mp4")
    os.remove(refs_npz)
    os.rmdir(tmp)
    act = [x for k in range(nchunk) for x in res[k][0]]
    keep = sorted([x for k in range(nchunk) for x in res[k][1]], key=lambda x: -x[0])

    # classify frames using the empty-sheet search
    def kind(tt, bad, fgshare):
        if bad:
            return "damaged"
        i = min(int(round(tt * fps)), len(t) - 1)
        if any(x <= tt <= y for x, y in [ref] + ([ref_end] if ref_end else [])):
            return "reference"
        if held[i]:
            return "empty"
        return "speaker" if fe["occupied"][i] else "other"
    rows = [(tt, s, kind(tt, bad, fgs), fgs, pl) for tt, s, bad, fgs, pl in act]
    with open(base + "_activity.csv", "w") as fh:
        fh.write("time_s,strength_px,plume_px,kind,foreground_share\n")
        fh.writelines(f"{tt:.3f},{s:.4f},{pl:.4f},{kd},{fgs:.4f}\n" for tt, s, kd, fgs, pl in rows)

    picks = []
    for s, tt, im in keep:
        if all(abs(tt - u) > 1.0 for u, _, _ in picks):
            picks.append((tt, s, im))
        if len(picks) == 6:
            break
    picks.sort(key=lambda x: x[0])
    if picks:
        cv2.imwrite(base + "_stills.png", np.vstack([im for _, _, im in picks]))

    def stats(col):
        out = {}
        for kd in ("empty", "reference", "speaker"):
            x = np.array([r[col] for r in rows if r[2] == kd])
            out[kd] = dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()),
                           frames=int(len(x))) if len(x) else None
        if out["empty"] and out["speaker"]:
            out["speaker_over_noise"] = dict(median=out["speaker"]["median"] / out["empty"]["median"],
                                             p90=out["speaker"]["p90"] / out["empty"]["median"],
                                             max=out["speaker"]["max"] / out["empty"]["p90"])
        return out
    summ = dict(clip=os.path.abspath(path), fps=fps, width=W, gain_px=gain, air_gain_px=opts["air_gain"],
                component=a.component, reference_s=ref, reference_end_s=ref_end, damaged_s=damaged,
                empty_runs_s=fe["runs"], strength_px=stats(1), plume_px=stats(4),
                note="empty = held-out empty sheet (noise); speaker = someone in front of the sheet",
                moments=[dict(time_s=round(tt, 2), plume_px=round(s, 4)) for tt, s, _ in picks])
    with open(base + "_summary.json", "w") as fh:
        json.dump(summ, fh, indent=1)
    for name in ("strength_px", "plume_px"):
        st = summ[name]
        if st["empty"] and st["speaker"]:
            r = st["speaker_over_noise"]
            print(f"  {name}: empty sheet {st['empty']['median']:.4f} (p90 {st['empty']['p90']:.4f}, {st['empty']['frames']} fr) | "
                  f"speaker {st['speaker']['median']:.4f} (p90 {st['speaker']['p90']:.4f}, max {st['speaker']['max']:.4f}) | "
                  f"x{r['median']:.1f} median, x{r['p90']:.1f} p90, max/p90-noise x{r['max']:.1f}")
    print("  strongest moments: " + ", ".join(f"{tt:.2f}s ({sc:.3f} px)" for tt, sc, _ in picks))
    print(f"  done: {base}_side.mp4, _air.mp4, _heat.mp4, _stills.png, _activity.csv, _empty.png, _summary.json")
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--ref", nargs=2, type=float)
    ap.add_argument("--ref-end", nargs=2, type=float)
    ap.add_argument("--no-ref-end", action="store_true", help="use only the start reference")
    ap.add_argument("--find-only", action="store_true", help="only find and print the empty-sheet stretches")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--view-width", type=int, default=960, help="width of the output videos (per panel)")
    ap.add_argument("--gain", type=float)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--mask-grow", type=float, default=12)
    ap.add_argument("--edge-band", type=float, default=24)
    ap.add_argument("--edge-thr", type=float, help="shift (px) above which edge-band pixels are dropped "
                                                   "(default 4 x full scale; 0 = off)")
    ap.add_argument("--component", choices=["y", "x", "div"], default="y",
                    help="what the grey air view shows: vertical shift (default; best for a profile speaker), "
                         "horizontal shift, or divergence")
    ap.add_argument("--decoder", choices=["auto", "hw", "sw"], default="auto",
                    help="auto = VideoToolbox unless the file has damaged packets (it gives up on those)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--out")
    a = ap.parse_args()
    for v in a.videos:
        process(v, a)


if __name__ == "__main__":
    main()
