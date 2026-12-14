#!/usr/bin/env python3
"""
Hot Air live: real-time BOS (background-oriented schlieren) from a camera pointed at a printed dot board.

  python tools/bos_live.py --list                              # list cameras / capture cards
  python tools/bos_live.py --camera 0                          # 4K30 from capture card 0, full screen with F
  python tools/bos_live.py --camera 0 --size 1920x1080 --fps 60
  python tools/bos_live.py --gphoto                            # camera's live view over USB (gphoto2)
  python tools/bos_live.py --file CLIP.MP4 --start 5           # a recorded clip, played in real time
  python tools/bos_live.py --file CLIP.MP4 --start 5 --every-frame --frames 600 --headless --out test.mp4

Keys (in the window):
  r  new reference: keep the board clear for 1 s     m  display mode (air / colour / heat / side)
  + -  gain (contrast)     a  auto gain              [ ]  detail (smaller window = finer, noisier)
  , .  smoothing over time                           s  rows (camera shake) correction on/off
  p  pause reference updates                         x  mirror     h  HUD     F  full screen
  c  snapshot (png)         v  start/stop recording   q / Esc  quit

How it works, per frame, all on the GPU (Apple Silicon: MPS; also CUDA or CPU):
- local contrast normalisation of the frame (light changes and shadows don't read as motion);
- Lucas-Kanade against the reference: the dot shift u solves  J u = -G*(grad R . (I - R)),  with the
  reference gradients and the structure tensor J precomputed. For sub-pixel shifts one step is exact to
  first order, so this matches dense optical flow at a fraction of the cost;
- people, hands and anything else in front of the board are masked (brightness change or a residual the
  shift can't explain), and the mask widened;
- camera shake is removed (rolling-shutter row bands and whole-frame motion, from row medians);
- the shift is averaged over a few frames;
- the reference follows slow drift (tripod creep, light) with a ~30 s running average, but only where the
  board is clear and still: someone standing in front, or a steady plume, is not absorbed.

The camera feed should be uncompressed (HDMI capture card such as a Cam Link 4K, or a camera's USB
stream if it is not MJPEG). Compression noise is about the size of the air signal.
Needs: torch, opencv-python, numpy, and ffmpeg on the PATH.
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MODES = ["air", "colour", "heat", "side"]


# ------------------------------------------------------------------------------------------- input

def list_devices():
    r = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                       capture_output=True, text=True)
    print("\n".join(l for l in r.stderr.splitlines() if "AVFoundation" in l))


class Source:
    """Grey frames from ffmpeg in a thread. Live: keeps only the newest frame (no lag build-up).
    every_frame: hands over every frame in order (for testing on a file)."""

    def __init__(self, a):
        vf = []
        if a.crop:
            x, y, w, h = a.crop
            vf.append(f"crop={w}:{h}:{x}:{y}")
        if a.scale != 1:
            vf.append(f"scale=iw/{a.scale}:ih/{a.scale}:flags=area")
        if a.file:
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height,avg_frame_rate", "-of", "csv=p=0", a.file],
                               capture_output=True, text=True).stdout.strip().split(",")
            W, H = int(r[0]), int(r[1])
            n, d = r[2].split("/")
            self.fps = float(n) / float(d)
            inp = (["-hwaccel", "videotoolbox"] if sys.platform == "darwin" and not a.sw_decode else []) + \
                  ([] if a.every_frame else ["-re"]) + ["-stream_loop", "-1", "-ss", str(a.start), "-i", a.file]
        else:
            W, H = map(int, a.size.split("x"))
            self.fps = a.fps
            if sys.platform == "darwin":
                inp = ["-f", "avfoundation", "-framerate", str(a.fps), "-video_size", a.size,
                       "-i", f"{a.camera}:none"]
            else:
                inp = ["-f", "v4l2", "-framerate", str(a.fps), "-video_size", a.size, "-i", a.camera]
        if a.crop:
            W, H = a.crop[2], a.crop[3]
        if a.scale != 1:
            W, H = W // a.scale, H // a.scale
        self.W, self.H = W, H
        self.vf = vf
        self.cmd = ["ffmpeg", "-hide_banner", "-loglevel", "quiet", "-nostdin"] + inp + \
                   (["-vf", ",".join(vf)] if vf else []) + \
                   ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        self.live = not a.file
        self.reconnects = 0
        self.p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, bufsize=0)
        self.t_last = time.time()
        self.alive = True
        if self.live:
            threading.Thread(target=self._watchdog, daemon=True).start()
        self.every = a.every_frame
        self.q = queue.Queue(maxsize=8 if self.every else 1)
        self.n = 0
        self.dropped = 0
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _watchdog(self):
        """A camera that stops sending (powered off, cable bumped, HDMI mode change) stalls ffmpeg for good:
        restart it after 3 s without a frame."""
        while self.alive:
            time.sleep(0.5)
            if time.time() - self.t_last > 3:
                self.p.kill()
                self.t_last = time.time()

    def _run(self):
        size = self.W * self.H
        while self.alive:
            buf = bytearray(size)
            mv, got = memoryview(buf), 0
            while got < size:
                k = self.p.stdout.readinto(mv[got:])
                if not k:
                    if self.live and self.alive:                    # reconnect
                        self.p.wait()
                        time.sleep(0.5)
                        self.p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, bufsize=0)
                        self.t_last = time.time()
                        self.reconnects += 1
                        mv, got = memoryview(buf), 0
                        continue
                    self.alive = False
                    self.q.put(None)
                    return
                got += k
            self.t_last = time.time()
            fr = (np.frombuffer(buf, np.uint8).reshape(self.H, self.W), time.time())
            self.n += 1
            if self.every:
                self.q.put(fr)
            else:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.q.put(fr)

    def get(self, timeout=None):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return "wait"

    def close(self):
        self.alive = False
        self.p.kill()


class GPhotoSource:
    """The camera's own live-view stream over USB via gphoto2 (PTP), bypassing vendor webcam software and its
    resolution cap. Frames are JPEGs (MJPEG); size and rate are whatever the camera sends. Needs gphoto2, and
    nothing else holding the camera (quit EOS Webcam Utility; macOS's ptpcamerad is stopped here)."""

    def __init__(self, a):
        subprocess.run(["killall", "ptpcamerad"], capture_output=True)
        if a.gphoto_size:
            subprocess.run(["gphoto2", "--set-config", f"liveviewsize={a.gphoto_size}"], capture_output=True)
        self.p = subprocess.Popen(["gphoto2", "--stdout", "--capture-movie"], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, bufsize=0)
        self.crop, self.scale = a.crop, a.scale
        self.vf = []
        self.every = False
        self.q = queue.Queue(maxsize=1)
        self.n = self.dropped = 0
        self.alive = True
        self.t_first = None
        self.jpegs = queue.Queue(maxsize=2)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._decode, daemon=True).start()
        first = self.q.get(timeout=30)
        if first is None:
            err = self.p.stderr.read().decode(errors="replace")
            raise SystemExit("gphoto2 gave no frames. Is the camera on, in movie mode, and not held by another "
                             "app (EOS Webcam Utility, Image Capture, Photos)?\n" + err[-800:])
        self.H, self.W = first[0].shape
        self.q.put(first)
        t = time.time()
        n0 = self.n
        while self.n < n0 + 15 and time.time() - t < 5:
            time.sleep(0.05)
        self.fps = max(1.0, (self.n - n0) / max(time.time() - t, 1e-3))

    def _read(self):
        buf = b""
        while self.alive:
            chunk = self.p.stdout.read(1 << 18)
            if not chunk:
                break
            buf += chunk
            while True:
                s = buf.find(b"\xff\xd8")
                if s < 0:
                    buf = b""
                    break
                e = buf.find(b"\xff\xd9", s + 2)
                if e < 0:
                    buf = buf[s:]
                    break
                jpg, buf = buf[s:e + 2], buf[e + 2:]
                try:
                    self.jpegs.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.jpegs.put(jpg)
        self.jpegs.put(None)

    def _decode(self):
        while True:
            jpg = self.jpegs.get()
            if jpg is None:
                self.alive = False
                self.q.put(None)
                return
            f = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
            if f is None:
                continue
            if self.crop:
                x, y, w, h = self.crop
                f = f[y:y + h, x:x + w]
            if self.scale != 1:
                f = cv2.resize(f, (f.shape[1] // self.scale, f.shape[0] // self.scale), interpolation=cv2.INTER_AREA)
            self.n += 1
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self.q.put((np.ascontiguousarray(f), time.time()))

    def get(self, timeout=None):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return "wait"

    def close(self):
        self.alive = False
        self.p.terminate()


# -------------------------------------------------------------------------------------------- BOS

class LiveBOS:
    def __init__(self, H, W, a, dev):
        self.H, self.W, self.a, self.dev = H, W, a, dev
        self.k = {}
        # pixel sizes in the options are for 4K; scale them to this input. 4K is solved at half resolution
        # (the display is 1920 wide anyway); smaller inputs at full resolution.
        self.sc = W / 3840
        self.sp = 2 if W > 2600 else 1
        self.window = max(1.0, (a.window or (3.0 if W > 2600 else 7.0)) * self.sc)
        self.ns = max(2.0, a.norm_sigma * self.sc)
        self.mg = max(4, int(a.mask_grow * self.sc))
        self.eb = int(a.edge_band * self.sc)
        self.alpha = a.alpha
        self.rows = True
        self.update_ref = True
        self.R = None                   # reference, raw grey (1, H, W)
        self.acc = None                 # running average that becomes the next reference
        self.since_ref = 0
        self.u = None                   # time-smoothed shift (2, H/sp, W/sp), px (of the input)
        self.noise = 0.02               # px, set by Render from what is displayed
        self.noise_n = 0
        self.frame_i = 0
        self.build = []                 # frames for a new reference
        self.X = None
        self.g = torch.zeros(2)

    # ---- filters
    def kern(self, s):
        if s not in self.k:
            r = max(1, int(3 * s + 0.5))
            t = torch.arange(-r, r + 1, device=self.dev, dtype=torch.float32)
            k = torch.exp(-t * t / (2 * s * s))
            self.k[s] = k / k.sum()
        return self.k[s]

    def blur(self, x, s):
        """Separable Gaussian, x: (C, H, W)."""
        k = self.kern(s)
        C, r = x.shape[0], len(k) // 2
        x = x[None]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)
        return x[0]

    def up(self, c):
        return F.interpolate(c[None], size=(self.H, self.W), mode="bilinear", align_corners=False)[0]

    def normalize(self, f):
        """Local contrast normalisation. The local mean and spread are smooth, so they are computed at 1/4
        resolution. Returns the normalised frame and the local brightness at 1/4 resolution."""
        p = self.blur(F.avg_pool2d(torch.cat([f, f * f])[None], 4)[0], self.ns / 4)
        m = self.up(p[:1])
        v = self.up(p[1:2]) - m * m
        return ((f - m) * torch.rsqrt(v.clamp(min=0) + 4.0))[0], p[0]

    # ---- reference
    def set_reference(self, R, keep_acc=False):
        a = self.a
        self.R = R
        Rn, self.Rb = self.normalize(R)
        Rx = torch.zeros_like(Rn)
        Ry = torch.zeros_like(Rn)
        Rx[:, 1:-1] = (Rn[:, 2:] - Rn[:, :-2]) * 0.5
        Ry[1:-1, :] = (Rn[2:, :] - Rn[:-2, :]) * 0.5
        self.Rn, self.Rx, self.Ry = Rn, Rx, Ry
        self._structure()
        # the board: dot texture, lit, and (unless --all-boards) only the largest such region; another
        # board in view sits at another depth
        e = self.blur(F.avg_pool2d(((Rn - self.blur(Rn[None], 3)[0]) ** 2)[None, None], 4)[0], 5)[0]
        lit = self.Rb > 0.2 * torch.quantile(self.Rb.flatten()[::7], 0.99)
        b = ((e > 0.35 * torch.quantile(e.flatten()[::7], 0.95)) & lit).cpu().numpy().astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        if not a.all_boards:
            n, lab, st, _ = cv2.connectedComponentsWithStats(b)
            if n > 1:
                b = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        b = cv2.erode(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        self.board4 = torch.from_numpy(b > 0).to(self.dev)
        # whole-frame alignment (half resolution): reference gradients and the 2x2 normal matrix over the board
        Rn2 = F.avg_pool2d(Rn[None, None], 2)[0, 0]
        Rx2 = torch.zeros_like(Rn2)
        Ry2 = torch.zeros_like(Rn2)
        Rx2[:, 1:-1] = (Rn2[:, 2:] - Rn2[:, :-2]) * 0.5
        Ry2[1:-1, :] = (Rn2[2:, :] - Rn2[:-2, :]) * 0.5
        w2 = F.interpolate(self.board4[None, None].float(), size=Rn2.shape, mode="nearest")[0, 0]
        self.Rn2, self.Rx2, self.Ry2, self.w2 = Rn2, Rx2, Ry2, w2
        self.Jg = torch.stack([(w2 * Rx2 * Rx2).sum(), (w2 * Rx2 * Ry2).sum(), (w2 * Ry2 * Ry2).sum()])
        if not keep_acc:
            self.acc = R.clone()
        self.since_ref = 0

    def _structure(self):
        Rx, Ry, s = self.Rx, self.Ry, self.window
        J = F.avg_pool2d(self.blur(torch.stack([Rx * Rx, Rx * Ry, Ry * Ry]), s)[None], self.sp)[0]
        tr = J[0] + J[2]
        lam = 0.02 * torch.quantile(tr.flatten()[::97], 0.5)     # regularisation: flat spots read as 0, not noise
        a, b, c = J[0] + lam, J[1], J[2] + lam
        self.Ji = torch.stack([c, -b, a]) / (a * c - b * b)     # inverse of [[a b][b c]]

    # ---- whole-frame alignment
    def shift(self, x, g):
        """x (C, H, W) sampled at (pixel + g): undoes a whole-image shift g (px, as x/y)."""
        C, H, W = x.shape
        if getattr(self, "base", None) is None or self.base.shape[:2] != (H, W):
            yy, xx = torch.meshgrid(torch.linspace(-1 + 1 / H, 1 - 1 / H, H, device=self.dev),
                                    torch.linspace(-1 + 1 / W, 1 - 1 / W, W, device=self.dev), indexing="ij")
            self.base = torch.stack([xx, yy], -1)
        grid = self.base + (g * torch.tensor([2.0 / W, 2.0 / H], device=self.dev))
        return F.grid_sample(x[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]

    def global_shift(self, n, iters=2):
        """Whole-image shift of normalised frame n against the reference (Lucas-Kanade over the board at half
        resolution; spots that differ a lot, i.e. people, are left out). Returns g (2,) on the device."""
        g = torch.zeros(2, device=self.dev)
        a, b, c = self.Jg[0], self.Jg[1], self.Jg[2]
        det = (a * c - b * b).clamp(min=1e-6)
        for _ in range(iters):
            n2 = F.avg_pool2d(self.shift(n[None], g)[None], 2)[0, 0]
            It = n2 - self.Rn2
            w = self.w2 * (It.abs() < 0.6)
            bx, by = (w * self.Rx2 * It).sum(), (w * self.Ry2 * It).sum()
            # half-res pixels -> full-res pixels
            g = g - 2 * torch.stack([(c * bx - b * by) / det, (a * by - b * bx) / det])
        return g

    # ---- per frame
    def step(self, f8):
        a = self.a
        f = f8.to(self.dev, non_blocking=True).float()[None]
        if self.build is not None:
            if a.align and self.build:                         # line every frame up with the first one
                nb, _ = self.normalize(f)
                f = self.shift(f, self.global_shift(nb))
            self.build.append(f)
            if len(self.build) == 1 and a.align:
                self.set_reference(f)
            if len(self.build) >= a.ref_frames:
                self.set_reference(torch.stack(self.build).mean(0))
                self.build = None
                self.u = None
            return None
        n, mean4 = self.normalize(f)
        if a.align:                                            # undo whole-image shake before measuring
            self.g = self.global_shift(n)
            n = self.shift(n[None], self.g)[0]
            f = self.shift(f, self.g)
        It = n - self.Rn
        # window sums at full resolution, solved at 1/sp resolution
        b = F.avg_pool2d(self.blur(torch.stack([self.Rx * It, self.Ry * It]), self.window)[None], self.sp)[0]
        Ji = self.Ji
        u = -torch.stack([Ji[0] * b[0] + Ji[1] * b[1], Ji[1] * b[0] + Ji[2] * b[1]])
        u4 = F.avg_pool2d(u[None], 4 // self.sp)[0]
        # not the board right now: a brightness change (people, hands, shadows) or a difference no small
        # shift explains (anything in front of the board); widened against the halo
        res = self.blur(F.avg_pool2d((It * It)[None, None], 4)[0], 1.5)[0]
        ratio = mean4 / (self.Rb + 1.0)
        occ = (res > a.res_thr) | (ratio < a.dark) | (ratio > 1.6)      # shadows (ratio ~0.5) stay: they still work
        g = max(1, self.mg // 4)
        occ = F.max_pool2d(occ[None, None].float(), 2 * g + 1, 1, g)[0, 0] > 0.5
        # edge band: just outside people, the blurred (out of focus) edge of the body fakes big shifts;
        # drop extreme values there
        if self.eb > 0:
            e = max(1, self.eb // 4)
            band = (F.max_pool2d(occ[None, None].float(), 2 * e + 1, 1, e)[0, 0] > 0.5) & ~occ
            m4 = torch.sqrt((u4 ** 2).sum(0))
            occ = occ | (band & (m4 > a.edge_thr * self.noise))
        valid4 = self.board4 & ~occ
        # camera shake: whole frame, and the row bands a rolling shutter makes of vibration
        corr = self.shake(u4, valid4)
        u = u - F.interpolate(corr[None], size=u.shape[1:], mode="bilinear", align_corners=False)[0]
        self.u = u if self.u is None else self.u + self.alpha * (u - self.u)
        self.valid4, self.occ4, self.f = valid4, occ, f
        # the reference follows slow drift (tripod creep, light) where the board is clear and still
        if self.update_ref and self.frame_i % 4 == 0:
            m4 = torch.sqrt(((u4 - corr) ** 2).sum(0))
            w4 = valid4.float() * torch.exp(-(m4 / (3 * self.noise + 1e-6)) ** 2)
            k = 4.0 / max(4.0, a.ref_tau * a.fps_hint)
            w = F.interpolate(w4[None, None], size=(self.H, self.W), mode="nearest")[0]
            self.acc = self.acc + k * w * (f - self.acc)
        self.since_ref += 1
        if self.update_ref and self.since_ref >= a.ref_every * a.fps_hint:
            self.set_reference(self.acc, keep_acc=True)
        self.frame_i += 1
        return self.u

    def shake(self, u4, v4):
        """Camera motion: an affine field per component (shift, rotation, zoom, shear: the whole camera
        moving), fitted with trimmed least squares over the clear board, plus per-row bands (the rolling
        shutter turns vibration into those) if rows is on. Returns (2, H/4, W/4)."""
        vf = v4.float()
        H4, W4 = vf.shape
        if self.X is None or self.X.shape[1:] != (H4, W4):
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, H4, device=self.dev),
                                    torch.linspace(-1, 1, W4, device=self.dev), indexing="ij")
            self.X = torch.stack([torch.ones_like(xx), xx, yy])                       # (3, H4, W4)
            self.Xf = self.X.reshape(3, -1)
            self.XX = (self.X[:, None] * self.X[None]).reshape(9, -1)
        c = 3 * self.noise
        w = vf.reshape(-1)
        A = (self.XX @ w).reshape(3, 3) + 1e-3 * torch.eye(3, device=self.dev)
        Ai = inv3(A)
        uf = u4.reshape(2, -1)
        coef = Ai @ (self.Xf @ (uf * w).T)                                            # (3, 2)
        fit = coef.T @ self.Xf
        t = fit + (uf - fit).clamp(-c, c)                                             # trimmed: plumes barely pull
        coef = Ai @ (self.Xf @ (t * w).T)
        fit = (coef.T @ self.Xf).reshape(2, H4, W4)
        if not self.rows:
            return fit
        cnt = vf.sum(1)
        r = ((u4 - fit).clamp(-c, c) * vf).sum(2) / cnt.clamp(min=1)
        r = torch.where(cnt > 0.1 * W4, r, torch.zeros_like(r))
        return fit + r[:, :, None]


def inv3(A):
    """Inverse of a 3x3 matrix on the device (no sync to the CPU)."""
    a, b, c = A[0, 0], A[0, 1], A[0, 2]
    d, e, f = A[1, 0], A[1, 1], A[1, 2]
    g, h, i = A[2, 0], A[2, 1], A[2, 2]
    co = torch.stack([torch.stack([e * i - f * h, c * h - b * i, b * f - c * e]),
                      torch.stack([f * g - d * i, a * i - c * g, c * d - a * f]),
                      torch.stack([d * h - e * g, b * g - a * h, a * e - b * d])])
    return co / (a * co[0, 0] + b * co[1, 0] + c * co[2, 0])


# ----------------------------------------------------------------------------------------- display

def resize(x, size):
    """Area-style downsizing for any size ratio (MPS's area mode needs exact multiples): integer
    average pool, then bilinear."""
    k = max(1, min(x.shape[-2] // size[0], x.shape[-1] // size[1]))
    if k > 1:
        x = F.avg_pool2d(x, k)
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def inferno_lut(dev):
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO)[:, 0, ::-1]
    return torch.from_numpy(lut.copy()).to(dev).float() / 255


class Render:
    def __init__(self, bos, a, dev):
        self.b, self.a, self.dev = bos, a, dev
        self.mode = MODES.index(a.mode)
        self.gain_k = a.gain
        self.gain_px = None             # fixed gain in px when set by hand
        self.mirror = a.mirror
        self.lut = inferno_lut(dev)
        H, W = bos.H, bos.W
        DW = min(a.display_width, W)
        self.DW, self.DH = DW, int(round(H * DW / W / 2)) * 2
        self.n = 0

    def update_noise(self, uy, v, t=48):
        """Noise = spread of the displayed vertical shift in the quietest clear tiles (20th percentile of
        per-tile spreads), so air moving over part of the board doesn't count as noise."""
        H, W = uy.shape
        H, W = H // t * t, W // t * t
        x = uy[:H, :W].reshape(H // t, t, W // t, t).permute(0, 2, 1, 3).reshape(-1, t * t)
        ok = (v[:H, :W].reshape(H // t, t, W // t, t).permute(0, 2, 1, 3).reshape(-1, t * t) > 0.99).all(1)
        if int(ok.sum()) < 8:
            return
        x = x[ok]
        sd = 1.4826 * (x - x.median(1, keepdim=True).values).abs().median(1).values
        mad = float(torch.quantile(sd, 0.2))
        b = self.b
        b.noise = mad if b.noise_n == 0 else 0.7 * b.noise + 0.3 * mad
        b.noise_n += 1

    def smooth(self, u, s):
        return self.b.blur(u, s)

    def gain(self):
        return self.gain_px if self.gain_px else self.gain_k * self.b.noise

    def frame(self):
        b = self.b
        size = (self.DH, self.DW)
        v = F.interpolate(b.valid4[None, None].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
        u = resize(b.u[None], size)[0]
        cam = resize(b.f[None], size)[0, 0] / 255
        occ = F.interpolate(b.occ4[None, None].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
        board = F.interpolate(b.board4[None, None].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
        self.n += 1
        if self.n % 10 == 1:
            self.update_noise(u[1], v)
        g = self.gain()
        mode = MODES[self.mode]
        vm = v.clamp(0, 1)
        if mode in ("air", "side"):
            air = (0.5 + 0.5 * (u[1] / g).clamp(-1, 1)) * vm
            air = air + cam * 0.35 * occ * board            # people as a dim silhouette
            img = air[..., None].expand(-1, -1, 3)
        elif mode == "colour":
            u = self.smooth(u, 1.5)
            mag = (torch.sqrt(u[0] ** 2 + u[1] ** 2) - 1.2 * b.noise).clamp(min=0) / g
            hue = (torch.atan2(u[1], u[0]) / (2 * np.pi)) % 1.0
            sat = mag.clamp(0, 1)
            val = 0.92 * vm + cam * 0.35 * occ * board
            img = hsv_to_rgb(hue, sat * vm, val)
        else:  # heat over the camera image
            u = self.smooth(u, 1.5)
            mag = ((torch.sqrt(u[0] ** 2 + u[1] ** 2) - 1.2 * b.noise).clamp(min=0) / g).clamp(0, 1) * vm
            col = self.lut[(mag * 255).long()]
            al = (mag * 1.6).clamp(0, 1)[..., None]
            img = cam[..., None] * 0.55 * (1 - al) + col * al
        if mode == "side":
            img = torch.cat([cam[..., None].expand(-1, -1, 3), img], 1)
        if self.mirror:
            img = img.flip(1)
        out = (img.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        return np.ascontiguousarray(out[..., ::-1])          # BGR for OpenCV


def hsv_to_rgb(h, s, v):
    """(H, W) each in 0-1 -> (H, W, 3)."""
    n = torch.tensor([5.0, 3.0, 1.0], device=h.device)
    k = (n + h[..., None] * 6) % 6
    return v[..., None] * (1 - s[..., None] * torch.minimum(k, 4 - k).clamp(0, 1))


class Recorder:
    def __init__(self, path, w, h, fps):
        self.p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                                   "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
                                   "-c:v", "h264_videotoolbox" if sys.platform == "darwin" else "libx264",
                                   "-b:v", "40M", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
        self.q = queue.Queue(maxsize=30)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            img = self.q.get()
            if img is None:
                break
            self.p.stdin.write(img.tobytes())
        self.p.stdin.close()
        self.p.wait()

    def write(self, img):
        try:
            self.q.put_nowait(img)
        except queue.Full:
            pass

    def close(self):
        self.q.put(None)


# -------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list capture devices and exit")
    ap.add_argument("--camera", default=None, help="capture device index or name (macOS: from --list)")
    ap.add_argument("--size", default="3840x2160", help="capture size (default 3840x2160)")
    ap.add_argument("--fps", type=float, default=30, help="capture frame rate (default 30)")
    ap.add_argument("--file", help="a video file instead of a camera (looped)")
    ap.add_argument("--gphoto", action="store_true", help="the camera's own live view over USB via gphoto2 "
                    "(no webcam software, no 720p cap)")
    ap.add_argument("--gphoto-size", help="gphoto2 liveviewsize setting, if the camera has one (e.g. Large)")
    ap.add_argument("--start", type=float, default=0, help="file: start time, s")
    ap.add_argument("--sw-decode", action="store_true", help="file: software decoding (damaged files)")
    ap.add_argument("--every-frame", action="store_true", help="file: process every frame (not real time)")
    ap.add_argument("--frames", type=int, default=0, help="stop after N processed frames")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="process only this part")
    ap.add_argument("--scale", type=int, default=1, help="downscale input by this factor (1 = full res)")
    ap.add_argument("--window", type=float, default=None,
                    help="Lucas-Kanade window sigma in 4K px (detail vs noise); default 3 for 4K input, 7 for 1080p")
    ap.add_argument("--norm-sigma", type=float, default=8.0, help="local contrast normalisation sigma, px")
    ap.add_argument("--alpha", type=float, default=0.5, help="time smoothing (1 = none, 0.25 = strong)")
    ap.add_argument("--gain", type=float, default=6.0, help="full contrast at this many x the noise")
    ap.add_argument("--mask-grow", type=int, default=24, help="px the people mask is widened by")
    ap.add_argument("--no-align", dest="align", action="store_false",
                    help="don't line each frame up with the reference first (whole-image shake)")
    ap.add_argument("--edge-band", type=int, default=0, help="px beyond the people mask where extreme shifts are dropped (0 = off; the warm layer of air around a body is real)")
    ap.add_argument("--edge-thr", type=float, default=8.0, help="'extreme' in the edge band, x the noise")
    ap.add_argument("--res-thr", type=float, default=0.3, help="residual above which a spot is 'not board'")
    ap.add_argument("--dark", type=float, default=0.45, help="darker than this x the empty board = a person")
    ap.add_argument("--ref-at", type=float, help="file: take the reference from this time (s) instead of the start")
    ap.add_argument("--ref-frames", type=int, default=30, help="frames averaged for a new reference")
    ap.add_argument("--ref-tau", type=float, default=30.0, help="reference running average, s")
    ap.add_argument("--ref-every", type=float, default=3.0, help="re-derive the reference every N s")
    ap.add_argument("--all-boards", action="store_true", help="use every dot board in view, not just the largest")
    ap.add_argument("--mode", default="air", choices=MODES)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--display-width", type=int, default=1920)
    ap.add_argument("--headless", action="store_true", help="no window (testing)")
    ap.add_argument("--out", help="also record the display to this mp4")
    ap.add_argument("--snap-dir", default=".", help="where snapshots and recordings go")
    ap.add_argument("--device", default=None, help="torch device (default mps / cuda / cpu)")
    a = ap.parse_args()
    if a.list:
        list_devices()
        return
    if a.camera is None and not a.file and not a.gphoto:
        ap.error("give --camera N, --gphoto or --file CLIP (see --list)")
    dev = torch.device(a.device or ("mps" if torch.backends.mps.is_available() else
                                    "cuda" if torch.cuda.is_available() else "cpu"))
    src = GPhotoSource(a) if a.gphoto else Source(a)
    a.fps_hint = src.fps
    bos = LiveBOS(src.H, src.W, a, dev)
    ren = Render(bos, a, dev)
    if a.file and a.ref_at is not None:
        n = a.ref_frames
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a.ref_at), "-i", a.file, "-frames:v", str(n)] +
                             (["-vf", ",".join(src.vf)] if src.vf else []) +
                             ["-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, src.H, src.W)
        bos.set_reference(torch.from_numpy(fr.astype(np.float32).mean(0)).to(dev)[None])
        bos.build = None
    print(f"{src.W}x{src.H} @ {src.fps:.2f} fps on {dev}; display {ren.DW}x{ren.DH}. Keep the board clear "
          f"for the first {a.ref_frames} frames.", flush=True)
    win = "hot air: live"
    if not a.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
        cv2.moveWindow(win, 40, 40)                         # the main screen, not a Looking Glass
        cv2.resizeWindow(win, ren.DW * (2 if a.mode == "side" else 1) // 2, ren.DH // 2)
    rec = Recorder(a.out, ren.DW * (2 if a.mode == "side" else 1), ren.DH, src.fps) if a.out else None
    seen_reconnects = 0
    hud, full, n, t_last, fps_s, lat_s, t_proc = not a.headless, False, 0, time.time(), 0.0, 0.0, []
    while True:
        item = src.get(timeout=None if a.headless else 0.5)
        if item is None:
            break
        if isinstance(item, str):                              # no frame yet: keep the window alive
            wait = np.zeros((ren.DH, ren.DW, 3), np.uint8)
            cv2.putText(wait, "waiting for camera...", (40, ren.DH // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (90, 230, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, wait)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            continue
        f8, t_cap = item
        if getattr(src, "reconnects", 0) != seen_reconnects:            # camera came back: new reference
            seen_reconnects = src.reconnects
            bos.build = []
            print("camera reconnected: new reference, keep the board clear", flush=True)
        t0 = time.time()
        u = bos.step(torch.from_numpy(f8))
        if u is None:
            continue
        img = ren.frame()
        t1 = time.time()
        t_proc.append(t1 - t0)
        n += 1
        dt = t1 - t_last
        t_last = t1
        fps_s = 0.9 * fps_s + 0.1 / max(dt, 1e-3) if n > 1 else 0
        lat_s = 0.9 * lat_s + 0.1 * (t1 - t_cap)
        if hud:
            txt = (f"{MODES[ren.mode]}  {fps_s:4.1f} fps  {lat_s * 1000:3.0f} ms  noise {bos.noise:.3f} px  "
                   f"gain {ren.gain():.3f} px{' (fixed)' if ren.gain_px else ''}  window {bos.window:.1f}  "
                   f"time {bos.alpha:.2f}  rows {'on' if bos.rows else 'off'}  "
                   f"shake {float(bos.g[0]):+.2f},{float(bos.g[1]):+.2f} px"
                   f"{'  ref paused' if not bos.update_ref else ''}{'  REC' if rec and not a.out else ''}")
            cv2.putText(img, txt, (16, img.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (16, img.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 230, 255), 1,
                        cv2.LINE_AA)
        if rec:
            rec.write(img)
        if a.headless:
            if n % 60 == 0:
                print(f"{n} frames  proc {1000 * np.mean(t_proc[-60:]):.1f} ms  noise {bos.noise:.4f} px  "
                      f"dropped {src.dropped}", flush=True)
        else:
            cv2.imshow(win, img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("r"):
                bos.build = []
                print("new reference: keep the board clear", flush=True)
            elif k == ord("m"):
                ren.mode = (ren.mode + 1) % len(MODES)
            elif k in (ord("+"), ord("=")):
                ren.gain_px = ren.gain() / 1.25
            elif k in (ord("-"), ord("_")):
                ren.gain_px = ren.gain() * 1.25
            elif k == ord("a"):
                ren.gain_px = None
            elif k in (ord("["), ord("]")):
                bos.window = max(1.0, min(12.0, bos.window * (0.8 if k == ord("[") else 1.25)))
                bos._structure()
            elif k in (ord(","), ord(".")):
                bos.alpha = max(0.05, min(1.0, bos.alpha * (0.7 if k == ord(",") else 1 / 0.7)))
            elif k == ord("s"):
                bos.rows = not bos.rows
            elif k == ord("p"):
                bos.update_ref = not bos.update_ref
            elif k == ord("x"):
                ren.mirror = not ren.mirror
            elif k == ord("h"):
                hud = not hud
            elif k == ord("F"):
                full = not full
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            elif k == ord("c"):
                p = os.path.join(a.snap_dir, time.strftime("hotair_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(p, img)
                print("saved", p, flush=True)
            elif k == ord("v"):
                if rec:
                    rec.close()
                    rec = None
                    print("recording stopped", flush=True)
                else:
                    p = os.path.join(a.snap_dir, time.strftime("hotair_%Y%m%d_%H%M%S.mp4"))
                    rec = Recorder(p, img.shape[1], img.shape[0], src.fps)
                    print("recording", p, flush=True)
        if a.frames and n >= a.frames:
            break
    if rec:
        rec.close()
        time.sleep(1.0)
    src.close()
    if t_proc:
        print(f"done: {n} frames, processing {1000 * np.median(t_proc):.1f} ms median "
              f"({1 / np.median(t_proc):.0f} fps possible), noise {bos.noise:.4f} px, dropped {src.dropped}")


if __name__ == "__main__":
    main()
