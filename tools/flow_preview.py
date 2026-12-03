"""Previews of a window's BOS flow: per camera air (grey, vertical shift), heat (|shift|, inferno) and side
(camera | air) videos as ProRes 422 HQ masters + H.264 CRF 15 viewing copies, 16-bit PNG stills of the
strongest moment, and a 3-camera grid on the reference clock.

    python tools/flow_preview.py PACKAGE WINDOW [--raw-dir DIR] [--cams L C R] [--smooth 3]

Colour maps are computed in float from the float16 flow; display only (the data is the npz). The display
gain is 6 x the camera's noise_px, so noise shows at about 1/6 of full scale; frames marked unusable get a
red border.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hotair_lib import bosflow  # noqa: E402


def npz_frames(path, key):
    """Stream the frames of array `key` from a (compressed) npz one at a time, without loading it whole."""
    import zipfile
    zf = zipfile.ZipFile(path)
    fh = zf.open(key + ".npy")
    ver = np.lib.format.read_magic(fh)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dt = rd(fh)
    n = int(np.prod(shape[1:])) * dt.itemsize
    for _ in range(shape[0]):
        yield np.frombuffer(fh.read(n), dt).reshape(shape[1:])


def inferno(x):
    import matplotlib
    lut = (matplotlib.colormaps["inferno"](np.linspace(0, 1, 4096))[:, :3][:, ::-1]).astype(np.float32)
    return lut[np.clip((x * 4095).astype(np.int32), 0, 4095)]


class Writer:
    def __init__(self, base, w, h, fps):
        rate = "60000/1001" if abs(fps - 59.94) < 0.1 else "30000/1001"
        self.p = [subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr48le", "-s", f"{w}x{h}",
                                    "-r", rate, "-i", "-"] + args, stdin=subprocess.PIPE)
                  for args in (["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", base + "_master.mov"],
                               ["-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", base + ".mp4"])]

    def write(self, img):                        # img float32 BGR 0..1
        b = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16).tobytes()
        for p in self.p:
            p.stdin.write(b)

    def close(self):
        for p in self.p:
            p.stdin.close()
            p.wait()


def render(dx, dy, valid, gain):
    air = np.clip(0.5 + 0.5 * dy / gain, 0, 1)
    air[~valid] = 0
    heat = inferno(np.clip(np.hypot(dx, dy) / (1.5 * gain), 0, 1))
    heat[~valid] = 0
    return np.repeat(air[..., None], 3, -1), heat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("window")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--cams", nargs="+", default=["L", "C", "R"])
    ap.add_argument("--smooth", type=int, default=3)
    a = ap.parse_args()
    out = os.path.join(a.package, "previews", a.window)
    os.makedirs(out, exist_ok=True)
    grid = {}
    for k in a.cams:
        f = os.path.join(a.package, "flow", a.window, f"{k}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        fps = meta["fps"]
        gain = 6 * float(np.mean(z["noise_px"]))
        T = len(z["t"])
        W, H = (int(x) // int(z["scale_to_native"]) for x in z["native_size"])
        sdx, sdy, sv = npz_frames(f, "dx"), npz_frames(f, "dy"), npz_frames(f, "valid")
        src = None
        if a.raw_dir:
            srcs = bosflow.resolve_sources([dict(path=os.path.basename(s["file"]) if "file" in s else s["path"],
                                                 frame0=s["frame0"]) for s in meta["sources"]], a.raw_dir,
                                           os.path.join(os.path.dirname(os.path.abspath(a.package)), ".preview_damage_cache"), log=lambda m: None)
            src = bosflow.Sources(srcs)
        base = os.path.join(out, k)
        wa, wh = Writer(base + "_air", W, H, fps), Writer(base + "_heat", W, H, fps)
        ws = Writer(base + "_side", W, H // 2, fps) if src else None
        frames = src.read(int(z["frame_index"][0]), T) if src else iter([None] * T)
        buf, best, small = [], (-1, None), []
        for j in range(T):
            cam = next(frames)
            buf = (buf + [(next(sdx).astype(np.float32), next(sdy).astype(np.float32))])[-a.smooth:]
            dx, dy = np.mean([b[0] for b in buf], 0), np.mean([b[1] for b in buf], 0)
            v = next(sv)
            air, heat = render(dx, dy, v, gain)
            if not z["usable"][j]:
                for im in (air, heat):
                    im[:12], im[-12:], im[:, :12], im[:, -12:] = (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)
            wa.write(air)
            wh.write(heat)
            if ws:
                c = cv2.resize(cam[1].astype(np.float32) / 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
                ws.write(np.hstack([np.repeat(c[..., None], 3, -1), cv2.resize(air, (W // 2, H // 2), interpolation=cv2.INTER_AREA)]))
            score = float(np.percentile(np.abs(cv2.GaussianBlur(dy, (0, 0), 10))[v], 99.9)) if v.any() else 0
            if score > best[0] and z["usable"][j]:
                best = (score, j, air, heat)
            small.append((cv2.resize(air, (960, 540), interpolation=cv2.INTER_AREA) * 65535).astype(np.uint16))
        for w in (wa, wh) + ((ws,) if ws else ()):
            w.close()
        _, jb, air, heat = best
        cv2.imwrite(base + f"_air_best_t{z['t'][jb]:.2f}.png", (air * 65535 + 0.5).astype(np.uint16))
        cv2.imwrite(base + f"_heat_best_t{z['t'][jb]:.2f}.png", (heat * 65535 + 0.5).astype(np.uint16))
        grid[k] = (z["t"], small)
        print(f"  {k}: {T} frames, gain {gain:.3f} px, best t {z['t'][jb]:.2f} s", flush=True)
    if len(grid) > 1:                                # 3-camera grid at the slowest camera's frame times
        ks = [k for k in ("L", "C", "R") if k in grid]
        tref = min((grid[k][0] for k in ks), key=len)
        fps_g = 29.97 if np.median(np.diff(tref)) > 0.025 else 59.94
        w = Writer(os.path.join(out, "grid_" + "".join(ks)), 960 * len(ks), 540, fps_g)
        for t in tref:
            w.write(np.hstack([grid[k][1][int(np.argmin(np.abs(grid[k][0] - t)))] for k in ks]).astype(np.float32) / 65535)
        w.close()


if __name__ == "__main__":
    main()
