"""Fix a red/cyan anaglyph's overall parallax (horizontal image translation) and/or swap it for reversed glasses.

Measures the red-vs-cyan horizontal offset (block matching over the frame's non-black content, median over sampled
frames), shifts the red channel by it so the subject sits at the screen plane, and writes:
  OUT_redLEFT.mp4   standard glasses (red over the left eye), colour as rendered
  OUT_redRIGHT.mp4  reversed glasses (red over the right eye): red <- right eye's luminance, cyan <- left eye (greyscale)

usage: anaglyph_fix.py IN.mp4 OUT_PREFIX [--shift PX]   (red is the left eye in IN)
"""
import argparse, json, subprocess
import numpy as np


def frames(p, W, H, ss=None, n=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(ss)] if ss is not None else []) + ["-i", p] + (["-frames:v", str(n)] if n else []) + \
          ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    while True:
        b = pr.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    pr.wait()


def offset(f):
    R = f[..., 0].astype(np.float32); C = f[..., 1].astype(np.float32)
    best = (-2, 0)
    for d in range(-100, 101):
        a = R[:, 100:-100]; b = np.roll(C, d, 1)[:, 100:-100]
        m = (a > 6) | (b > 6)
        if m.sum() < 1000:
            return None
        aa, bb = a[m] - a[m].mean(), b[m] - b[m].mean()
        e = (aa * bb).mean() / (aa.std() * bb.std() + 1e-6)
        if e > best[0]:
            best = (e, d)
    return best[1]                                   # red(x) ~ cyan(x - d): red is d px to the right


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--shift", type=int, default=None)
    a = ap.parse_args()
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height,r_frame_rate:format=duration", "-of", "json", a.inp], capture_output=True, text=True).stdout)
    W, H, fps = pr["streams"][0]["width"], pr["streams"][0]["height"], pr["streams"][0]["r_frame_rate"]; dur = float(pr["format"]["duration"])
    if a.shift is None:
        ds = [offset(next(frames(a.inp, W, H, ss=t, n=1))) for t in np.linspace(0.2, dur - 0.2, 7)]
        ds = [d for d in ds if d is not None]; print("measured offsets", ds); d = int(round(np.median(ds)))
    else:
        d = a.shift
    print("shifting red by", -d, "px")
    enc = lambda name: subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", fps,
                                         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p",
                                         "-movflags", "+faststart", f"{a.out}_{name}.mp4"], stdin=subprocess.PIPE)
    eL, eR = enc("redLEFT"), enc("redRIGHT")
    for f in frames(a.inp, W, H):
        g = f.copy(); g[..., 0] = np.roll(f[..., 0], -d, 1)
        if d > 0:
            g[:, W - d:, 0] = 0
        elif d < 0:
            g[:, :-d, 0] = 0
        eL.stdin.write(g.tobytes())
        left = g[..., 0]; right = (0.8 * g[..., 1].astype(np.float32) + 0.2 * g[..., 2]).astype(np.uint8)
        eR.stdin.write(np.stack([right, left, left], -1).tobytes())
    for e in (eL, eR):
        e.stdin.close(); e.wait()


if __name__ == "__main__":
    main()
