"""Process video, stage 4: the field's training snapshots (one rendered frame each, snap_###_mono.png) cross-faded in
order, then the finished field playing (playback_mono.mp4), into DIR/training.mp4 (30 fps, no text).

usage: process_training.py DIR [--hold 3] [--fade 4] [--last_hold 10]
"""
import argparse, glob, subprocess
import numpy as np, cv2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--hold", type=int, default=3)
    ap.add_argument("--fade", type=int, default=4); ap.add_argument("--last_hold", type=int, default=10)
    ap.add_argument("--min_change", type=float, default=0.6, help="mean |difference| (0-255) for a snapshot to be shown")
    a = ap.parse_args(); D = a.dir
    snaps = [cv2.imread(f) for f in sorted(glob.glob(f"{D}/snap_*_mono.png"))]
    # drop snapshots that look the same as the last one kept (the first steps, while the field is still ~0)
    kept = [snaps[0]]
    for i in range(1, len(snaps)):
        if i == len(snaps) - 1 or np.abs(snaps[i].astype(np.int16) - kept[-1]).mean() > a.min_change:
            kept.append(snaps[i])
    print(f"{len(kept)} of {len(snaps)} snapshots differ visibly")
    snaps = kept
    H, W = snaps[0].shape[:2]
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30",
                           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
                           f"{D}/training.mp4"], stdin=subprocess.PIPE)
    n = 0
    for i, s in enumerate(snaps):
        for _ in range(a.hold if i < len(snaps) - 1 else a.last_hold):
            ff.stdin.write(s.tobytes()); n += 1
        if i < len(snaps) - 1:
            for k in range(a.fade):
                w = (k + 1) / (a.fade + 1)
                ff.stdin.write((s * (1 - w) + snaps[i + 1] * w).astype(np.uint8).tobytes()); n += 1
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{D}/playback_mono.mp4", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                       capture_output=True).stdout
    pb = np.frombuffer(p, np.uint8).reshape(-1, H, W, 3)
    for k, f in enumerate(pb):
        if k < a.fade:                                       # same view and time as the last snapshot: a short blend
            w = (k + 1) / (a.fade + 1); f = (snaps[-1] * (1 - w) + f * w).astype(np.uint8)
        ff.stdin.write(f.tobytes()); n += 1
    ff.stdin.close(); ff.wait()
    print(f"wrote {D}/training.mp4: {len(snaps)} snapshots + {len(pb)} playback frames = {n} frames ({n / 30:.1f} s)")


if __name__ == "__main__":
    main()
