"""Dim the speaker's silhouette in a finished video (post-process; the volumes are gone).

The head/hull is drawn in neutral grey; the breath is always tinted (peach / lavender / cream). Mask = low-chroma pixels
in the grey range, in connected blobs of at least --min_area px (so captions and specks are left alone), grown a little
and feathered; those pixels are scaled by --k. Breath in front of the head is tinted, so it stays.

usage: dim_head.py IN.mp4 OUT.mp4 [--k 0.35] [--min_area 1500] [--crf 15] [--start F --ramp N]
"""
import argparse, json, subprocess
import numpy as np, cv2


def mask(img, min_area, chroma=16, vlo=18, vhi=175):
    mx = img.max(-1).astype(np.int16); mn = img.min(-1).astype(np.int16)
    m = ((mx - mn) < chroma) & (mx > vlo) & (mx < vhi)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = np.zeros(n, bool); big[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    m = big[lab].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--k", type=float, default=0.35); ap.add_argument("--min_area", type=int, default=1500)
    ap.add_argument("--crf", type=int, default=15); ap.add_argument("--preset", default="medium")
    ap.add_argument("--start", type=int, default=0, help="leave frames before this untouched (e.g. a raw camera stage)")
    ap.add_argument("--ramp", type=int, default=0, help="frames over which the dimming eases in after --start")
    a = ap.parse_args()
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
                                    "-of", "json", a.inp], capture_output=True, text=True).stdout)["streams"][0]
    W, H, fps = pr["width"], pr["height"], pr["r_frame_rate"]
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", a.inp, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", fps, "-i", "-",
                            "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            a.out], stdin=subprocess.PIPE)
    i = 0
    while True:
        b = dec.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        img = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        s = 0.0 if i < a.start else min(1.0, (i - a.start + 1) / max(1, a.ramp))
        if s > 0:
            al = mask(img, a.min_area) * s
            img = (img * (1 - (1 - a.k) * al)[..., None]).astype(np.uint8)
        enc.stdin.write(img.tobytes()); i += 1
    enc.stdin.close(); enc.wait(); dec.wait()


if __name__ == "__main__":
    main()
