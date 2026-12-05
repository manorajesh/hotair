"""Synced three-camera 2D BOS triptych (L | C | R) from bos2d_video.py outputs, on the reference clock.

Output at camera C's frame rate (29.97): for each C frame, the L and R frames nearest in reference time (|dt| <= half a
frame of theirs); nothing is interpolated. Each panel 1280 x 720 (scaled from 3840 x 2160), labelled.

usage: bos2d_triptych.py VIDEO_DIR WINDOW   (reads VIDEO_DIR/WINDOW/WINDOW_{L,C,R}_full.mp4 + .json)
"""
import json, subprocess, sys
import numpy as np, cv2

d, w = sys.argv[1], sys.argv[2]
PW, PH = 1280, 720
cams = {}
for c in ("L", "C", "R"):
    m = json.load(open(f"{d}/{w}/{w}_{c}.json"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{d}/{w}/{w}_{c}_full.mp4", "-vf", f"scale={PW}:{PH}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, PH, PW, 3)
    cams[c] = (np.asarray(m["t_ref"]), fr, m["fps"])
    print(c, len(fr), "frames", flush=True)
tC, frC, fpsC = cams["C"]
out = f"{d}/{w}/{w}_triptych_LCR.mp4"
ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * PW}x{PH}",
                       "-r", f"{fpsC:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
names = {"L": "stage left", "C": "centre", "R": "stage right"}
n_written = 0
for k, tt in enumerate(tC):
    panels = []
    for c in ("L", "C", "R"):
        t, fr, fps = cams[c]
        j = int(np.argmin(np.abs(t - tt)))
        if abs(t[j] - tt) > 0.5 / fps + 1e-6 or j >= len(fr):
            p = np.zeros((PH, PW, 3), np.uint8)
        else:
            p = fr[j].copy()
        cv2.putText(p, f"{c} ({names[c]})", (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (150, 150, 150), 2, cv2.LINE_AA)
        panels.append(p)
    img = np.hstack(panels)
    cv2.putText(img, f"t = {tt:.2f} s", (3 * PW - 230, PH - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 150, 150), 2, cv2.LINE_AA)
    ff.stdin.write(img.tobytes()); n_written += 1
    if k == len(tC) // 2:
        cv2.imwrite(f"{d}/{w}/{w}_triptych_LCR.png", img[..., ::-1])
ff.stdin.close(); ff.wait()
print("wrote", out, n_written, "frames")
