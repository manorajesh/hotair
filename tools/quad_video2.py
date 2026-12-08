"""1920x1920 quad, burst 331.0-334.2 s, cycling the three cameras (L -> C -> R, cross-faded), no text:
TL camera raw (full-height crop, zoomed out) | TR its schlieren | BL 3D field (v3) from that camera's viewpoint |
BR path-traced SIMULATED detail, anaglyph (red = left eye). Silhouettes dimmed. Loops through a short fade."""
import subprocess, sys
import numpy as np, cv2
sys.path.insert(0, "/home/bogo/code/hotair/tools"); from dim_head import mask
P = "/home/bogo/hotair_work/runs/process"; G = "/home/bogo/hotair_work/runs/gas/pt_long22"; OUT = sys.argv[1]


def read(path, W, H):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, H, W, 3)


raw = read(f"{P}/s12/raw.mp4", 1920, 1080); bos = read(f"{P}/s12/bos.mp4", 1920, 1080)          # t = 330.6 + k/30
pt = read(f"{G}/long22_pathtraced_anaglyph_fixed_redLEFT.mp4", 1920, 1080)                       # t = 330.3 + k/30
v3 = {"L": read(f"{P}/quad/v3_mono.mp4", 960, 960), "C": read(f"{P}/quad/v3_C_mono.mp4", 960, 960),
      "R": read(f"{P}/quad/v3_R_mono.mp4", 960, 960)}
n = min(min(len(v) for v in v3.values()), len(raw) - 12, len(pt) - 21)


def fit(panel):                                          # 640x1080 panel -> 569x960, centred in a 960x960 square
    im = cv2.resize(panel, (569, 960), interpolation=cv2.INTER_AREA); o = np.zeros((960, 960, 3), np.uint8)
    o[:, 195:195 + 569] = im; return o


segs = []
for ci, c in enumerate(("L", "C", "R")):
    fr = []
    for k in range(n):
        tl = fit(raw[12 + k][:, 640 * ci:640 * (ci + 1)]); tr = fit(bos[12 + k][:, 640 * ci:640 * (ci + 1)])
        tr = (tr * (1 - 0.65 * mask(tr, 3000))[..., None]).astype(np.uint8)
        br = cv2.resize(pt[21 + k][:, 420:1500], (960, 960), interpolation=cv2.INTER_AREA)
        br = (br * (1 - 0.65 * mask(br, 3000))[..., None]).astype(np.uint8)
        fr.append(np.vstack([np.hstack([tl, tr]), np.hstack([v3[c][k], br])]))
    segs.append(fr)
X = 12; frames = list(segs[0])
for s in segs[1:]:
    for j in range(X):
        w = (j + 1) / (X + 1); frames[-X + j] = (frames[-X + j] * (1 - w) + s[j] * w).astype(np.uint8)
    frames += s[X:]
f = 6
for k in range(f):
    w = (k + 1) / (f + 1); frames[k] = (frames[k] * w).astype(np.uint8); frames[-1 - k] = (frames[-1 - k] * w).astype(np.uint8)
print(len(frames), "frames")


def write(path, fr, dup=1):
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1920", "-r", "30", "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                          stdin=subprocess.PIPE)
    for x in fr:
        for _ in range(dup):
            ff.stdin.write(x.tobytes())
    ff.stdin.close(); ff.wait()


write(f"{OUT}.mp4", frames); write(f"{OUT}_halfspeed.mp4", frames, dup=2)
