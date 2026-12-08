"""1920x1920 quad of one moment (burst, 331.0-334.2 s, reference clock, 30 fps), no text:
TL camera L raw | TR camera L schlieren (BOS) | BL 3D field (v3, camera L's view) | BR path-traced SIMULATED detail,
red/cyan anaglyph (red = left eye, overall offset removed). Loops through a short fade to black."""
import subprocess, sys
import numpy as np, cv2
sys.path.insert(0, "/home/bogo/code/hotair/tools"); from dim_head import mask
P = "/home/bogo/hotair_work/runs/process"; G = "/home/bogo/hotair_work/runs/gas/pt_long22"; OUT = sys.argv[1]


def read(path, W, H):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, H, W, 3)


raw = read(f"{P}/s12/raw.mp4", 1920, 1080); bos = read(f"{P}/s12/bos.mp4", 1920, 1080)          # t = 330.6 + k/30
v3 = read(f"{P}/quad/v3_mono.mp4", 960, 960)                                                     # t = 331.0 + k/30
pt = read(f"{G}/long22_pathtraced_anaglyph_fixed_redLEFT.mp4", 1920, 1080)                       # t = 330.3 + k/30
n = min(len(v3), len(raw) - 12, len(pt) - 21); print("frames", n, len(raw), len(v3), len(pt))
sq = lambda im: cv2.resize(im, (960, 960), interpolation=cv2.INTER_AREA if im.shape[0] > 960 else cv2.INTER_CUBIC)
frames = []
for k in range(n):
    tl = sq(raw[12 + k][230:770, 0:540]); tr = sq(bos[12 + k][230:770, 0:540])
    tr = (tr * (1 - 0.65 * mask(tr, 3000))[..., None]).astype(np.uint8)       # dim the speaker silhouette
    bl = v3[k]; br = sq(pt[21 + k][:, 420:1500])
    br = (br * (1 - 0.65 * mask(br, 3000))[..., None]).astype(np.uint8)
    frames.append(np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]))
f = 6
for k in range(f):                                       # fade through black at the loop point
    w = (k + 1) / (f + 1)
    frames[k] = (frames[k] * w).astype(np.uint8); frames[-1 - k] = (frames[-1 - k] * w).astype(np.uint8)


def write(path, fr, dup=1):
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1920", "-r", "30", "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                          stdin=subprocess.PIPE)
    for x in fr:
        for _ in range(dup):
            ff.stdin.write(x.tobytes())
    ff.stdin.close(); ff.wait()


write(f"{OUT}.mp4", frames); write(f"{OUT}_halfspeed.mp4", frames, dup=2)
