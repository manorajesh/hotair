"""Person visual hull per web-volume frame, from the raw clips: a voxel is the person if >= 2 cameras see it against
their board and every camera that does sees the person there (dark against the empty board). Out: sil.npy (frames, nz, ny, nx) bool."""
import json, os, subprocess, sys
import numpy as np, cv2
W = sys.argv[1]
PKG = os.environ.get("PKG", "/Users/mano/code/hotair/local/garage/build/hotair_capture_2026-12-02")
RAW = os.path.expanduser(os.environ.get("RAW", "~/Downloads/clips-hot-air-v2"))
VOL = os.path.join(os.path.expanduser(os.environ.get("SITE", "~/code/mano.raje.sh")), f"public/hotair/breath/vol/{W}")
J = lambda p: json.load(open(os.path.join(PKG, p)))
cams, offs, clips = J("calib/cameras.json")["cameras"], J("sync/offsets.json")["takes"], J("raw_clips.json")["clips"]
m = json.load(open(f"{VOL}/vol.json"))
ref_t = float(np.load(f"{PKG}/flow/{W}/C.npz")["ref_t"][0])
S = 8                                                    # work at 480 x 270
w, h = 3840 // S, 2160 // S

def grab(cam, t_ref, dur, fps_out=None):
    tc = t_ref + offs[cam]["offset_s"]
    f = [c for c in clips if c["camera"] == cam and c["recording"] == "takes" and c["start_on_camera_timeline_s"] <= tc][-1]
    vf = f"scale={w}:{h}:flags=area,format=gray"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{tc - f['start_on_camera_timeline_s']:.4f}", "-i", os.path.join(RAW, f["filename"]),
           "-t", f"{dur:.4f}", "-vf", vf, "-f", "rawvideo", "-"]
    b = subprocess.run(cmd, capture_output=True).stdout
    a = np.frombuffer(b, np.uint8)
    return a[: len(a) // (w * h) * w * h].reshape(-1, h, w).astype(np.float32), eval(f["fps"])

# voxel centres (world = C's frame)
lo, hi = np.array(m["min"]), np.array(m["max"])
xs, ys, zs = (np.linspace(lo[i], hi[i], n) for i, n in enumerate((m["nx"], m["ny"], m["nz"])))
Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
P = np.stack([X, Y, Z], -1).reshape(-1, 3)
times = np.array(m["t"])
seen_n = np.zeros(len(P), np.int8)
person_all = np.ones((len(times), len(P)), bool)
for k, c in cams.items():
    R, t = np.array(c["R"]), np.array(c["t"])
    q = P @ R.T + t
    u = (c["fx"] * q[:, 0] / q[:, 2] + c["cx"]) / S
    v = (c["fy"] * q[:, 1] / q[:, 2] + c["cy"]) / S
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inimg = (q[:, 2] > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ref = np.median(grab(k, ref_t, 1.0)[0][::4], 0)
    rb = cv2.GaussianBlur(ref, (0, 0), 2)
    lit = (rb > 0.35 * np.percentile(rb, 99)).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(lit)
    big = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    cnt, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    board = np.zeros((h, w), np.uint8)
    cv2.fillPoly(board, [cv2.convexHull(np.vstack(cnt))], 1)
    board = cv2.erode(board, np.ones((5, 5), np.uint8)).astype(bool)
    on_board = np.zeros(len(P), bool)
    on_board[inimg] = board[vi[inimg], ui[inimg]]
    seen_n += on_board
    fr, fps = grab(k, times[0] - 0.05, times[-1] - times[0] + 0.3)
    t_fr = times[0] - 0.05 + np.arange(len(fr)) / fps
    for i, tt in enumerate(times):
        f = cv2.GaussianBlur(fr[int(np.argmin(np.abs(t_fr - tt)))], (0, 0), 2)
        pm = f < 0.45 * rb
        pm = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        isp = np.zeros(len(P), bool)
        isp[inimg] = pm[vi[inimg], ui[inimg]]
        person_all[i] &= ~on_board | isp              # carve where this camera sees the empty board
    print(k, "board px", board.sum(), "frames", len(fr), flush=True)
sil = person_all & (seen_n >= 2)[None]
OUTD = os.environ.get("SIL_DIR", f"/Users/mano/code/hotair/local/garage/3d/{W}").replace("{W}", W)
os.makedirs(OUTD, exist_ok=True)
np.save(f"{OUTD}/sil.npy", np.packbits(sil, axis=1))
print(W, "person voxels per frame (median)", int(np.median(sil.sum(1))), "of", len(P))
