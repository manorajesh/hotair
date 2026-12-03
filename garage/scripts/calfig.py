import os, sys, json, pickle, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
os.environ["HOTAIR_DAMAGE_JSON"] = "/Users/mano/code/hotair/local/garage/out/damage.json"
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
from hotair_lib.timeline import Timeline
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/Users/mano/code/hotair/local/garage/out/"
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json")); board = make_board(cfg["charuco"])
cal = json.load(open(O + "calibration.json")); fit = pickle.load(open(O + "calibration_fit.pkl", "rb"))
r = fit["r"]; allc = board.getChessboardCorners().astype(np.float64)
S = json.load(open(O + "sync.json"))["calib"]
# 1. detections: per camera, the view with the most cameras + a far view, detected (green) vs reprojected (red)
tiles = []
best = max(range(len(r["views"])), key=lambda i: (len(r["views"][i][1]), -max(r["per_view"][i].values())))
for k in "LCR":
    c = cal["cameras"][k]; K = np.array(c["K"]); R = np.array(c["R"]); t = np.array(c["t"])
    tl = Timeline([cfg["clips_dir"] + "/" + cfg["cameras"][k]["calib"][0]])
    cand = [i for i in range(len(r["views"])) if k in r["views"][i][1]]
    i = best if k in r["views"][best][1] else cand[len(cand) // 2]
    tv, v = r["views"][i]
    img = cv2.cvtColor(tl.frame_at(tv + S[k]["offset_s"]), cv2.COLOR_GRAY2BGR)
    B = r["board_poses"][i]; Rb = cv2.Rodrigues(B[:3])[0]
    ids, xy = v[k]
    X = allc[ids] @ Rb.T + B[3:]; Y = X @ R.T + t; P = (Y @ K.T)[:, :2] / Y[:, 2:3]
    for (a, b), (pa, pb) in zip(xy, P):
        cv2.circle(img, (int(a), int(b)), 9, (0, 255, 0), 3); cv2.drawMarker(img, (int(pa), int(pb)), (0, 0, 255), cv2.MARKER_CROSS, 22, 3)
    x0, y0 = xy.min(0).astype(int) - 150; x1, y1 = xy.max(0).astype(int) + 150
    crop = img[max(0, y0):y1, max(0, x0):x1]
    crop = cv2.resize(crop, (900, int(900 * crop.shape[0] / crop.shape[1])))
    cv2.putText(crop, f"{k} t={tv:.2f}s view rms {r['per_view'][i][k]:.2f}px  (green detected, red reprojected)", (10, 30), 0, 0.7, (0, 255, 255), 2)
    # far view
    fp = fit["far"][k]; x = fp[len(fp) // 2]
    full = cv2.cvtColor(tl.frame_at(x[0] + S[k]["offset_s"]), cv2.COLOR_GRAY2BGR)
    P2, _ = cv2.projectPoints(allc, cv2.Rodrigues(x[1])[0], x[2], K, np.zeros(5))
    for p in P2.reshape(-1, 2): cv2.circle(full, (int(p[0]), int(p[1])), 12, (0, 0, 255), 4)
    full = cv2.resize(full, (900, 506))
    cv2.putText(full, f"{k} background board pose t={x[0]:.1f}s ({len(fp)} views)", (10, 30), 0, 0.7, (0, 255, 255), 2)
    h = max(crop.shape[0], 506)
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    tiles.append(np.hstack([pad(crop), pad(full)]))
W = max(t_.shape[1] for t_ in tiles)
cv2.imwrite(O + "calibration_detections.png", np.vstack(tiles))
# 2. top-down rig (x-z), side view (z-y)
col = {"L": "#257de0", "C": "#f47230", "R": "#00b894"}
fig, ax = plt.subplots(1, 1, figsize=(9, 9))
X = np.array([0, 0, 6.06])
for k, c in cal["cameras"].items():
    R = np.array(c["R"]); o = np.array(c["centre_world_m"]); K = np.array(c["K"])
    half = np.arctan(1920 / K[0, 0])
    bp = c["background_plane"]; pn = np.array(bp["normal_world"]); pp = np.array(bp["point_world_m"])
    ends = []
    for s in (-1, 1):
        d = R.T @ np.array([s * np.tan(half), 0, 1]); d /= np.linalg.norm(d)
        sB = pn @ (pp - o) / (pn @ d); e = o + sB * d; ends.append(e)
        ax.plot([o[0], e[0]], [o[2], e[2]], color=col[k], lw=1, alpha=0.6)
    ends = np.array(ends)
    ax.plot(ends[:, 0], ends[:, 2], color=col[k], lw=5, solid_capstyle="butt")
    ax.plot(o[0], o[2], "o", color=col[k], ms=10)
    ax.annotate(f"{k}  f={c['focal_mm_equiv']:.0f} mm", (o[0], o[2]), xytext=(8, -14), textcoords="offset points", fontsize=10)
    ax.annotate(f"{k}'s dot board", ends.mean(0)[[0, 2]], xytext=(6, 6), textcoords="offset points", fontsize=9, color="#555")
ax.plot(X[0], X[2], "k+", ms=14, mew=2); ax.annotate("axes cross (speaker's mark)", (X[0], X[2]), xytext=(10, -4), textcoords="offset points", fontsize=9)
ax.set_aspect("equal"); ax.set_xlabel("x (m, right in C's view)"); ax.set_ylabel("z (m, along C's axis)")
ax.set_title("Rig from above (calibrated): cameras, fields of view, background boards", loc="left", fontsize=11)
ax.grid(color="#e4e4e4"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
fig.tight_layout(); fig.savefig(O + "rig_topdown.png", dpi=110)
print("ok")
