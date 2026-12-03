import sys, json, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
from hotair_lib.timeline import Timeline
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json"))
board = make_board(cfg["charuco"]); allc = board.getChessboardCorners().astype(np.float64)
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
fps = {"L": 60000/1001, "C": 30000/1001, "R": 60000/1001}
det = rigcal.detector(board); clahe = cv2.createCLAHE(3.0, (8, 8)); lut = (255*(np.arange(256)/255.0)**2.0).astype(np.uint8)
def hrms(c, ids):
    Hm, _ = cv2.findHomography(allc[ids][:, :2], c, 0)
    p = cv2.perspectiveTransform(allc[ids][:, :2].reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return np.sqrt(np.mean(np.sum((p - c) ** 2, 1)))
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.005)
for k, d in dense.items():
    tr = rigcal.Tracks(d, fps[k]); tl = Timeline([cfg["clips_dir"] + "/" + cfg["cameras"][k]["calib"][0]])
    picks, last = [], -1
    for n, x in enumerate(tr.t):
        r = tr.exact(x, 1e-3)
        if r and r[2] < 100 and len(r[0]) >= 16 and x - last > 1.0:
            picks.append(tr.fi[n]); last = x
    picks = picks[:10]
    res = {}
    for fi in picks:
        full = tl.frame_at(fi / tl.fps)
        h, w = full.shape
        small = cv2.resize(full, (1920, 1080), interpolation=cv2.INTER_AREA)
        best = None
        for img in (small, clahe.apply(small), cv2.LUT(small, lut)):
            cc, ci, _, _ = det.detectBoard(img)
            if ci is not None and (best is None or len(ci) > len(best[1])):
                best = (cc.reshape(-1, 2) * 2, ci.ravel())
        c0, ids = best
        res.setdefault("1920 only", []).append(hrms(c0, ids))
        for win in (7, 15, 25, 40):
            c = c0.astype(np.float32).reshape(-1, 1, 2).copy()
            cv2.cornerSubPix(full, c, (win, win), (-1, -1), crit)
            res.setdefault(f"4K win {win}", []).append(hrms(c.reshape(-1, 2), ids))
        # refine on a blurred 4K frame (helps soft, noisy corners)
        fb = cv2.GaussianBlur(full, (0, 0), 3)
        c = c0.astype(np.float32).reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(fb, c, (25, 25), (-1, -1), crit)
        res.setdefault("4K blur3 win25", []).append(hrms(c.reshape(-1, 2), ids))
    print(k, " | ".join(f"{n}: {np.median(v):.2f} (max {np.max(v):.2f})" for n, v in res.items()))
