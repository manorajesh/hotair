import os, sys, json, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
os.environ["HOTAIR_DAMAGE_JSON"] = "/Users/mano/code/hotair/local/garage/out/damage.json"
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
from hotair_lib.timeline import Timeline
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json")); board = make_board(cfg["charuco"])
allc = board.getChessboardCorners().astype(np.float64)
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
def hr(c, ids):
    Hm, _ = cv2.findHomography(allc[ids][:, :2], c, 0)
    p = cv2.perspectiveTransform(allc[ids][:, :2].reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return np.sqrt(np.mean(np.sum((p - c) ** 2, 1)))
for k, d in dense.items():
    tl = Timeline([cfg["clips_dir"] + "/" + cfg["cameras"][k]["calib"][0]])
    sel = [x for x in d if len(x[2]) >= 20][::max(1, len(d) // 15)][:15]
    res = {"1920": [], "w7": [], "w11": [], "w15": []}
    for t, c, ids, fi in sel:
        full = next(tl.read(fi, 1))
        res["1920"].append(hr(c, ids))
        for w in (7, 11, 15):
            c2, mv = rigcal.refine_native(full, c, win=w)
            res[f"w{w}"].append(hr(c2, ids))
    print(k, " | ".join(f"{n}: median {np.median(v):.3f} p90 {np.percentile(v, 90):.3f}" for n, v in res.items()))
