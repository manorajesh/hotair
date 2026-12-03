import sys, json, numpy as np
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
cal = json.load(open("/Users/mano/code/hotair/local/garage/out/calibration.json"))
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json")); board = make_board(cfg["charuco"])
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
fps = {"L": 60000/1001, "C": 30000/1001, "R": 60000/1001}
for k, d in dense.items():
    tr = rigcal.Tracks(d, fps[k]); K = np.array(cal["cameras"][k]["K"])
    rows = []
    for n, x in enumerate(tr.t):
        if x < 98 or x > 126: continue
        r = tr.exact(x, 1e-3)
        if not r or len(r[0]) < 10: continue
        R, t, e = rigcal.board_pose(r[1], r[0], K, board)
        rows.append((x, np.linalg.norm(t), r[2], e))
    rows = np.array(rows)
    bins = {}
    for x, z, sp, e in rows: bins.setdefault(int(x), []).append((z, sp, e))
    print(k, " ".join(f"{b}s:{np.median([q[0] for q in v]):.2f}m/{np.median([q[1] for q in v]):.0f}px/s/n{len(v)}" for b, v in sorted(bins.items())))
