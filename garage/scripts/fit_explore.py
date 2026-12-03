import sys, json, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json"))
board = make_board(cfg["charuco"]); size = (3840, 2160); A = cfg["anchor"]
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
fps = {"L": 60000/1001, "C": 30000/1001, "R": 60000/1001}
tr = {k: rigcal.Tracks(d, fps[k]) for k, d in dense.items()}
f_nom = {k: c["lens_mm"]/c["sensor_width_mm"]*3840 for k, c in cfg["cameras"].items()}
for k, t in tr.items():
    sp = [t.at(x)[2] for x in t.t[::10] if t.at(x)]
    print(f"{k}: {len(t.t)} frames with board; speed px/s p10/p50/p90 {np.percentile(sp,[10,50,90]).round(0)}")
# per-camera focal-only on slow frames
f0 = dict(f_nom)
for k in ("L", "R"):
    vs = []
    last = -1
    for x in tr[k].t:
        r = tr[k].exact(x, 1e-3)
        if r and r[2] < 80 and len(r[0]) >= 12 and x - last > 0.25:
            vs.append((x, r[1].astype(np.float32), r[0])); last = x
    fo = rigcal.focal_only(vs, board, size, f_nom[k])
    f0[k] = fo["f"]
    print(f"{k}: focal-only {fo['f']:.0f} px ({fo['f']/f_nom[k]:.3f} x nominal), rms {fo['rms']:.2f}, {len(fo['views'])} views")
times = tr[A].t
K0 = {k: rigcal.K_of(f0[k], size) for k in tr}
# delay search per pair (stereo rms, intrinsics fixed, C nominal)
best = {}
for k in ("L", "R"):
    rows = []
    for d in np.arange(-0.030, 0.0301, 0.0025):
        v = [x for x in rigcal.views_at({A: tr[A], k: tr[k]}, A, times, {k: d}, 250) if A in x[1] and k in x[1]]
        sel = []
        for x in v:
            if not sel or x[0] - sel[-1][0] > 0.2: sel.append(x)
        allc = board.getChessboardCorners().astype(np.float32)
        obj, pa, pb = [], [], []
        for _, vv in sel:
            com = np.intersect1d(vv[A][0], vv[k][0])
            if len(com) < 8: continue
            ia = {i: n for n, i in enumerate(vv[A][0])}; ib = {i: n for n, i in enumerate(vv[k][0])}
            obj.append(allc[com]); pa.append(np.float32([vv[A][1][ia[i]] for i in com])); pb.append(np.float32([vv[k][1][ib[i]] for i in com]))
        rms = cv2.stereoCalibrate(obj, pa, pb, K0[A], rigcal.Z5, K0[k], rigcal.Z5, size, flags=cv2.CALIB_FIX_INTRINSIC)[0]
        rows.append((d, rms, len(obj)))
    print(k, " ".join(f"{d*1000:+.1f}ms:{r:.2f}({n})" for d, r, n in rows))
    best[k] = min(rows, key=lambda x: x[1])[0]
print("delays", best)
json.dump(dict(f0=f0, delays=best), open("/Users/mano/code/hotair/local/garage/out/fit_init.json", "w"))
