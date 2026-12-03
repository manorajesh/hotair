import sys, json, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json"))
board = make_board(cfg["charuco"]); size = (3840, 2160)
allc = board.getChessboardCorners().astype(np.float64)
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
fps = {"L": 60000/1001, "C": 30000/1001, "R": 60000/1001}
fn = {"L": 11231, "C": 36161, "R": 11231}
for k, d in dense.items():
    tr = rigcal.Tracks(d, fps[k])
    vs, last = [], -1
    for x in tr.t:
        r = tr.exact(x, 1e-3)
        if r and r[2] < 100 and len(r[0]) >= 16 and x - last > 0.2:
            vs.append((x, r[1].astype(np.float32), r[0])); last = x
    hr = []
    for _, c, ids in vs:
        Hm, _ = cv2.findHomography(allc[ids][:, :2], c, 0)
        p = cv2.perspectiveTransform(allc[ids][:, :2].reshape(-1, 1, 2), Hm).reshape(-1, 2)
        hr.append(np.sqrt(np.mean(np.sum((p - c) ** 2, 1))))
    cen = np.array([c.mean(0) for _, c, _ in vs])
    print(f"\n{k}: {len(vs)} slow views; homography rms median {np.median(hr):.2f} px (p90 {np.percentile(hr,90):.2f}); "
          f"board centres span x {cen[:,0].min():.0f}-{cen[:,0].max():.0f}, y {cen[:,1].min():.0f}-{cen[:,1].max():.0f}")
    obj = [allc[ids].astype(np.float32) for _, _, ids in vs]; img = [c for _, c, _ in vs]
    base = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3
    for name, fl in (("f only", base | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2), ("f+k1", base | cv2.CALIB_FIX_K2), ("f+k1+k2", base)):
        rms, K, D, *_ = cv2.calibrateCamera(obj, img, size, rigcal.K_of(fn[k], size), np.zeros(5), flags=fl)
        print(f"  {name:8}: rms {rms:.2f} px, f {K[0,0]:.0f}, k1 {D.ravel()[0]:+.4f} k2 {D.ravel()[1]:+.3f}"
              + (f"  (radial at x=1920 px: {D.ravel()[0]*(1920/K[0,0])**2*1920:+.1f} px)" if name != "f only" else ""))
    for s in (0.98, 0.99, 1.0, 1.01, 1.02):
        o2 = [o * np.float32([s, 1, 1]) for o in obj]
        rms, K, D, *_ = cv2.calibrateCamera(o2, img, size, rigcal.K_of(fn[k], size), np.zeros(5), flags=base | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2)
        print(f"  board x-scale {s:.2f}: rms {rms:.2f}")
