import sys, json, pickle, numpy as np
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
d = pickle.load(open("/Users/mano/code/hotair/local/garage/out/calibration_fit.pkl", "rb"))
r = d["r"]
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
tr = {k: rigcal.Tracks(v, 60000/1001 if k != "C" else 30000/1001) for k, v in dense.items()}
print("view time | per-cam rms | speeds | n corners")
for i, (t, v) in enumerate(r["views"]):
    sp = {k: (tr[k].at(t) or (0,0,np.nan))[2] for k in v}
    print(f"{t:7.2f} | " + " ".join(f"{k}:{r['per_view'][i][k]:5.2f}" for k in v) + " | " +
          " ".join(f"{k}:{sp[k]:4.0f}" for k in v) + " | " + " ".join(f"{k}:{len(v[k][0])}" for k in v))
