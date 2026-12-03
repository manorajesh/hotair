import sys, json, numpy as np
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
for k, d in dense.items():
    same = 0; pairs = 0; where = []
    for a, b in zip(d, d[1:]):
        if b[3] - a[3] != 1: continue
        ma = dict(zip(a[2].tolist(), a[1])); mb = dict(zip(b[2].tolist(), b[1]))
        com = [i for i in ma if i in mb]
        if len(com) < 6: continue
        pairs += 1
        if np.max([np.abs(ma[i] - mb[i]).max() for i in com]) < 1e-4:
            same += 1; where.append(a[3])
    print(k, f"consecutive pairs {pairs}, identical {same}", "frame idx e.g.", where[:12])
