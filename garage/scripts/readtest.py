import sys, time, numpy as np
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib.timeline import Timeline
F = "/Users/mano/Downloads/clips-hot-air-v2/R_calib.MP4"
for sw in ((), (F,)):
    tl = Timeline([F], software=sw)
    i0 = int(115 * tl.fps); t = time.time()
    idx = []; fl = []; prev = None; dup = 0
    for gi, f, filled in tl.read_flagged(i0, 1200, width=64):
        idx.append(gi); fl.append(filled)
        if prev is not None and not filled and np.array_equal(prev, f): dup += 1
        prev = f
    idx = np.array(idx)
    print("software" if sw else "videotoolbox", f"{len(idx)} frames, contiguous={np.all(np.diff(idx)==1)}, first {idx[0]-i0}, filled {sum(fl)} at",
          (np.array(idx)[np.array(fl)] / tl.fps).round(2)[[0,-1]] if any(fl) else "-", f"identical-unfilled {dup}, {time.time()-t:.1f}s")
