import sys, time, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import bosflow as bf
from hotair_lib.timeline import Timeline
cv2.setNumThreads(1)
z = np.load(sys.argv[1]); refA = z["refA"]
tl = Timeline(["/Users/mano/Downloads/clips-hot-air-v2/L_takes.MP4"])
f = next(tl.read(4950, 1)).astype(np.float32)
a, b = bf.local_norm(refA, 12), bf.local_norm(f, 12)
for name, d in [("finest0 p8 s3 var10", {}), ("finest0 p8 s4 var5", dict(patch_stride=4, var_iters=5)),
                ("finest0 p8 s3 var5 grad12", dict(var_iters=5, grad_iters=12)), ("finest1 MEDIUM-like", dict(finest_scale=1, var_iters=5, grad_iters=25)),]:
    dis = bf.make_dis(bf.DIS_DEFAULT | d); t = time.time(); fl = dis.calc(a, b, None); print(f"{name}: {time.time()-t:.1f} s")
t = time.time(); m = bf.Measurer(refA, z["refB"], float(z["tA"]), float(z["tB"]), z["dAB"], dict(mask_blur_px=16, dark=0.45, mask_grow_px=32, conf_ramp_px=64, norm_px=12), bf.DIS_DEFAULT); print("init", time.time()-t)
import cProfile, pstats
m.shift = (0.0, 0.0)
cProfile.run("m(f, 100.5)", "/tmp/claude-501/s/899996500627/scratchpad/prof.out")
pstats.Stats("/tmp/claude-501/s/899996500627/scratchpad/prof.out").sort_stats("tottime").print_stats(12)
