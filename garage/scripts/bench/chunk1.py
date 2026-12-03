import sys, time, json, os, numpy as np, cv2, cProfile, pstats
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import bosflow as bf
job = json.load(open("local/garage/jobs/hero3_C.json"))
src = bf.resolve_sources(job["sources"], job["raw_dir"], "local/garage/work/dc", log=print)
refs = "local/garage/work/hero3_C/refs.npz"
p = dict(job["params"]); i0 = int(np.ceil((job["window"]["t0_s"] + job["offset_s"]) * 30000 / 1001)); p["i_first"] = i0
T = 4; d = "local/garage/work/chunktest"; os.makedirs(d, exist_ok=True)
mm = {}
for n, shape, dt in (("dx", (T, 2160, 3840), np.float16), ("dy", (T, 2160, 3840), np.float16), ("valid", (T, 2160, 3840), bool),
                     ("conf", (T, 2160, 3840), np.float16), ("rows", (T, 2160, 2), np.float32), ("cols", (T, 3840, 2), np.float32)):
    mm[n] = f"{d}/{n}.npy"; np.lib.format.open_memmap(mm[n], "w+", dt, shape).flush()
t = time.time()
cProfile.run("r = bf.run_chunk((src, i0, i0 + T, job['offset_s'], refs, p, dict(bf.DIS_DEFAULT), mm))", "/private/tmp/claude-501/s/899996500627/scratchpad/chunk.prof")
print(f"{T} frames in {time.time() - t:.1f} s")
pstats.Stats("/private/tmp/claude-501/s/899996500627/scratchpad/chunk.prof").sort_stats("tottime").print_stats(10)
