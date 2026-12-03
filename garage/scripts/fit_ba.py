import sys, json, time, pickle, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib import rigcal
from hotair_lib.calibrate import make_board
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json"))
board = make_board(cfg["charuco"]); size = (3840, 2160); A = cfg["anchor"]
dense = rigcal.load("/Users/mano/code/hotair/local/garage/out/calib_detections_dense.pkl")
fps = {"L": 60000/1001, "C": 30000/1001, "R": 60000/1001}
tr = {k: rigcal.Tracks(d, fps[k]) for k, d in dense.items()}
init = json.load(open("/Users/mano/code/hotair/local/garage/out/fit_init.json"))
f0 = init["f0"]
times = tr[A].t[::3]
def run(delays, max_speed=250, f_init=f0, rel=None, drop=True, verbose=True):
    views = rigcal.views_at(tr, A, times, delays, max_speed)
    views = [v for v in views if A in v[1]]
    K = {k: rigcal.K_of(f_init[k], size) for k in tr}
    if rel is None:
        rel = {k: rigcal.init_relative(views, K, board, A, k)[:2] for k in tr if k != A}
    for it in range(4):
        r = rigcal.bundle(views, list(tr), A, f_init, rel, board, size)
        per = r["per_view"]
        worst = [max(per[i].values()) for i in range(len(views))]
        med = np.median(worst)
        bad = [i for i, w in enumerate(worst) if w > max(2.0, 4 * med)]
        if verbose:
            print(f"   iter {it}: {len(views)} views, rms " + " ".join(f"{k}:{v:.2f}" for k, v in r["rms"].items()) +
                  "  f " + " ".join(f"{k}:{v:.0f}" for k, v in r["f"].items()) + f"  dropping {len(bad)}")
        if not bad or not drop:
            break
        views = [v for i, v in enumerate(views) if i not in bad]
        f_init, rel = r["f"], r["rel"]
    r["views"] = views
    return r
t0 = time.time()
r = run({}) if "--skip" not in sys.argv else None
if r: print(f"  ({time.time()-t0:.0f}s)")
if r:
    for k in ("L", "R"):
        R_, t_ = r["rel"][k]; c = -R_.T @ t_
        print(f"  {k} centre in C coords: {np.round(c,3)} m, |{np.linalg.norm(c):.2f}| m, sigma t {np.round(r['sigma'].get('t_'+k+'_m',[]),4)}")
    print("  sigma f:", {k: round(v,1) for k, v in r["sigma"].items() if k.startswith("f_")})
    import pickle; pickle.dump(dict(f=r["f"], rel={k:(v[0].tolist(), v[1].tolist()) for k,v in r["rel"].items()}), open("/Users/mano/code/hotair/local/garage/out/ba0.pkl","wb"))
print("\n speed limit test (delays 0):")
base = pickle.load(open("/Users/mano/code/hotair/local/garage/out/ba0.pkl","rb"))
fb = base["f"]; rb = {k:(np.array(v[0]), np.array(v[1])) for k,v in base["rel"].items()}
for ms in (60, 120, 250, 500):
    r = run({}, max_speed=ms, f_init=fb, rel=rb, drop=False, verbose=False)
    print(f"  max {ms} px/s: {len(r['views'])} views, rms " + " ".join(f"{k}:{v:.2f}" for k, v in r["rms"].items()))
print("\n delay grid (max 250 px/s):")
for dl in (-0.03, -0.015, 0, 0.015, 0.03):
    row = []
    for dr in (-0.03, -0.015, 0, 0.015, 0.03):
        r = run({"L": dl, "R": dr}, f_init=fb, rel=rb, drop=False, verbose=False)
        row.append(f"R{dr*1000:+.0f}: L{r['rms']['L']:.2f} C{r['rms']['C']:.2f} R{r['rms']['R']:.2f}")
    print(f"  L{dl*1000:+.0f}ms | " + " | ".join(row))
