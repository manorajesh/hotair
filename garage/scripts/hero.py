import json, numpy as np, os, sys
sys.path.insert(0, "/Users/mano/code/hotair")
O = "/Users/mano/code/hotair/local/garage/out/"
T = json.load(open(O + "takes.json"))["takes"]
# audio loudness on the shared clock (C audio)
os.environ["HOTAIR_DAMAGE_JSON"] = O + "damage.json"
from hotair_lib.timeline import Timeline
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json"))
S = json.load(open(O + "sync.json"))["takes"]
tlC = Timeline([cfg["clips_dir"] + "/" + f for f in cfg["cameras"]["C"]["takes"]])
sr = 8000; aud = tlC.audio(sr)
def loud(t):  # dB rms over 0.1 s
    i = int((t + S["C"]["offset_s"]) * sr); seg = aud[max(i - 400, 0):i + 400].astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
rows = []
for tk in T:
    D = {k: np.load(O + f"scan/{tk['name']}_{k}.npy") for k in "LCR"}
    t = D["C"][:, 0]
    act = np.stack([D[k][:, 1] for k in "LCR"], 1)
    mot = np.stack([D[k][:, 2] for k in "LCR"], 1)
    fgs = np.stack([D[k][:, 3] for k in "LCR"], 1)
    bad = np.stack([D[k][:, 4] for k in "LCR"], 1)
    base = np.nanpercentile(act, 20, axis=0)          # quiet level per camera
    nact = act / base
    both = np.nanmin(nact, 1)                          # all three must show it
    gm = np.exp(np.nanmean(np.log(np.clip(nact, 0.3, None)), 1))
    motion = np.nanmax(mot, 1)
    L = np.array([loud(x) for x in t])
    np.savez(O + f"scan/{tk['name']}_score.npz", t=t, nact=nact, both=both, gm=gm, motion=motion, bad=bad, fgs=fgs, loud=L, base=base)
    print(tk["name"], "quiet act per cam (native px p99):", np.round(base, 3), " motion p50/p90:", np.round(np.nanpercentile(motion, [50, 90]), 4))
