import os, sys, json, numpy as np, cv2
sys.path.insert(0, "/Users/mano/code/hotair")
os.environ["HOTAIR_DAMAGE_JSON"] = "/Users/mano/code/hotair/local/garage/out/damage.json"
from hotair_lib.timeline import Timeline
O = "/Users/mano/code/hotair/local/garage/out/"
cfg = json.load(open("/Users/mano/code/hotair/local/garage/rig.json"))
S = json.load(open(O + "sync.json"))["takes"]
W = json.load(open("/Users/mano/code/hotair/local/garage/windows.json"))["windows"]
C = json.load(open(O + "scan/candidates.json"))
tls = {k: Timeline([cfg["clips_dir"] + "/" + f for f in cfg["cameras"][k]["takes"]]) for k in "LCR"}
rows = []
for w in W:
    c = min(C, key=lambda x: abs(x["t0"] - w["t0_s"]) + (0 if x["take"] == w["take"] else 1e9))
    tm = c["peak_t"]
    ims = []
    for k in "LCR":
        f = tls[k].frame_at(tm + S[k]["offset_s"])
        ims.append(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA))
    row = cv2.cvtColor(np.hstack(ims), cv2.COLOR_GRAY2BGR)
    txt = np.full((270, 760, 3), 255, np.uint8)
    lines = [f"{w['name']}  {w['take']}  {w['t0_s']:.1f}-{w['t1_s']:.1f} s (peak {tm:.1f} s)",
             f"score {c['score']:.2f}  (all-3-camera activity {c['top']:.2f}x quiet,",
             f"  body motion {c['motion']:.4f}, R damaged {100*c['rbad']:.0f}%)",
             f"voiced {100*c['voiced']:.0f}%  loudness p90 {c['loud_p90']:.0f} dB",
             ""] + [w["why"][i:i + 58] for i in range(0, len(w["why"]), 58)]
    for n, l in enumerate(lines):
        cv2.putText(txt, l, (12, 30 + 30 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
    rows.append(np.hstack([row, txt]))
hdr = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
for x, k in zip((10, 490, 970), "LCR"):
    cv2.putText(hdr, f"camera {k} at the peak", (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
cv2.imwrite(O + "hero_contact_sheet.jpg", np.vstack([hdr] + rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
