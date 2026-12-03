import json, numpy as np
O = "/Users/mano/code/hotair/local/garage/out/"
T = json.load(open(O + "takes.json"))["takes"]
W = 6.0
cands = []
for tk in T:
    z = np.load(O + f"scan/{tk['name']}_score.npz"); t = z["t"]
    segs = tk["speaker_segments_s"]
    for a in np.arange(tk["start_s"], tk["end_s"] - W, 0.5):
        if not any(s0 + 0.5 <= a and a + W <= s1 - 0.5 for s0, s1 in segs):
            continue
        m = (t >= a) & (t < a + W)
        b = z["both"][m]; b = b[np.isfinite(b)]
        if len(b) < 0.6 * m.sum():
            continue
        top = np.mean(np.sort(b)[-int(0.3 * len(b)):])
        mot = np.nanmean(z["motion"][m]); rbad = np.mean(z["bad"][m][:, 2])
        lo = z["loud"][m]
        voiced = np.mean(lo > np.percentile(z["loud"], 60))
        score = top * np.exp(-mot / 0.02) * (1 - rbad)
        cands.append(dict(take=tk["name"], t0=float(a), t1=float(a + W), score=float(score), top=float(top), motion=float(mot),
                          rbad=float(rbad), loud_p90=float(np.percentile(lo, 90)), loud_med=float(np.median(lo)), voiced=float(voiced),
                          person=float(np.nanmean(z["fgs"][m])), peak_t=float(t[m][np.nanargmax(np.where(np.isfinite(z["both"][m]), z["both"][m], -1))])))
cands.sort(key=lambda c: -c["score"])
json.dump(cands, open(O + "scan/candidates.json", "w"), indent=0)
sel = []
for c in cands:
    if all(abs(c["t0"] - s["t0"]) > W + 2 or c["take"] != s["take"] for s in sel):
        sel.append(c)
for c in sel[:25]:
    print(f"{c['take']} {c['t0']:7.1f}-{c['t1']:7.1f} score {c['score']:.2f} top {c['top']:.2f} mot {c['motion']:.4f} Rbad {c['rbad']:.2f} "
          f"loud p90 {c['loud_p90']:.0f} med {c['loud_med']:.0f} voiced {c['voiced']:.2f} person {c['person']:.3f} peak {c['peak_t']:.1f}")
