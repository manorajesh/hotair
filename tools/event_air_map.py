"""Map speech sounds (acoustic classes only) to volumes of warm air in front of the mouth.

Inputs: acoustic_events.py's events (times + broad class; no words) and mouth_air.py's per-window series (warm air
volume near the lips and in the plume box, from the measured v3 reconstruction). For each class, the event-triggered
average of the change in warm air volume (relative to the 0.5 s before the sound) from 0.5 s before to 1.5 s after the event, compared with the same average at random
times (grey band: 95% of averages over as many random times as there are events). An excess above the band means that
kind of sound is followed by more warm air leaving the mouth.

Classes: speech onset after a pause (>= 0.25 s), voiced segment start, hiss start, burst (sharp broadband attack).
Out: event_air.json (per class: n, peak excess, its lag, whether it leaves the random band) and event_air.png.

usage: event_air_map.py EVENTS.json AIR_DIR OUT_PREFIX
"""
import argparse, glob, json
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("events"); ap.add_argument("air"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    E = json.load(open(a.events))["events"]
    parts = [np.load(f) for f in sorted(glob.glob(f"{a.air}/long*.npz"))]
    t = np.concatenate([p["t"] for p in parts]); o = np.argsort(t); t = t[o]
    S = {k: np.concatenate([p[k] for p in parts])[o] for k in ("near_cm3", "plume_cm3")}
    dt = np.median(np.diff(t)); gaps = np.diff(t) > 3 * dt
    seg_lo = np.r_[t[0], t[1:][gaps]]; seg_hi = np.r_[t[:-1][gaps], t[-1]]

    def covered(x):
        return bool(((x >= seg_lo) & (x <= seg_hi)).any())

    lags = np.arange(-0.5, 1.5 + 1e-9, 1 / 60)
    trig = dict(onset=[e["t1"] for e in E if e["cls"] == "pause"],     # end of a pause = speech starts
                voiced=[e["t0"] for e in E if e["cls"] == "voiced"],
                hiss=[e["t0"] for e in E if e["cls"] == "hiss"],
                burst=[e["t0"] for e in E if e["cls"] == "burst"])
    names = dict(onset="speech onset after a pause", voiced="voiced sound starts", hiss="hiss (s / sh / f-like) starts",
                 burst="burst (sharp attack)")
    rng = np.random.default_rng(a.seed)

    pre = lags < 0

    def rel(y):                                                       # change from the level just before the sound
        return y - y[pre].mean()

    def avg(times, key):
        ok = [te for te in times if covered(te + lags[0]) and covered(te + lags[-1])]
        if not ok:
            return None, 0
        return np.mean([rel(np.interp(te + lags, t, S[key])) for te in ok], 0), len(ok)

    res = {}
    for key in ("plume_cm3", "near_cm3"):
        res[key] = {}
        for c, times in trig.items():
            m, n = avg(times, key)
            if m is None:
                continue
            # random-time band for n events
            pool = rng.uniform(t[0] - lags[0], t[-1] - lags[-1], 20 * 400 * n)
            pool = [x for x in pool if covered(x + lags[0]) and covered(x + lags[-1])][: 400 * n]
            R = np.array([rel(np.interp(x + lags, t, S[key])) for x in pool]).reshape(400, n, -1).mean(1)
            lo, hi, mid = np.percentile(R, 2.5, 0), np.percentile(R, 97.5, 0), R.mean(0)
            post = lags >= 0
            ex = m - mid; k = int(np.argmax(np.where(post, ex, -np.inf)))
            res[key][c] = dict(n=n, peak_excess_cm3=round(float(ex[k]), 1), peak_lag_s=round(float(lags[k]), 3),
                               above_band=bool((m[post] > hi[post]).any()), mean=m.tolist(), band_lo=lo.tolist(),
                               band_hi=hi.tolist(), random_mean=mid.tolist())
    json.dump(dict(lags_s=lags.tolist(), coverage_s=float(len(t) * dt), classes=names, results=res, method=__doc__),
              open(f"{a.out}.json", "w"))
    # figure: small multiples (one per class), plume box; one series each, grey random band
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ks = [c for c in trig if c in res["plume_cm3"]]
    rows = [("near_cm3", "at the lips (0-6 cm)"), ("plume_cm3", "in front (0-25 cm)")]
    fig, axs = plt.subplots(2, len(ks), figsize=(3.6 * len(ks), 6.2), sharey="row", dpi=160, squeeze=False)
    for ri, (key, where) in enumerate(rows):
        for ax, c in zip(axs[ri], ks):
            r = res[key][c]
            ax.fill_between(lags, r["band_lo"], r["band_hi"], color="#d9d9d9", lw=0)
            ax.plot(lags, r["random_mean"], color="#9c9c9c", lw=1)
            ax.plot(lags, r["mean"], color="#257de0", lw=2)
            ax.axvline(0, color="#666666", lw=0.8, ls=":"); ax.axhline(0, color="#bbbbbb", lw=0.6)
            if ri == 0:
                ax.set_title(f"{names[c]}\n(n = {r['n']})", fontsize=9, color="#191919")
            else:
                ax.set_xlabel("time after the sound (s)", fontsize=8, color="#666666")
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
            for sp_ in ("left", "bottom"):
                ax.spines[sp_].set_color("#bbbbbb")
            ax.tick_params(colors="#666666", labelsize=7); ax.grid(axis="y", color="#eeeeee", lw=0.6)
        axs[ri, 0].set_ylabel(f"change in warm air {where} (cm³)", fontsize=8, color="#666666")
    axs[0, 0].text(0.02, 0.97, "blue: average after the sound\ngrey: random times (95% band)", transform=axs[0, 0].transAxes,
                   fontsize=7, color="#666666", va="top")
    fig.tight_layout(); fig.savefig(f"{a.out}.png", facecolor="white")
    for c in ks:
        r = res["plume_cm3"][c]
        print(f"{c:7s} n={r['n']:4d}  peak excess {r['peak_excess_cm3']:7.1f} cm3 at +{r['peak_lag_s']:.2f} s  "
              f"{'ABOVE random band' if r['above_band'] else 'within random band'}")


if __name__ == "__main__":
    main()
