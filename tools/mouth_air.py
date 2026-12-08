"""Warm air in front of the mouth over time, from a v3 volume (for mapping speech sounds to volumes of air).

For every v3 frame in [t0, t1] (60 fps), in a box in front of the speaker's mouth (mouth from a smoothed track; the
speaker faces -z, image y points down):
  near:  0-6 cm in front of the lips, +-6 cm sideways, 5 cm below to 5 cm above the mouth (air just leaving the mouth)
  plume: 0-25 cm in front, +-12 cm sideways, 15 cm above to 6 cm below (where a puff goes in the next ~0.5 s)
it records the warm volume (cm^3 of air more than --thr K above ambient) and the heat (K cm^3) in each box.
Out: npz with t, near_cm3, near_heat, plume_cm3, plume_heat (all small; the volume itself can then be deleted).

usage: mouth_air.py V3_S2_DIR TRACK.json OUT.npz [--t0 S --t1 S] [--thr 0.3]
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("s2"); ap.add_argument("track"); ap.add_argument("out")
    ap.add_argument("--t0", type=float, default=None); ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    vj = json.load(open(f"{a.s2}/dT_volume.json")); V = np.load(f"{a.s2}/dT_volume.npy", mmap_mode="r")
    ax = [np.asarray(x) for x in vj["axes_m"]]; t = np.asarray(vj["times_s"]); vox = vj["vox_mm"] / 10.0   # cm
    trk = json.load(open(a.track)); tt, M = np.asarray(trk["t"]), np.asarray(trk["mouth"])
    sel = np.nonzero((t >= (a.t0 if a.t0 is not None else -1e9)) & (t <= (a.t1 if a.t1 is not None else 1e9)))[0]
    boxes = dict(near=((-0.06, 0.06), (-0.05, 0.05), (-0.06, 0.0)), plume=((-0.12, 0.12), (-0.15, 0.06), (-0.25, 0.0)))
    out = {k: [] for k in ("t", "near_cm3", "near_heat", "plume_cm3", "plume_heat")}
    for i in sel:
        m = np.array([np.interp(t[i], tt, M[:, k]) for k in range(3)])
        out["t"].append(t[i])
        for name, b in boxes.items():
            sl = tuple(slice(int(np.searchsorted(ax[k], m[k] + b[k][0])), int(np.searchsorted(ax[k], m[k] + b[k][1]))) for k in range(3))
            v = np.asarray(V[(i,) + sl], np.float32)
            out[f"{name}_cm3"].append(float((v > a.thr).sum()) * vox ** 3)
            out[f"{name}_heat"].append(float(v[v > a.thr].sum()) * vox ** 3)
    np.savez(a.out, **{k: np.asarray(v) for k, v in out.items()}, thr=a.thr, note=__doc__)
    print(a.out, len(sel), "frames; plume warm volume median", f"{np.median(out['plume_cm3']):.0f} cm3, max {np.max(out['plume_cm3']):.0f}")


if __name__ == "__main__":
    main()
