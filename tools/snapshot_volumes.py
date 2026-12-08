"""Volumes of a field at its training snapshots (bos_field snapshot_steps / snapshot_every), for showing the fit converge.

For each OUTDIR/snapshots/step_*.pt: the field as it was at that step (same model, its beta then), evaluated on a regular
grid at the given reference-clock times. Out: OUT/snap_volumes.npy (snapshots, times, X, Y, Z) float16 kelvin and
OUT/snap_volumes.json (steps, times, axes), the same layout as dT_volume (so hifi_render / vdb tools can read one slice).

usage: snapshot_volumes.py TRAIN_DIR OUT --times 331.58 [332.0 ...] [--vox_mm 6]
"""
import argparse, glob, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hotair_lib.bos_field import Rig, build_model, export_volume


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("train"); ap.add_argument("out")
    ap.add_argument("--times", type=float, nargs="+", required=True); ap.add_argument("--vox_mm", type=float, default=6.0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    prep = torch.load(os.path.join(a.train, "prep.pt"), weights_only=False, mmap=True)
    rig = Rig(prep, a.device)
    files = sorted(glob.glob(os.path.join(a.train, "snapshots", "step_*.pt")))
    V, steps = [], []
    for f in files:
        ck = torch.load(f, map_location=a.device, weights_only=False)
        m = build_model(ck["spec"]).to(a.device); m.load_state_dict(ck["state"]); m.beta = ck.get("beta", m.beta); m.eval()
        vol, ax = export_volume(m, rig, prep, a.times, a.vox_mm)
        V.append(vol); steps.append(int(ck["step"]))
        print(f"step {ck['step']:5d}: max {float(vol.max()):.2f} K, mean {float(vol.astype(np.float32).mean()):.4f} K", flush=True)
    np.save(os.path.join(a.out, "snap_volumes.npy"), np.stack(V))
    json.dump(dict(steps=steps, times_s=a.times, axes_m=[x.tolist() for x in ax], vox_mm=a.vox_mm, train=a.train,
                   layout="(snapshot, time, x, y, z) float16 kelvin above ambient"), open(os.path.join(a.out, "snap_volumes.json"), "w"))


if __name__ == "__main__":
    main()
