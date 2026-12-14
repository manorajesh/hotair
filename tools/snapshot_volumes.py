"""Volumes of a field at its training snapshots (bos_field snapshot_steps / snapshot_every), for showing the fit converge.

For each TRAIN_DIR/snapshots/step_*.pt (in the order given: e.g. s1 then s2): the field as it was at that step (same
model, its beta then; a hull stage's snapshots are masked by that stage's final hull.pt, as bos_field.load does),
evaluated on a regular grid at times t0..t1 (fps). With --final, each TRAIN_DIR's finished bos_field.pt too.
Out, per snapshot: OUT/<stage>_<step>/dT_detail.npy (time, x, y, z) float16 kelvin and dT_detail.json (times_s,
axes_m, ...): the detail_sim layout, so hifi_render.py --vol_dir renders it.

usage: snapshot_volumes.py OUT TRAIN_DIR [TRAIN_DIR ...] --t0 S --t1 S [--fps 10] [--vox_mm 8] [--prep PREP.pt] [--final]
"""
import argparse, glob, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hotair_lib.bos_field import Rig, build_model, export_volume, HullField


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("train", nargs="+")
    ap.add_argument("--t0", type=float, required=True); ap.add_argument("--t1", type=float, required=True)
    ap.add_argument("--fps", type=float, default=10.0); ap.add_argument("--vox_mm", type=float, default=8.0)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--only_final", action="store_true", help="just the finished fields (e.g. a longer clip of the result)")
    ap.add_argument("--prep", default=None, help="prep.pt (default TRAIN_DIR/prep.pt; cleanup may have removed it)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    prep = torch.load(a.prep or os.path.join(a.train[0], "prep.pt"), weights_only=False, mmap=True)
    rig = Rig(prep, a.device)
    times = np.arange(a.t0, a.t1 + 1e-9, 1 / a.fps)
    for td in a.train:
        stage = os.path.basename(os.path.normpath(td))
        hp = os.path.join(td, "hull.pt"); hull = torch.load(hp, map_location=a.device)["hull"] if os.path.exists(hp) else None
        items = [] if a.only_final else [(f, None) for f in sorted(glob.glob(os.path.join(td, "snapshots", "step_*.pt")))]
        if a.final or a.only_final:
            items.append((os.path.join(td, "bos_field.pt"), "final"))
        for f, tag in items:
            ck = torch.load(f, map_location=a.device, weights_only=False)
            m = build_model(ck["spec"]).to(a.device); m.load_state_dict(ck["state"])
            if "beta" in ck:
                m.beta = ck["beta"]
            if ck["settings"].get("hull") and hull is not None:
                m = HullField(m, hull).to(a.device)
            m.eval()
            vol, ax = export_volume(m, rig, prep, times, a.vox_mm)
            name = f"{stage}_{tag or 'step_%05d' % ck['step']}"
            d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, "dT_detail.npy"), vol)
            json.dump(dict(kind="snapshot", stage=stage, step=ck.get("step", "final"), source=f, times_s=times.tolist(),
                           axes_m=[x.tolist() for x in ax], vox_mm=a.vox_mm), open(os.path.join(d, "dT_detail.json"), "w"))
            print(f"{name}: max {float(vol.max()):.2f} K, mean {float(vol.astype(np.float32).mean()):.4f} K", flush=True)


if __name__ == "__main__":
    main()
