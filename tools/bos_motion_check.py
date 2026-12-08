"""Quick look at bos_motion.py output: per camera, the trusted motion averaged over the window (weight-averaged u, v),
as arrows over the weight map (where the schlieren texture could be tracked). Native px/s; up is -v.

usage: bos_motion_check.py MOTION.npz OUT.png [--t0 S --t1 S]
"""
import argparse
import numpy as np, cv2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("out")
    ap.add_argument("--t0", type=float, default=-1e9); ap.add_argument("--t1", type=float, default=1e9)
    a = ap.parse_args(); Z = np.load(a.npz)
    panels = []
    for c in [str(x) for x in Z["cams"]]:
        t = Z[f"{c}_t"]; s = (t >= a.t0) & (t <= a.t1)
        u, v, w = (Z[f"{c}_{k}"][s].astype(np.float32) for k in ("u", "v", "w"))
        gx, gy = Z[f"{c}_grid_x"], Z[f"{c}_grid_y"]
        ws = w.sum(0); um = (u * w).sum(0) / np.maximum(ws, 1e-6); vm = (v * w).sum(0) / np.maximum(ws, 1e-6)
        H, W = len(gy), len(gx); S = 960 / W
        img = (np.clip(ws / max(np.percentile(ws, 99.5), 1e-6), 0, 1) * 110).astype(np.uint8)
        img = cv2.cvtColor(cv2.resize(img, (960, int(H * S)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        step = max(1, W // 48); thr = np.percentile(ws[ws > 0], 60) if (ws > 0).any() else 1
        ax = 0.15 * S * (gx[1] - gx[0]) / max(1.0, float(np.percentile(np.hypot(um, vm)[ws > thr], 90)) if (ws > thr).any() else 1)
        for i in range(0, H, step):
            for j in range(0, W, step):
                if ws[i, j] > thr:
                    p = (int(j * S), int(i * S)); q = (int(j * S + um[i, j] * ax * step), int(i * S + vm[i, j] * ax * step))
                    cv2.arrowedLine(img, p, q, (140, 170, 255), 1, cv2.LINE_AA, tipLength=0.3)
        good = ws > thr
        up = -np.average(vm[good], weights=ws[good]) if good.any() else 0
        cv2.putText(img, f"{c}: trusted mean up-motion {up:.0f} px/s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
        panels.append(img)
    hmax = max(p.shape[0] for p in panels)
    cv2.imwrite(a.out, np.hstack([np.pad(p, ((0, hmax - p.shape[0]), (0, 0), (0, 0))) for p in panels]))


if __name__ == "__main__":
    main()
