"""Speaker visual hull for a v3 window, from the raw clips (desktop port of the Mac's silhouette.py, same rule and
output format): a voxel is the person if >= 2 cameras see it against their board and every camera that does sees the
person there (dark against the empty board).

Grid = the web volumes' (export_web.py): the v3 box at 8 mm, every 4th v3 frame (15 fps).
Out: OUT/<window>/vol.json (grid: nx ny nz, min max, t, ...) and OUT/<window>/sil.npy = np.packbits(sil (frames, nz*ny*nx,
x fastest), axis=1), as the Mac's, so hifi_render / detail_sim / backproject read it unchanged (HOTAIR_WEB = HOTAIR_SIL = OUT).

usage: speaker_hull.py WINDOW --pkg PKG --v3 V3_ROOT --out OUT [--raw RAW_DIR]
  (reference image: the empty-board reference A of camera C's flow for the window)
"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("window")
    ap.add_argument("--pkg", required=True); ap.add_argument("--v3", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="/home/bogo/hotair_work/raw"); ap.add_argument("--vox_mm", type=float, default=8.0)
    ap.add_argument("--box", type=float, nargs=6, default=None, help="x0 y0 z0 x1 y1 z1 and --span instead of the v3 volume")
    ap.add_argument("--span", type=float, nargs=2, default=None, help="t0 t1 (s): frames at 15 fps (with --box)")
    a = ap.parse_args(); W = a.window
    J = lambda p: json.load(open(os.path.join(a.pkg, p)))
    cams, offs, clips = J("calib/cameras.json")["cameras"], J("sync/offsets.json")["takes"], J("raw_clips.json")["clips"]
    if a.box:
        lo, hi = np.array(a.box[:3]), np.array(a.box[3:])
        times = np.arange(a.span[0], a.span[1] + 1e-9, 4 / (60000 / 1001))
    else:
        vj = json.load(open(f"{a.v3}/{W}/full/s2/dT_volume.json"))
        ax = vj["axes_m"]; lo = np.array([x[0] for x in ax]); hi = np.array([x[-1] for x in ax])
        times = np.asarray(vj["times_s"])[::4]
    n = [int(round((hi[i] - lo[i]) * 1000 / a.vox_mm)) + 1 for i in range(3)]
    wj = os.path.join(a.pkg, "flow", W, "window.json")
    if os.path.exists(wj):
        ref_t = float(np.load(os.path.join(json.load(open(wj))["chunks"][0], "C", "frames.npz"))["ref_t"][0])
    else:
        ref_t = float(np.load(os.path.join(a.pkg, "flow", W, "C.npz"))["ref_t"][0])
    S = 8; w, h = 3840 // S, 2160 // S

    def grab(cam, t_ref0, t_ref1):
        """Gray 480x270 frames of `cam` between two reference-clock times, across clip boundaries: (frames, times)."""
        tc0, tc1 = t_ref0 + offs[cam]["offset_s"], t_ref1 + offs[cam]["offset_s"]
        cl = sorted([c for c in clips if c["camera"] == cam and c["recording"] == "takes"], key=lambda c: c["start_on_camera_timeline_s"])
        F, T = [], []
        for j, c in enumerate(cl):
            s0 = c["start_on_camera_timeline_s"]; s1 = cl[j + 1]["start_on_camera_timeline_s"] if j + 1 < len(cl) else 1e9
            a0, a1 = max(tc0, s0), min(tc1, s1)
            if a1 <= a0:
                continue
            fps = eval(c["fps"])
            k0 = int(np.ceil((a0 - s0) * fps - 1e-6))                  # first frame index in this file
            cmd = ["ffmpeg", "-v", "error", "-ss", f"{k0 / fps:.6f}", "-i", os.path.join(a.raw, c["filename"]),
                   "-frames:v", str(int((a1 - s0) * fps) - k0 + 1), "-vf", f"scale={w}:{h}:flags=area,format=gray",
                   "-f", "rawvideo", "-"]
            b = subprocess.run(cmd, capture_output=True).stdout
            fr = np.frombuffer(b, np.uint8); fr = fr[: len(fr) // (w * h) * w * h].reshape(-1, h, w).astype(np.float32)
            F.append(fr); T.append(s0 + (k0 + np.arange(len(fr))) / fps - offs[cam]["offset_s"])
        return np.concatenate(F), np.concatenate(T)

    xs, ys, zs = (np.linspace(lo[i], hi[i], n[i]) for i in range(3))
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    seen_n = np.zeros(len(P), np.int8)
    person_all = np.ones((len(times), len(P)), bool)
    for k, c in cams.items():
        R, t = np.array(c["R"]), np.array(c["t"])
        q = P @ R.T + t
        u = (c["fx"] * q[:, 0] / q[:, 2] + c["cx"]) / S
        v = (c["fy"] * q[:, 1] / q[:, 2] + c["cy"]) / S
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        inimg = (q[:, 2] > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        ref = np.median(grab(k, ref_t, ref_t + 1.0)[0][::4], 0)
        rb = cv2.GaussianBlur(ref, (0, 0), 2)
        lit = (rb > 0.35 * np.percentile(rb, 99)).astype(np.uint8)
        n_, lab, st, _ = cv2.connectedComponentsWithStats(lit)
        big = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        cnt, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        board = np.zeros((h, w), np.uint8)
        cv2.fillPoly(board, [cv2.convexHull(np.vstack(cnt))], 1)
        board = cv2.erode(board, np.ones((5, 5), np.uint8)).astype(bool)
        on_board = np.zeros(len(P), bool)
        on_board[inimg] = board[vi[inimg], ui[inimg]]
        seen_n += on_board
        fr, t_fr = grab(k, times[0] - 0.05, times[-1] + 0.1)
        for i, tt in enumerate(times):
            f = cv2.GaussianBlur(fr[int(np.argmin(np.abs(t_fr - tt)))], (0, 0), 2)
            pm = f < 0.45 * rb
            pm = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            isp = np.zeros(len(P), bool)
            isp[inimg] = pm[vi[inimg], ui[inimg]]
            person_all[i] &= ~on_board | isp                            # carve where this camera sees the empty board
        print(k, "board px", int(board.sum()), "frames", len(fr), f"t {t_fr[0]:.2f}-{t_fr[-1]:.2f}", flush=True)
    sil = person_all & (seen_n >= 2)[None]
    od = os.path.join(a.out, W); os.makedirs(od, exist_ok=True)
    np.save(f"{od}/sil.npy", np.packbits(sil, axis=1))
    json.dump(dict(window=W, nx=n[0], ny=n[1], nz=n[2], frames=len(times), fps=float(1 / np.median(np.diff(times))),
                   vox_mm=a.vox_mm, min=lo.tolist(), max=hi.tolist(), t=times.tolist(),
                   note="speaker hull grid (speaker_hull.py); same layout as the web volumes' vol.json"),
              open(f"{od}/vol.json", "w"))
    print(W, "person voxels per frame (median)", int(np.median(sil.sum(1))), "of", len(P), flush=True)


if __name__ == "__main__":
    main()
