"""2D BOS video from one camera's measured flow: |displacement| as glowing air on black where the board is seen, the
speaker as a flat grey silhouette. Same look as the presentation stills (runs/present/bos2d_still.py), per frame.

Per output frame (one per camera frame): sliding mean over --avg frames (usable frames only), normalised Gaussian blur
inside the valid area, frame median removed; one noise level for the clip (median over frames of 1.4826 * MAD of the
blurred field); transparent below lo sigma, full at hi sigma. Board = convex hull of pixels valid in any frame; lit
pixels within 60 px of masked pixels are dropped except near the head (board-edge artefacts). A frame whose own camera
frame is damaged (usable=False) is shown black with a label: never filled in from its neighbours.

usage: bos2d_video.py FLOW_NPZ OUT_PREFIX [--avg 3] [--blur 2.0] [--lo 2.5] [--hi 9] [--crop x0 y0 w h]
writes OUT_PREFIX_full.mp4 (native 3840x2160), OUT_PREFIX_closeup.mp4 (1920x1080), OUT_PREFIX.json
"""
import argparse, json, subprocess, time
import numpy as np, cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out")
    ap.add_argument("--avg", type=int, default=3); ap.add_argument("--blur", type=float, default=2.0)
    ap.add_argument("--lo", type=float, default=2.5); ap.add_argument("--hi", type=float, default=9.0)
    ap.add_argument("--crop", type=int, nargs=4, default=None)
    ap.add_argument("--max_frames", type=int, default=None)
    a = ap.parse_args()
    t_start = time.time()
    f = np.load(a.npz)
    meta = json.loads(str(f["meta"])); fps = float(meta["fps"])
    t = f["t"]; fi = f["frame_index"]; usable = f["usable"].astype(bool)
    print(f"loading {a.npz} ...", flush=True)
    DX = f["dx"]; DY = f["dy"]; VA = f["valid"]
    T, H, W = DX.shape
    print(f"  {T} frames {W}x{H} at {fps:.3f} fps, {int((~usable).sum())} damaged; loaded in {time.time() - t_start:.0f} s", flush=True)
    n_out = T if not a.max_frames else min(T, a.max_frames)
    half = a.avg // 2

    # board region (convex hull of pixels valid in any frame) and the fixed masks
    anyv = np.zeros((H, W), bool)
    for j in range(0, T, 4):
        anyv |= VA[j].astype(bool)
    board_u8 = np.zeros((H, W), np.uint8)
    cv2.fillPoly(board_u8, [cv2.convexHull(cv2.findNonZero(anyv.astype(np.uint8)))], 1)
    inner = cv2.erode(board_u8, np.ones((121, 121), np.uint8)) > 0
    board = board_u8 > 0
    d_hull = cv2.distanceTransform(board_u8, cv2.DIST_L2, 5)

    def field(i):
        idx = [j for j in range(i - half, i + half + 1) if 0 <= j < T and usable[j]]
        dx = np.mean([DX[j].astype(np.float32) for j in idx], 0)
        dy = np.mean([DY[j].astype(np.float32) for j in idx], 0)
        valid = np.all([VA[j].astype(bool) for j in idx], 0)
        w = valid.astype(np.float32)
        den = cv2.GaussianBlur(w, (0, 0), a.blur)
        mx = cv2.GaussianBlur(dx * w, (0, 0), a.blur) / np.maximum(den, 1e-3)
        my = cv2.GaussianBlur(dy * w, (0, 0), a.blur) / np.maximum(den, 1e-3)
        mx -= np.median(mx[valid][::17]); my -= np.median(my[valid][::17])
        return mx, my, valid, idx

    # pass 1: clip noise level (every 6th frame)
    nz = []
    for i in range(0, n_out, 6):
        if not usable[i]:
            continue
        mx, my, valid, _ = field(i)
        nz.append(np.mean([1.4826 * np.median(np.abs(v[valid][::7] - np.median(v[valid][::7]))) for v in (mx, my)]))
    noise_b = float(np.median(nz))
    print(f"  clip noise (blurred, {a.avg}-frame mean) {noise_b:.4f} px; transparent below {a.lo * noise_b:.4f}, full at "
          f"{a.hi * noise_b:.4f} px", flush=True)

    c0, c1, c2 = np.array([0.05, 0.15, 0.55], np.float32), np.array([0.25, 0.75, 1.0], np.float32), np.ones(3, np.float32)

    def render(i):
        mx, my, valid, idx = field(i)
        mag = np.hypot(mx, my)
        x = np.clip((mag / noise_b - a.lo) / (a.hi - a.lo), 0, 1) * valid
        head = (~valid) & (d_hull > 150)
        d_head = cv2.distanceTransform((~head).astype(np.uint8), cv2.DIST_L2, 3)
        d_inv = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
        x = x * ((d_inv > 60) | (d_head < 400)) * inner
        xs = x[..., None].astype(np.float32)
        col = np.where(xs < 0.5, c0 + (c1 - c0) * (xs / 0.5), c1 + (c2 - c1) * ((xs - 0.5) / 0.5))
        glow = col * (x.astype(np.float32) ** 0.8)[..., None]
        img = glow + 0.35 * cv2.GaussianBlur(glow, (0, 0), 6)
        sil = cv2.GaussianBlur((board & ~valid & inner).astype(np.float32), (0, 0), 4)
        img = img + (0.09 * sil)[..., None] * np.array([1.0, 1.0, 1.03], np.float32)
        img = 1 - np.exp(-1.8 * img)
        return (np.clip(img, 0, 1) * 255).round().astype(np.uint8), x

    # close-up crop: fixed for the clip, around the strongest signal next to the speaker (over sampled frames)
    if a.crop:
        x0, y0, cw, ch = a.crop
    else:
        acc = np.zeros((H, W), np.float32)
        for i in range(0, n_out, 12):
            if usable[i]:
                _, x = render(i)
                acc += x
        near = cv2.dilate((~anyv | ~board).astype(np.uint8) * 0 + (board & ~anyv).astype(np.uint8), np.ones((151, 151), np.uint8)) > 0
        mid = int(np.argmax(usable[n_out // 2:])) + n_out // 2 if usable[n_out // 2:].any() else 0
        _, _, valid_mid, _ = field(mid)
        near = cv2.dilate((board & ~valid_mid).astype(np.uint8), np.ones((151, 151), np.uint8)) > 0
        sm = cv2.GaussianBlur(acc * near, (0, 0), 40)
        yy, xx = np.unravel_index(np.argmax(sm), sm.shape)
        cw, ch = 1920, 1080
        x0, y0 = int(np.clip(xx - cw // 2, 0, W - cw)), int(np.clip(yy - ch // 2, 0, H - ch))
    print(f"  close-up crop {x0} {y0} {cw}x{ch}", flush=True)

    def enc(path, w, h):
        return subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                 "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    full = enc(f"{a.out}_full.mp4", W, H); close = enc(f"{a.out}_closeup.mp4", cw, ch)
    t1 = time.time()
    for i in range(n_out):
        if usable[i]:
            img, _ = render(i)
        else:
            img = np.zeros((H, W, 3), np.uint8)
            cv2.putText(img, f"camera frame {int(fi[i])} damaged: not shown", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                        (120, 120, 120), 3, cv2.LINE_AA)
        full.stdin.write(img.tobytes())
        close.stdin.write(np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw]).tobytes())
        if i % 30 == 0:
            el = time.time() - t1
            print(f"  frame {i + 1}/{n_out} {el / (i + 1):.2f} s/frame, ETA {el / (i + 1) * (n_out - i - 1) / 60:.1f} min", flush=True)
    full.stdin.close(); close.stdin.close(); full.wait(); close.wait()
    json.dump(dict(npz=a.npz, camera=meta["camera"], window=meta["window"], fps=fps, frames=[int(x) for x in fi[:n_out]],
                   t_ref=[float(x) for x in t[:n_out]], usable=[bool(x) for x in usable[:n_out]], avg=a.avg, blur_px=a.blur,
                   lo_sigma=a.lo, hi_sigma=a.hi, noise_blurred_px=noise_b, closeup=[x0, y0, cw, ch], method=__doc__),
              open(f"{a.out}.json", "w"), indent=1)
    print(f"wrote {a.out}_full.mp4 {a.out}_closeup.mp4 in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
