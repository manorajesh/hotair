"""Process video for the showcase: the stages, in order, cross-faded into one looping 1920x1080 clip (no text).

  1 capture       the three synced phones (raw, cropped to the dot boards)                       process_2d.py raw.mp4
  2 schlieren     the same moment as BOS (cross-faded from raw)                                   process_2d.py bos.mp4
  3 rays          the calibrated rig: phones, boards, rays through the reconstruction box        blender_rig.py frames
  4 training      the 3D field fitted step by step, then the result playing                      hifi_render of snapshots
  5 wisps         camera L's measured 2D wisps placed in depth by the field                      hifi_render (wisps)
  6 simulated     simulated fine detail, path traced                                             blender_breath.py
Segments that are missing are skipped. Fades through black at the loop point. Small stage dots at the bottom (one per
stage, the current one lit) unless --no_dots. Writes OUT.mp4 and OUT_loop10min.mp4 (the same, repeated).

usage: process_compose.py OUT [--dir runs/process] [--pt PT_VIDEO] [--no_dots] [--xf 15]
"""
import argparse, glob, os, subprocess
import numpy as np, cv2

W, H, FPS = 1920, 1080, 30


def read_video(path):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf",
                          f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black",
                          "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.wait()


def read_frames(pattern):
    for f in sorted(glob.glob(pattern)):
        im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (H, W):
            s = min(W / im.shape[1], H / im.shape[0]); im2 = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)),
                                                                          interpolation=cv2.INTER_AREA)
            im = np.zeros((H, W, 3), np.uint8); y, x = (H - im2.shape[0]) // 2, (W - im2.shape[1]) // 2
            im[y:y + im2.shape[0], x:x + im2.shape[1]] = im2
        yield im


def wipe(a_frames, b_frames, n):
    """b replaces a with a soft vertical edge moving left to right over n frames, then b continues."""
    xs = np.arange(W)[None, :, None].astype(np.float32)
    for k, (fa, fb) in enumerate(zip(a_frames, b_frames)):
        if k >= n:
            yield fb; continue
        u = (k + 1) / n; u = u * u * (3 - 2 * u); edge = -150 + u * (W + 300)
        m = np.clip((edge - xs) / 150, 0, 1)
        yield (fb * m + fa * (1 - m)).astype(np.uint8)
    for fb in b_frames:
        yield fb


def fade(a_frames, b_frames, n):
    """a cross-fades into b over n frames (both playing), then b continues."""
    for k, (fa, fb) in enumerate(zip(a_frames, b_frames)):
        if k >= n:
            yield fb; continue
        u = (k + 1) / n; u = u * u * (3 - 2 * u)
        yield (fb.astype(np.float32) * u + fa.astype(np.float32) * (1 - u)).astype(np.uint8)
    for fb in b_frames:
        yield fb


def dots(img, k, n):
    if n < 2:
        return img
    o = img.copy(); r, gap = 5, 24; x0 = W // 2 - gap * (n - 1) // 2; y = H - 34
    for i in range(n):
        c = (235, 225, 210) if i == k else (70, 70, 74)
        cv2.circle(o, (x0 + i * gap, y), r, c, -1, cv2.LINE_AA)
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--dir", default="/home/bogo/hotair_work/runs/process")
    ap.add_argument("--pt", default="/home/bogo/hotair_work/runs/gas/pt_long22/long22_pathtraced_mono.mp4")
    ap.add_argument("--no_dots", action="store_true"); ap.add_argument("--xf", type=int, default=15, help="cross-fade frames")
    ap.add_argument("--fade", type=int, default=18, help="fade from/to black at the loop point (frames)")
    a = ap.parse_args(); D = a.dir
    segs = []                                    # (name, frame generator factory)
    if os.path.exists(f"{D}/s12/raw.mp4"):
        segs.append(("capture", lambda: read_video(f"{D}/s12/raw.mp4")))
        segs.append(("schlieren", lambda: fade(read_video(f"{D}/s12/raw.mp4"), read_video(f"{D}/s12/bos.mp4"), 40)))
    if glob.glob(f"{D}/s3/rig_*.png"):
        segs.append(("rays", lambda: read_frames(f"{D}/s3/rig_*.png")))
    for name, path in (("training", f"{D}/s4/training.mp4"), ("wisps", f"{D}/s5/wisps.mp4"), ("simulated", a.pt)):
        if os.path.exists(path):
            segs.append((name, (lambda p: (lambda: read_video(p)))(path)))
    print("segments:", [s[0] for s in segs], flush=True)
    tmp = a.out + ".tmp.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    n_seg = len(segs); tail = []; total = 0
    stage_of = {"capture": 0, "schlieren": 1, "rays": 2, "training": 3, "wisps": 4, "simulated": 5}
    stages = sorted({stage_of[s[0]] for s in segs}); idx = {s: i for i, s in enumerate(stages)}

    def emit(img, si):
        nonlocal total
        ff.stdin.write((img if a.no_dots else dots(img, idx[si], len(stages))).tobytes()); total += 1
    for j, (name, gen) in enumerate(segs):
        si = stage_of[name]; frames = gen()
        # cross-fade the previous segment's held-back tail into this one's head
        k = 0; held = []
        for f in frames:
            if k < len(tail):
                w = (k + 1) / (len(tail) + 1)
                img = (tail[k][0].astype(np.float32) * (1 - w) + f.astype(np.float32) * w).astype(np.uint8)
                emit(img, si if w >= 0.5 else tail[k][1])
            else:
                held.append(f)
                if len(held) > a.xf:
                    emit(held.pop(0), si)
            k += 1
        tail = [(h, si) for h in held]
        if j == n_seg - 1:
            for h, s in tail:
                emit(h, s)
    ff.stdin.close(); ff.wait()
    # loop point: fade in from black at the start and out to black at the end
    d = total / FPS; fo = a.fade / FPS
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-vf", f"fade=t=in:st=0:d={fo},fade=t=out:st={d - fo:.3f}:d={fo}",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    a.out + ".mp4"], check=True)
    os.remove(tmp)
    reps = int(np.ceil(600 / d))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-stream_loop", str(reps - 1), "-i", a.out + ".mp4", "-c", "copy",
                    "-movflags", "+faststart", a.out + "_loop10min.mp4"], check=True)
    print(f"wrote {a.out}.mp4 ({total} frames, {d:.1f} s) and {a.out}_loop10min.mp4 ({reps}x)")


if __name__ == "__main__":
    main()
