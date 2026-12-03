"""BOS for one camera of the rig over one take, on the shared clock.

The per-frame measurement is tools/bos_single.py's (local contrast normalisation, person and plain wall
replaced by the reference, sub-pixel pre-alignment to the tracked camera position, DIS flow, smoothing over
background pixels only, row/column shake removal), with:
  - frames read through the camera's timeline (split files), at a chosen processing width;
  - any number of empty-board references, blended piecewise-linearly in time (flows, not images);
  - output on the anchor camera's frame times: a 59.94p camera's two frames around each anchor frame are
    interpolated (time-weighted), which also averages their noise;
  - shift fields stored in FULL-RESOLUTION pixels (3840-wide sensor pixels) on 480- and 960-wide grids,
    with a valid mask, rounded to `quantum_px` and stored as float16.
"""
import collections
import importlib.util
import multiprocessing as mp
import os
import shutil
import tempfile

import cv2
import numpy as np

from .timeline import Timeline

_spec = importlib.util.spec_from_file_location(
    "bos_single", os.path.join(os.path.dirname(__file__), "..", "tools", "bos_single.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


class Measurer(B.Measurer):
    """bos_single's Measurer with N references blended piecewise-linearly in time; outputs stay at the
    processing resolution (resampling is done here with normalised averaging)."""

    def weights(self, t):
        ts = [r[0] for r in self.refs]
        n = len(ts)
        w = [0.0] * n
        if n == 1 or t <= ts[0]:
            w[0] = 1.0
        elif t >= ts[-1]:
            w[-1] = 1.0
        else:
            i = int(np.searchsorted(ts, t)) - 1
            a = (t - ts[i]) / (ts[i + 1] - ts[i])
            w[i], w[i + 1] = 1 - a, a
        return w


def down(a, v, ow, oh):
    """Normalised area resampling of a field over its valid pixels; a cell is valid if >=90% of it is."""
    vf = v.astype(np.float32)
    s = cv2.resize(a * vf, (ow, oh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(vf, (ow, oh), interpolation=cv2.INTER_AREA)
    ok = m > 0.9
    return np.where(ok, s / np.maximum(m, 1e-6), 0.0).astype(np.float32), ok


def quant(a, q):
    return (np.round(a / q) * q).astype(np.float16)


def median_ref(tl, t0, t1, offset, W, n=40):
    """Median of ~n frames spread over [t0, t1] (shared clock) at processing width W."""
    i0, i1 = int(np.ceil((t0 + offset) * tl.fps)), int((t1 + offset) * tl.fps)
    step = max(1, (i1 - i0) // n)
    fr = [f for j, f in enumerate(tl.read(i0, i1 - i0, width=W)) if j % step == 0]
    return np.median(np.stack(fr), 0).astype(np.float32)


def sources(tc, offset, fps):
    """Camera frame indices and weights giving the camera's view at shared time tc."""
    x = (tc + offset) * fps
    i = int(np.floor(x + 1e-9))
    a = x - i
    if a < 1e-3:
        return [(i, 1.0)]
    if a > 1 - 1e-3:
        return [(i + 1, 1.0)]
    return [(i, 1 - a), (i + 1, a)]


def run_chunk(job):
    (paths, offset, W, refs_npz, tcs, opts, tmp, k) = job
    cv2.setNumThreads(1)
    tl = Timeline(paths)
    H = int(round(tl.height * W / tl.width / 2) * 2)
    z = np.load(refs_npz)
    refs = [(float(z[f"t{n}"]), z[f"r{n}"]) for n in range(int(z["n"]))]
    meas = Measurer(refs, W, H, W, H, opts["mask_grow"], opts["edge_band"], opts["edge_thr"])
    full = tl.width / W                                     # processing px -> full-res px
    srcs = [sources(t, offset, tl.fps) for t in tcs]
    i_first = srcs[0][0][0]
    i_last = srcs[-1][-1][0]
    need = {}
    for j, s in enumerate(srcs):
        for i, w in s:
            need.setdefault(i, []).append((j, w))
    sizes = opts["sizes"]                                   # {name: (w, h)}
    acc = {j: None for j in range(len(tcs))}
    out = {nm: (np.zeros((len(tcs), h, w), np.float16), np.zeros((len(tcs), h, w), np.float16),
                np.zeros((len(tcs), h, w), bool)) for nm, (w, h) in sizes.items()}
    PW, PH = opts["view"]
    ws = B.Writer(f"{tmp}/side_{k:04d}.mp4", 2 * PW, PH, opts["out_fps"])
    wa = B.Writer(f"{tmp}/air_{k:04d}.mp4", PW, PH, opts["out_fps"])
    wh = B.Writer(f"{tmp}/heat_{k:04d}.mp4", PW, PH, opts["out_fps"])
    disp = collections.deque(maxlen=opts["smooth"])
    rows = []
    for n, f in enumerate(tl.read(i_first, i_last - i_first + 1, width=W)):
        i = i_first + n
        t = i / tl.fps - offset
        dx, dy, v, small, fg = meas(f, t)
        dx, dy = dx * full, dy * full
        if i not in need:
            continue
        for j, w in need[i]:
            a = acc[j]
            acc[j] = [w * dx, w * dy, v.copy(), small, fg] if a is None else \
                [a[0] + w * dx, a[1] + w * dy, a[2] & v, a[3] if w < 0.5 else small, max(a[4], fg)]
        # emit every output frame whose sources are all done
        for j in sorted(x for x in acc if acc[x] is not None and srcs[x][-1][0] <= i):
            cx, cy, cv, sm, fgs = acc.pop(j)
            for nm, (w_, h_) in sizes.items():
                a1, ok1 = down(cx, cv, w_, h_)
                a2, ok2 = down(cy, cv, w_, h_)
                out[nm][0][j], out[nm][1][j], out[nm][2][j] = quant(a1, opts["quantum_px"]), quant(a2, opts["quantum_px"]), ok1 & ok2
            # preview: 3-frame average at the view size, in full-res px
            vx, okv = down(cx, cv, PW, PH)
            vy, _ = down(cy, cv, PW, PH)
            disp.append((vx, vy, okv))
            mx = np.mean([d[0] for d in disp], 0)
            my = np.mean([d[1] for d in disp], 0)
            mv = np.logical_and.reduce([d[2] for d in disp])
            air = np.clip(128 + 127 * B.component(mx, my, mv, opts["component"]) / opts["air_gain"], 0, 255).astype(np.uint8)
            air[~mv] = 0
            mag = np.hypot(mx, my) * mv
            heat = cv2.applyColorMap(np.clip(255 * mag / (1.5 * opts["gain"]), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            heat[~mv] = 0
            t = tcs[j]
            cam = B.label(cv2.cvtColor(cv2.resize(sm, (PW, PH), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR),
                          f"{opts['cam']}  {t:.2f}s")
            airc = B.label(cv2.cvtColor(air, cv2.COLOR_GRAY2BGR), f"air  {t:.2f}s")
            ws.write(np.hstack([cam, airc]))
            wa.write(cv2.cvtColor(air, cv2.COLOR_GRAY2BGR))
            wh.write(heat)
            # scores on the unsmoothed field (480 grid), full-res px
            a480 = out[opts["score_grid"]]
            sx, sy, sv = a480[0][j].astype(np.float32), a480[1][j].astype(np.float32), a480[2][j]
            m480 = np.hypot(sx, sy)
            strength = B.score_of(m480, sv)
            plume = B.plume_of(sx, sy, sv, 2.0 * sv.shape[1] / 480)
            rows.append((j, t, strength, plume, fgs, float(sv.mean())))
    for w in (ws, wa, wh):
        w.close()
    np.savez(f"{tmp}/fields_{k:04d}.npz", **{f"{nm}_{c}": out[nm][n] for nm in sizes for n, c in enumerate(("dx", "dy", "valid"))})
    return k, rows


def concat(parts, out):
    lst = out + ".txt"
    with open(lst, "w") as fh:
        fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    os.system(f"ffmpeg -y -v error -f concat -safe 0 -i '{lst}' -c copy '{out}'")
    os.remove(lst)


def process(cam, paths, offset, take, anchor_fps, W, out_dir, opts, jobs=12, log=print):
    """One camera, one take. take: dict from takes.json (+ 'refs': [(t0, t1), ...] chosen per camera,
    'window': (t0, t1), 'noise': [(t0, t1)] held-out empty stretches). Returns a summary dict."""
    tl = Timeline(paths)
    H = int(round(tl.height * W / tl.width / 2) * 2)
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f"bos_{cam}_", dir=out_dir)
    refs = []
    for a, b in take["refs"]:
        refs.append(((a + b) / 2, median_ref(tl, a, b, offset, W)))
        log(f"    {cam}: reference {a:.1f}-{b:.1f} s")
    refs.sort(key=lambda r: r[0])
    refs_npz = f"{tmp}/refs.npz"
    np.savez(refs_npz, n=len(refs), **{f"t{n}": r[0] for n, r in enumerate(refs)},
             **{f"r{n}": r[1] for n, r in enumerate(refs)})
    for n, (t, r) in enumerate(refs):
        cv2.imwrite(os.path.join(out_dir, f"reference_{n}_{t:.1f}s.png"), np.clip(r, 0, 255).astype(np.uint8))
    full = tl.width / W
    # noise level from held-out empty frames -> display gains
    meas = Measurer(refs, W, H, W, H, opts["mask_grow"], opts["edge_band"], 0.0)
    nt = [t for a, b in take["noise"] for t in np.linspace(a + 0.3, b - 0.3, 6)][:16] or [refs[0][0]]
    sd = []
    for t in nt:
        f = tl.frame_at(t + offset, width=W)
        meas.reset()
        dx, dy, v, _, _ = meas(f, t)
        dx, dy = dx * full, dy * full
        sd.append((np.std(np.hypot(dx, dy)[v]), np.std(B.component(dx, dy, v, opts["component"])[v])))
    sd = np.median(np.array(sd), 0)
    o = dict(opts)
    o["gain"] = max(6 * float(sd[0]) * 1.5, 0.02)
    o["air_gain"] = max(6 * float(sd[1]), 1e-4)
    o["edge_thr"] = 4 * o["gain"] / full            # Measurer works in processing px
    o["cam"] = cam
    o["speaker"] = take["speaker_s"]
    o["out_fps"] = anchor_fps
    a, b = take["window"]
    tcs = np.arange(np.ceil(a * anchor_fps), np.floor(b * anchor_fps) + 1) / anchor_fps
    nchunk = max(1, min(len(tcs) // 90, jobs * 4))
    parts = np.array_split(tcs, nchunk)
    work = [(paths, offset, W, refs_npz, p.tolist(), o, tmp, k) for k, p in enumerate(parts)]
    rows = {}
    with mp.get_context("spawn").Pool(jobs) as pool:
        for k, r in pool.imap_unordered(run_chunk, work):
            rows[k] = r
            if len(rows) % max(1, nchunk // 8) == 0 or len(rows) == nchunk:
                log(f"    {cam}: {len(rows)}/{nchunk} chunks", flush=True)
    for nm in ("side", "air", "heat"):
        concat([f"{tmp}/{nm}_{k:04d}.mp4" for k in range(nchunk)], os.path.join(out_dir, f"{nm}.mp4"))
    # assemble the fields (memory-mapped, then compressed one array at a time)
    N = len(tcs)
    fields = {}
    for nm, (w, h) in o["sizes"].items():
        fields[nm] = {c: np.lib.format.open_memmap(f"{tmp}/{nm}_{c}.npy", "w+", bool if c == "valid" else np.float16,
                                                    (N, h, w)) for c in ("dx", "dy", "valid")}
    j0 = 0
    for k, p in enumerate(parts):
        z = np.load(f"{tmp}/fields_{k:04d}.npz")
        for nm in o["sizes"]:
            for c in ("dx", "dy", "valid"):
                fields[nm][c][j0:j0 + len(p)] = z[f"{nm}_{c}"]
        j0 += len(p)
    offs = np.cumsum([0] + [len(p) for p in parts])
    act = sorted([(offs[k] + j, t, s, pl, fg, vv) for k in range(nchunk) for (j, t, s, pl, fg, vv) in rows[k]])
    tt = np.array([x[1] for x in act])
    strength = np.array([x[2] for x in act], np.float32)
    plume = np.array([x[3] for x in act], np.float32)
    fgshare = np.array([x[4] for x in act], np.float32)
    kind = np.zeros(N, np.uint8)                          # 0 empty (held out), 1 reference, 2 speaker, 3 other
    kind[:] = 3
    for a_, b_ in take["noise"]:
        kind[(tcs >= a_) & (tcs <= b_)] = 0
    for a_, b_ in take["refs"]:
        kind[(tcs >= a_) & (tcs <= b_)] = 1
    for a_, b_ in take.get("speaker_segments_s", [take["speaker_s"]]):
        kind[(tcs >= a_) & (tcs <= b_)] = 2
    meta = dict(cam=cam, take=take["name"], processing_width=W, gain_px=o["gain"], air_gain_px=o["air_gain"],
                refs=[r[0] for r in refs])
    for nm, f in fields.items():
        for c in f.values():
            c.flush()
        np.savez_compressed(os.path.join(out_dir, f"fields_{nm}.npz"), t=tcs, kind=kind, strength_px=strength,
                            plume_px=plume, foreground_share=fgshare, dx=f["dx"], dy=f["dy"],
                            valid=np.packbits(f["valid"], axis=-1), valid_width=f["valid"].shape[-1])
    with open(os.path.join(out_dir, "activity.csv"), "w") as fh:
        fh.write("time_s,strength_px,plume_px,kind,foreground_share\n")
        names = {0: "empty", 1: "reference", 2: "speaker", 3: "other"}
        fh.writelines(f"{t:.4f},{s:.4f},{p:.4f},{names[int(kd)]},{g:.4f}\n"
                      for t, s, p, kd, g in zip(tt, strength, plume, kind, fgshare))
    shutil.rmtree(tmp)
    return dict(meta=meta, t=tt, strength=strength, plume=plume, kind=kind)
