#!/usr/bin/env python3
"""
Hot Air: multi-camera BOS rig (crossing layout, one dot board per camera).

  python bos_rig.py inventory  rig.json     # every file: camera, length, size, fps, codec, audio, joins
  python bos_rig.py sync       rig.json     # audio offsets between cameras (calibration and takes separately)
  python bos_rig.py thumbs     rig.json     # tiny copy of every frame (for claps, people, still moments)
  python bos_rig.py takes      rig.json     # claps, speaker present, empty-board stretches -> takes.json
  python bos_rig.py clip rig.json takes T0 T1 out.mp4   # all cameras side by side, synced, with sound

Each camera's files are one timeline (see hotair_lib/timeline.py). Offsets follow hotair_lib/sync.py:
time on camera K's timeline = time on the anchor's timeline + offset[K]. The shared clock is the anchor's.
"""
import json
import os
import sys

import numpy as np

from hotair_lib import sync as hsync
from hotair_lib.timeline import Timeline


def load(cfg_path):
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    os.makedirs(cfg["out"], exist_ok=True)
    os.environ["HOTAIR_DAMAGE_JSON"] = os.path.join(cfg["out"], "damage.json")     # inherited by workers
    return cfg


def timelines(cfg, kind):
    return {k: Timeline([os.path.join(cfg["clips_dir"], f) for f in c[kind]]) for k, c in cfg["cameras"].items()}


def tc_frames(tc, fps):
    """SMPTE timecode (drop-frame if ';') -> frame count."""
    hh, mm, ss, ff = [int(x) for x in tc.replace(";", ":").split(":")]
    R = int(round(fps))
    n = (hh * 3600 + mm * 60 + ss) * R + ff
    if ";" in tc:
        d = 2 * R // 30
        m = hh * 60 + mm
        n -= d * (m - m // 10)
    return n


def save_json(cfg, name, obj):
    p = os.path.join(cfg["out"], name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1)
    return p


# ------------------------------------------------------------------------------------------ inventory

def cmd_inventory(cfg):
    rows, inv = [], {}
    for kind in ("calib", "takes"):
        for cam, tl in timelines(cfg, kind).items():
            joins = []
            for a, b in zip(tl.files, tl.files[1:]):
                gap = tc_frames(b["timecode"], tl.fps) - tc_frames(a["timecode"], tl.fps) - a["frames"]
                joins.append(gap)
            for f in tl.files:
                au = f["audio"]
                rows.append((cam, kind, os.path.basename(f["path"]), cfg["cameras"][cam]["model"],
                             f"{f['frames'] / tl.fps:8.2f}", f"{f['width']}x{f['height']}", f"{float(f['fps']):.3f}",
                             f["codec"], f"{au['codec']} {au['rate']} Hz x{au['channels']}" if au else "NONE",
                             f["frames"], f["timecode"]))
            inv[f"{cam}_{kind}"] = dict(files=[os.path.basename(f["path"]) for f in tl.files], fps=tl.fps,
                                        fps_exact=str(tl.fps_frac), frames=tl.frames, duration_s=tl.duration,
                                        width=tl.width, height=tl.height, join_gaps_frames=joins)
    hdr = ("cam", "kind", "file", "model", "dur_s", "size", "fps", "codec", "audio", "frames", "timecode")
    w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    for r in [hdr] + rows:
        print("  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)))
    print()
    for k, v in inv.items():
        j = (f", joins: {len(v['join_gaps_frames'])} (timecode gaps {v['join_gaps_frames']} frames)"
             if v["join_gaps_frames"] else "")
        print(f"  {k}: {len(v['files'])} file(s), {v['duration_s']:.2f} s, {v['frames']} frames @ {v['fps']:.3f}{j}")
    print("  ->", save_json(cfg, "inventory.json", inv))


# ----------------------------------------------------------------------------------------------- sync

def cmd_sync(cfg):
    anchor = cfg["anchor"]
    res = {}
    for kind in ("calib", "takes"):
        tls = timelines(cfg, kind)
        A = {k: tl.audio(hsync.SR) for k, tl in tls.items()}
        print(f"  {kind}:")
        res[kind] = {anchor: dict(offset_s=0.0, strength=None)}
        for k in tls:
            if k == anchor:
                continue
            off, conf = hsync.offset(A[anchor], A[k])
            res[kind][k] = dict(offset_s=off, strength=conf)
            flag = "" if conf > 3 else "   <-- weak: check with the claps"
            print(f"    {k}: {off:+.4f} s vs {anchor}  (match strength {conf:.1f}x){flag}")
        # consistency: each file of a split recording on its own against the anchor's whole timeline
        # (and the anchor's files against each other camera): the offsets must agree with the joins
        checks = []
        for k, tl in tls.items():
            if len(tl.files) < 2:
                continue
            for j, f in enumerate(tl.files):
                sub = Timeline([f["path"]]).audio(hsync.SR)
                start = tl.first[j] / tl.fps
                ref = anchor if k != anchor else next(c for c in tls if c != anchor)
                if k != anchor:
                    o, c = hsync.offset(A[anchor], sub)            # anchor time -> time in this file
                    pred = res[kind][k]["offset_s"] - start
                else:
                    o, c = hsync.offset(sub, A[ref])               # this file's time -> ref time
                    pred = res[kind][ref]["offset_s"] + start
                checks.append(dict(camera=k, file=os.path.basename(f["path"]), measured_s=o, predicted_s=pred,
                                   error_ms=1000 * (o - pred), strength=c))
                print(f"    check {k} file {j + 1} ({os.path.basename(f['path'])}) alone: {o:+.4f} s vs "
                      f"{pred:+.4f} s from the joined timeline (diff {1000 * (o - pred):+.1f} ms, strength {c:.1f}x)")
        res[kind]["file_checks"] = checks
        # where each camera's timeline sits on the shared clock
        span = {k: (-res[kind][k]["offset_s"], tl.duration - res[kind][k]["offset_s"]) for k, tl in tls.items()}
        lo, hi = max(s[0] for s in span.values()), min(s[1] for s in span.values())
        res[kind]["shared_span_s"] = [lo, hi]
        print(f"    all cameras recording: {lo:.2f} to {hi:.2f} s on {anchor}'s clock ({hi - lo:.1f} s)")
    print("  ->", save_json(cfg, "sync.json", res))


# --------------------------------------------------------------------------------------------- thumbs

THUMB_W = 80


def _thumbs_job(job):
    paths, dst = job
    tl = Timeline(paths)
    arr = np.lib.format.open_memmap(dst + ".tmp.npy", "w+", np.uint8,
                                    (tl.frames, int(round(tl.height * THUMB_W / tl.width / 2) * 2), THUMB_W))
    n = 0
    for gi, f, _ in tl.read_flagged(0, tl.frames, width=THUMB_W):
        arr[gi] = f
        n += 1
    arr.flush()
    del arr
    os.replace(dst + ".tmp.npy", dst)
    return dst, n


def thumbs_path(cfg, cam, kind):
    return os.path.join(cfg["out"], "thumbs", f"{cam}_{kind}.npy")


def cmd_thumbs(cfg):
    """A tiny grey copy of every frame (80 px wide), for finding claps, people and still moments cheaply."""
    import multiprocessing as mp
    os.makedirs(os.path.join(cfg["out"], "thumbs"), exist_ok=True)
    jobs = []
    for kind in ("calib", "takes"):
        for cam, c in cfg["cameras"].items():
            dst = thumbs_path(cfg, cam, kind)
            if not os.path.exists(dst):
                jobs.append(([os.path.join(cfg["clips_dir"], f) for f in c[kind]], dst))
    with mp.get_context("spawn").Pool(min(6, len(jobs) or 1)) as pool:
        for dst, n in pool.imap_unordered(_thumbs_job, jobs):
            print(f"  {os.path.basename(dst)}: {n} frames", flush=True)


# ---------------------------------------------------------------------------------------------- takes

def onset_track(a, sr):
    """1 kHz envelope of the high-passed audio and its sharpness (envelope / its 0.5 s running mean)."""
    hp = a - np.convolve(a, np.ones(16) / 16, "same")
    hop = sr // 1000
    e = np.sqrt(np.convolve(hp * hp, np.ones(hop) / hop, "same"))[::hop]
    bg = np.convolve(e, np.ones(500) / 500, "same")
    return e, e / (bg + 1e-3 * np.percentile(e, 99.9))


def presence(T):
    """Per thumbnail frame: share of the lit board that is much darker than the empty board (someone in
    front), mean brightness of the lit board, and frame-to-frame change."""
    F = T.astype(np.float32)
    bg = np.percentile(F[::max(1, len(F) // 600)], 90, axis=0)
    lit = bg > 0.25 * np.percentile(bg, 99)
    dark = ((F < 0.6 * bg) & lit).mean((1, 2)) / lit.mean()
    bright = F[:, lit].mean(1)
    chg = np.r_[0, np.abs(np.diff(F, axis=0))[:, lit].mean(1)]
    return dark, bright, chg


def runs_of(mask, t, min_len):
    m = np.r_[0, mask.astype(int), 0]
    e = np.flatnonzero(np.diff(m))
    return [(float(t[a]), float(t[b - 1])) for a, b in zip(e[::2], e[1::2]) if t[b - 1] - t[a] >= min_len]


def cmd_takes(cfg):
    """Claps (sharp onsets heard by every camera at the same synced moment), and for each stretch between
    claps: when someone is in front of a board, and the empty-scene stretches."""
    S = json.load(open(os.path.join(cfg["out"], "sync.json")))["takes"]
    tls = timelines(cfg, "takes")
    cams = list(tls)
    sr = 16000
    lo, hi = S["shared_span_s"]
    tg = np.arange(int(lo * 1000) + 1, int(hi * 1000)) / 1000.0          # shared clock, 1 kHz
    env, shp = {}, {}
    for k, tl in tls.items():
        e, s = onset_track(tl.audio(sr), sr)
        idx = np.clip(np.round((tg + S[k]["offset_s"]) * 1000).astype(int), 0, len(e) - 1)
        env[k], shp[k] = e[idx] / np.percentile(e, 99.9), s[idx]
    # claps: sharp in every camera, loud in every camera, peaks within 15 ms of each other
    from scipy.signal import find_peaks
    from scipy.ndimage import maximum_filter1d
    score = np.minimum.reduce([maximum_filter1d(shp[k], 31) for k in cams])
    loud = np.minimum.reduce([maximum_filter1d(env[k], 31) for k in cams])
    pk, _ = find_peaks(score, distance=300)
    cand = [(float(tg[i]), float(score[i]), float(loud[i])) for i in pk if score[i] > 4 and loud[i] > 0.3]
    print(f"  clap candidates (shared time, sharpness in the weakest camera, loudness vs the recording's p99.9):")
    for t, s, l in cand:
        print(f"    {t:8.3f} s   sharp {s:5.1f}   loud {l:5.2f}")
    # who is in front of the boards
    pres = {}
    for k, tl in tls.items():
        T = np.load(thumbs_path(cfg, k, "takes"), mmap_mode="r")
        d, b, c = presence(np.asarray(T))
        tk = np.arange(len(d)) / tl.fps - S[k]["offset_s"]
        pres[k] = dict(t=tk, dark=d, bright=b, chg=c)
    res = dict(clap_candidates=[dict(t=t, sharp=s, loud=l) for t, s, l in cand], cameras={})
    for k, p in pres.items():
        occ = p["dark"] > 0.01
        k_ = int(0.3 * tls[k].fps)
        occd = np.convolve(occ.astype(float), np.ones(2 * k_ + 1), "same") > 0
        q = np.median(p["chg"][~occd])
        bmed = np.median(p["bright"][~occd])
        empty = ~occd & (np.convolve(p["chg"], np.ones(15) / 15, "same") < 2 * q) & (np.abs(p["bright"] - bmed) < 0.03 * bmed)
        p["occ"], p["empty"] = occ, empty
        res["cameras"][k] = dict(occupied=runs_of(occ, p["t"], 0.5), empty=runs_of(_close(empty, int(0.5 * tls[k].fps)), p["t"], 1.5))
        print(f"  {k}: someone in front: " + ", ".join(f"{x:.1f}-{y:.1f}" for x, y in res["cameras"][k]["occupied"]))
        print(f"  {k}: empty board:      " + ", ".join(f"{x:.1f}-{y:.1f}" for x, y in res["cameras"][k]["empty"]))
    np.savez_compressed(os.path.join(cfg["out"], "takes_tracks.npz"), tg=tg[::10],
                        **{f"env_{k}": env[k][::10] for k in cams}, **{f"shp_{k}": shp[k][::10] for k in cams},
                        **{f"{n}_{k}": pres[k][n] for k in cams for n in ("t", "dark", "bright", "chg")})
    save_json(cfg, "takes_raw.json", res)

    # --- segmentation on a common 100 Hz grid: someone in front of ANY board / ALL boards empty
    tq = np.arange(lo, hi, 0.01)
    def on_grid(p, key):
        i = np.clip(np.searchsorted(p["t"], tq), 0, len(p["t"]) - 1)
        inside = (tq >= p["t"][0]) & (tq <= p["t"][-1])
        return p[key][i] & inside
    any_occ = np.logical_or.reduce([on_grid(pres[k], "occ") for k in cams])
    all_empty = np.logical_and.reduce([on_grid(pres[k], "empty") for k in cams])
    # close short gaps (1 s in presence: a hand leaving the frame; 0.5 s in emptiness: a flicker)
    blocks = runs_of(_close(any_occ, 100), tq, 3.0)
    empties = runs_of(_close(all_empty, 50), tq, 1.5)
    claps = [c for c in cand if c[2] > 2.0]
    # one take per clap; a stretch without a clap (the speaker stepped out and came back) continues the
    # previous take, and the empty gap inside it is kept as a mid-take reference
    groups = []
    for a, b in blocks:
        cl = [c[0] for c in claps if a - 5 <= c[0] <= b]
        if cl or not groups:
            groups.append(dict(clap_s=cl[0] if cl else None, segs=[(a, b)]))
        else:
            groups[-1]["segs"].append((a, b))
    takes = []
    for n, g in enumerate(groups, 1):
        a, b = g["segs"][0][0], g["segs"][-1][1]
        before = [e for e in empties if e[1] <= a + 0.05]
        after = [e for e in empties if e[0] >= b - 0.05]
        mid = [e for e in empties if a < e[0] and e[1] < b]
        tk = dict(name=f"take{n}", clap_s=g["clap_s"], speaker_s=[a, b], speaker_segments_s=[list(x) for x in g["segs"]],
                  empty_before_s=list(before[-1]) if before else None, empty_mid_s=[list(e) for e in mid],
                  empty_after_s=list(after[0]) if after else None)
        tk["start_s"] = tk["empty_before_s"][0] if before else a
        tk["end_s"] = tk["empty_after_s"][1] if after else b
        # each camera's own empty stretches next to the take (they can be longer than the all-camera ones)
        tk["empty_per_camera_s"] = {}
        ov = lambda e, r: min(e[1], r[1]) - max(e[0], r[0])
        pick = lambda ek, r: (list(max(ek, key=lambda e: ov(e, r))) if r and ek and max(ov(e, r) for e in ek) > 0 else None)
        for k in cams:
            ek = res["cameras"][k]["empty"]
            tk["empty_per_camera_s"][k] = dict(before=pick(ek, tk["empty_before_s"]), after=pick(ek, tk["empty_after_s"]),
                                               mid=[pick(ek, m) for m in tk["empty_mid_s"]])
        takes.append(tk)
    out = dict(clock=f"seconds on {cfg['anchor']}'s takes timeline", claps_s=[c[0] for c in claps],
               empty_all_s=empties, takes=takes)
    print("\n  claps (heard by all cameras, loud): " + ", ".join(f"{c[0]:.3f}" for c in claps))
    print(f"  {'take':7} {'clap':>8} {'empty before':>15} {'speaker present':>17} {'empty inside':>15} {'empty after':>15}")
    f = lambda r: f"{r[0]:.1f}-{r[1]:.1f}" if r else "-"
    for tk in takes:
        print(f"  {tk['name']:7} {tk['clap_s'] if tk['clap_s'] is not None else '-':>8} {f(tk['empty_before_s']):>15} "
              f"{f(tk['speaker_s']):>17} {', '.join(f(m) for m in tk['empty_mid_s']) or '-':>15} {f(tk['empty_after_s']):>15}")
        print("          per camera: " + "; ".join(f"{k} {f(v['before'])} | {f(v['after'])}" for k, v in tk["empty_per_camera_s"].items()))
    print("  ->", save_json(cfg, "takes.json", out))
    plot_takes(cfg, tg, env, pres, cams, out, os.path.join(cfg["out"], "takes_timeline.png"))


def _close(m, n):
    """Fill False gaps shorter than n samples inside True runs."""
    m = m.copy()
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    for s, t in zip(e[1:-1:2], e[2::2]):
        if t - s < n:
            m[s:t] = True
    return m


CAM_COLORS = {"L": "#257de0", "C": "#f47230", "R": "#00b894"}   # categorical slots 1-3


def plot_takes(cfg, tg, env, pres, cams, out, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e4e4e4"
    fig, ax = plt.subplots(3, 1, figsize=(16, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3, 0.9]))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(grid)
        a.tick_params(colors=ink2, labelsize=9)
        a.grid(axis="x", color=grid, lw=0.6)
    a = ax[0]
    a.plot(tg[::5], np.minimum.reduce([env[k] for k in cams])[::5], color=ink2, lw=0.6)
    for c in out["claps_s"]:
        a.axvline(c, color=ink, lw=1, ls=(0, (2, 2)))
        a.text(c, a.get_ylim()[1] if False else 4.9, f" clap {c:.1f}", color=ink, fontsize=8, va="top")
    a.set_ylim(0, 5)
    a.set_title("Audio loudness, quietest camera (relative to each recording's p99.9)", loc="left", fontsize=10, color=ink)
    a = ax[1]
    for k in cams:
        p = pres[k]
        a.plot(p["t"][::2], 100 * p["dark"][::2], color=CAM_COLORS[k], lw=1.2, label=k)
    a.set_ylim(0, None)
    a.set_title("Share of each board covered by a dark silhouette (%)", loc="left", fontsize=10, color=ink)
    a.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
    for c in out["claps_s"]:
        a.axvline(c, color=ink, lw=0.8, ls=(0, (2, 2)))
    a = ax[2]
    for i, tk in enumerate(out["takes"]):
        for s in tk["speaker_segments_s"]:
            a.barh(1, s[1] - s[0], left=s[0], height=0.5, color="#5a5a5a")
        s = tk["speaker_s"]
        a.text((s[0] + s[1]) / 2, 1, tk["name"], color="white", ha="center", va="center", fontsize=9)
    for e in out["empty_all_s"]:
        a.barh(0, e[1] - e[0], left=e[0], height=0.5, color="#9dc8f7")
    a.set_yticks([0, 1], ["all boards empty", "speaker present"], fontsize=9, color=ink)
    a.set_ylim(-0.6, 1.6)
    a.set_xlabel(f"seconds on {cfg['anchor']}'s takes timeline (shared clock)", color=ink2, fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    print("  ->", png)


# -------------------------------------------------------------------------------------------- calibrate

def cmd_calib_detect(cfg):
    from hotair_lib import rigcal
    S = json.load(open(os.path.join(cfg["out"], "sync.json")))["calib"]
    t0, t1 = S["shared_span_s"]
    clips = {k: [os.path.join(cfg["clips_dir"], f) for f in c["calib"]] for k, c in cfg["cameras"].items()}
    rate = cfg.get("calibration", {}).get("detect_rate", 10)
    print(f"  looking for the board every {1 / rate:.2f} s from {t0:.1f} to {t1:.1f} s (shared clock)")
    dets = rigcal.detect_all(clips, {k: S[k]["offset_s"] for k in clips}, t0 + 0.05, t1 - 0.05, rate, cfg["charuco"])
    for k, d in dets.items():
        print(f"  {k}: board in {len(d)} samples, {np.mean([len(x[2]) for x in d]) if d else 0:.1f} corners on average")
    rigcal.save(dets, os.path.join(cfg["out"], "calib_detections.pkl"))


def cmd_calib_dense(cfg):
    """Every frame where the board is around (from the sparse pass), so the 60p cameras' corners can be
    interpolated to the 30p anchor's exact frame times."""
    from hotair_lib import rigcal
    S = json.load(open(os.path.join(cfg["out"], "sync.json")))["calib"]
    sparse = rigcal.load(os.path.join(cfg["out"], "calib_detections.pkl"))
    ts = np.sort(np.concatenate([[x[0] for x in d] for d in sparse.values()]))
    wins = []
    for t in ts:                                     # merge sparse sightings (any camera) into windows
        if wins and t - wins[-1][1] < 2.0:
            wins[-1][1] = t
        else:
            wins.append([t, t])
    wins = [(a - 0.5, b + 0.5) for a, b in wins if b - a > 0.5]
    print("  windows: " + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in wins))
    only = os.environ.get("ONLY_CAMS", "").split(",") if os.environ.get("ONLY_CAMS") else list(cfg["cameras"])
    clips = {k: [os.path.join(cfg["clips_dir"], f) for f in c["calib"]] for k, c in cfg["cameras"].items() if k in only}
    dets = rigcal.detect_dense(clips, {k: S[k]["offset_s"] for k in clips}, wins, cfg["charuco"])
    for k, d in dets.items():
        print(f"  {k}: board in {len(d)} frames")
    dst = os.path.join(cfg["out"], "calib_detections_dense.pkl")
    if os.path.exists(dst) and set(only) != set(cfg["cameras"]):
        old = rigcal.load(dst)
        old.update(dets)
        dets = old
    rigcal.save(dets, dst)


def _rel_inv(R, t):
    return R.T, -R.T @ t


def cmd_calib_fit(cfg):
    """Focal lengths, camera poses and background planes. World = the anchor camera's coordinates
    (metres; x right, y down, z forward along its optical axis)."""
    import cv2
    from hotair_lib import rigcal
    from hotair_lib.calibrate import make_board
    out = cfg["out"]
    cc = cfg.get("calibration", {})
    board = make_board(cfg["charuco"])
    A = cfg["anchor"]
    tls = timelines(cfg, "calib")
    size = (tls[A].width, tls[A].height)
    dense = rigcal.load(os.path.join(out, "calib_detections_dense.pkl"))
    tr = {k: rigcal.Tracks(d, tls[k].fps) for k, d in dense.items()}
    cams = list(tr)
    f_nom = {k: c["lens_mm"] / c["sensor_width_mm"] * size[0] for k, c in cfg["cameras"].items()}
    # 1. start values: focal-only per camera from slow views (the anchor's long lens sees the board almost
    #    orthographically, so its own focal-only fit is degenerate: start it at the nominal value)
    f0 = dict(f_nom)
    for k in cams:
        vs, last = [], -1
        for x in tr[k].t:
            r = tr[k].exact(x, 1e-3)
            if r and r[2] < 80 and len(r[0]) >= 12 and x - last > 0.25:
                vs.append((x, r[1].astype(np.float32), r[0]))
                last = x
        fo = rigcal.focal_only(vs, board, size, f_nom[k])
        print(f"  {k}: focal-only from {len(fo['views'])} slow views: {fo['f']:.0f} px "
              f"({fo['f'] / f_nom[k]:.3f} x nominal {f_nom[k]:.0f}), rms {fo['rms']:.2f} px")
        if k != A:
            f0[k] = fo["f"]
    # 2. joint bundle adjustment over simultaneous views (others interpolated to the anchor's frame times)
    max_speed = cc.get("max_speed_px_s", 150)
    times = tr[A].t[::cc.get("view_stride", 2)]

    def ba(delays, f_init, rel=None, drop=True):
        views = [v for v in rigcal.views_at(tr, A, times, delays, max_speed) if A in v[1]]
        K = {k: rigcal.K_of(f_init[k], size) for k in cams}
        if rel is None:
            rel = {k: rigcal.init_relative(views, K, board, A, k)[:2] for k in cams if k != A}
        for it in range(6):
            r = rigcal.bundle(views, cams, A, f_init, rel, board, size)
            worst = [max(r["per_view"][i].values()) for i in range(len(views))]
            bad = [i for i, w in enumerate(worst) if w > max(1.5, 4 * np.median(worst))]
            if not bad or not drop:
                break
            views = [v for i, v in enumerate(views) if i not in bad]
            f_init, rel = r["f"], r["rel"]
        r["views"] = views
        return r

    delays = {k: 0.0 for k in cams if k != A}
    r = ba(delays, f0)
    print(f"  bundle (no delay): {len(r['views'])} views, rms " + " ".join(f"{k} {v:.2f}" for k, v in r["rms"].items()))
    # 3. small per-camera time delay (rolling-shutter readouts differ between bodies), one camera at a time
    for k in delays:
        best = (sum(r["rms"].values()), 0.0)
        for d in np.arange(-0.02, 0.0201, 0.004):
            dd = dict(delays, **{k: float(d)})
            rr = ba(dd, r["f"], r["rel"], drop=False)
            best = min(best, (sum(rr["rms"].values()), float(d)))
        delays[k] = best[1]
        print(f"  delay {k}: {1000 * best[1]:+.0f} ms")
    r = ba(delays, r["f"], r["rel"])
    # native-resolution sub-pixel refinement of every frame the fit uses (and the far views), then refit
    Kt = {k: rigcal.K_of(r["f"][k], size) for k in cams}
    for k in cams:
        want = set()
        for t, v in r["views"]:
            if k in v:
                i = int(np.searchsorted(tr[k].t, t + delays.get(k, 0.0))) - 1
                want |= {int(tr[k].fi[j]) for j in (i, i + 1, i + 2) if 0 <= j < len(tr[k].fi)}
        for x in rigcal.far_poses(tr[k], Kt[k], board, 0.0):
            want.add(int(tr[k].fi[int(np.argmin(np.abs(tr[k].t - x[0])))]))
        paths = [os.path.join(cfg["clips_dir"], f) for f in cfg["cameras"][k]["calib"]]
        nb, nt, h0, h1 = rigcal.refine_dets(dense[k], paths, want, cfg["charuco"])
        print(f"  {k}: native-res refinement kept on {nb}/{nt} frames (planar-fit rms median {h0:.3f} -> {h1:.3f} px)")
        tr[k] = rigcal.Tracks(dense[k], tls[k].fps)
    rigcal.save(dense, os.path.join(out, "calib_detections_refined.pkl"))
    r = ba(delays, r["f"], r["rel"])
    print(f"  bundle: {len(r['views'])} views, rms " + " ".join(f"{k} {v:.2f}" for k, v in r["rms"].items()) +
          " px; f " + " ".join(f"{k} {r['f'][k]:.0f}+-{r['sigma'].get('f_' + k, 0):.0f}" for k in cams))
    K = {k: rigcal.K_of(r["f"][k], size) for k in cams}
    pose = {k: (np.array(r["rel"][k][0]), np.array(r["rel"][k][1])) for k in cams}
    centre = {k: -pose[k][0].T @ pose[k][1] for k in cams}
    # 4. cross-check: plain pairwise stereo with the fitted intrinsics, and the loop L -> anchor -> R
    pair = {}
    for a, b in [(A, k) for k in cams if k != A] + [tuple(k for k in cams if k != A)]:
        v = [(t, x) for t, x in r["views"] if a in x and b in x]
        da = [(t, x[a][1].astype(np.float32), x[a][0]) for t, x in v]
        db = [(t, x[b][1].astype(np.float32), x[b][0]) for t, x in v]
        st = rigcal.stereo_pair(da, db, K[a], K[b], board, size)
        if st:
            Ra, ta = pose[a]
            Rb, tb = pose[b]
            Rab, tab = Rb @ Ra.T, tb - Rb @ Ra.T @ ta       # bundle: x_b = Rab x_a + tab
            ang = np.degrees(np.linalg.norm(cv2.Rodrigues(st["R"] @ Rab.T)[0]))
            pair[f"{a}-{b}"] = dict(rms=st["rms"], views=st["views"], baseline_m=float(np.linalg.norm(st["T"])),
                                    baseline_bundle_m=float(np.linalg.norm(tab)), rot_diff_deg=float(ang),
                                    t_diff_m=float(np.linalg.norm(st["T"] - tab)))
            print(f"  stereo {a}-{b}: {st['views']} views, rms {st['rms']:.2f} px, baseline {np.linalg.norm(st['T']):.3f} m "
                  f"(bundle {np.linalg.norm(tab):.3f}), differs from bundle by {ang:.2f} deg, "
                  f"{100 * np.linalg.norm(st['T'] - tab):.1f} cm")
    # 5. background planes: slow board views well beyond the views used at the mark
    mark = {}
    for k in cams:
        d = []
        for i, (t, x) in enumerate(r["views"]):
            B_ = r["board_poses"][i]
            Rk, tk = pose[k]
            d.append(np.linalg.norm(Rk @ B_[3:] + tk))
        mark[k] = float(np.median(d))
    planes, far_all = {}, {}
    off = cc.get("screen_to_board_mm", 6) / 1000
    for k in cams:
        fp = rigcal.far_poses(tr[k], K[k], board, mark[k] + 0.6)
        if len(fp) >= 3:
            c0, n0, rms0, keep = rigcal.background_plane(fp, board)
            fp = [x for x, kk in zip(fp, keep) if kk]
        far_all[k] = fp
        if not fp:
            print(f"  {k}: no slow board views far beyond the mark: background plane unknown")
            continue
        for a_, b_ in rigcal.stretches([x[0] for x in fp]):
            print(f"  {k}: far board views {a_:.1f}-{b_:.1f} s")
        allc = board.getChessboardCorners().astype(np.float64)
        P = np.concatenate([allc @ R.T + t for _, R, t, _ in fp])          # camera coordinates
        c, n, rms = rigcal.fit_plane(P)
        if n @ c < 0:
            n = -n                                                          # normal points away from the camera
        c = c + off * n                                                     # the screen sits ~6 mm in front of the board
        Rk, tk = pose[k]
        cw, nw = Rk.T @ (c - tk), Rk.T @ n
        dist_axis = float((n @ c) / n[2])                                   # along the optical axis
        tilt = float(np.degrees(np.arccos(abs(n[2]))))
        planes[k] = dict(method="board (laptop screen) held flat against the dot board: robust plane through its corners, "
                                f"shifted {1000 * off:.0f} mm behind the screen", point_world_m=cw.tolist(), normal_world=nw.tolist(), point_cam_m=c.tolist(),
                         normal_cam=n.tolist(), distance_on_axis_m=dist_axis, tilt_to_axis_deg=tilt,
                         fit_rms_mm=1000 * rms, views=len(fp),
                         times_s=[[float(a_), float(b_)] for a_, b_ in rigcal.stretches([x[0] for x in fp])])
        print(f"  {k}: background plane {dist_axis:.2f} m along the axis (board at the mark ~{mark[k]:.2f} m), "
              f"tilted {tilt:.1f} deg to the axis, flatness {1000 * rms:.1f} mm rms over {len(fp)} views")
    # 6. save
    calib = dict(world="anchor camera coordinates: metres, x right, y down, z forward (OpenCV convention)",
                 anchor=A, image_size=list(size), projection="x_cam = R @ x_world + t; pixel = K @ x_cam / z "
                 "(no distortion, centred principal point; pixel centres at integers, image centre (w-1)/2)",
                 time_delays_s=delays, cameras={}, pair_checks=pair)
    for k in cams:
        Rk, tk = pose[k]
        e = dict(K=K[k].tolist(), dist=[0, 0, 0, 0, 0], R=Rk.tolist(), t=tk.tolist(), centre_world_m=centre[k].tolist(),
                 f_px=r["f"][k], f_sigma_px=r["sigma"].get("f_" + k), f_nominal_px=f_nom[k],
                 focal_mm_equiv=r["f"][k] / size[0] * cfg["cameras"][k]["sensor_width_mm"],
                 reproj_rms_px=r["rms"][k], board_at_mark_m=mark[k], model=cfg["cameras"][k]["model"],
                 lens_mm=cfg["cameras"][k]["lens_mm"], background_plane=planes.get(k))
        calib["cameras"][k] = e
    save_json(cfg, "calibration.json", calib)
    with open(os.path.join(out, "calibration_fit.pkl"), "wb") as fh:
        import pickle
        pickle.dump(dict(r=r, far=far_all, mark=mark), fh)
    summary_geometry(calib)
    print("  ->", os.path.join(out, "calibration.json"))


def summary_geometry(calib):
    cams = calib["cameras"]
    C = {k: np.array(c["centre_world_m"]) for k, c in cams.items()}
    ax = {k: np.array(c["R"])[2] for k, c in cams.items()}          # optical axis in world coordinates
    ks = list(cams)
    # where the optical axes pass closest to each other (the crossing point ~ the mark)
    Am, bm = np.zeros((3, 3)), np.zeros(3)
    for k in ks:
        P = np.eye(3) - np.outer(ax[k], ax[k])
        Am += P
        bm += P @ C[k]
    X = np.linalg.solve(Am, bm)
    print(f"  optical axes cross nearest to {np.round(X, 2)} m (world); miss distances " +
          ", ".join(f"{k} {100 * np.linalg.norm(np.cross(X - C[k], ax[k])):.0f} cm" for k in ks))
    for k in ks:
        bp = cams[k]["background_plane"]
        dz = ""
        if bp:
            n, p = np.array(bp["normal_world"]), np.array(bp["point_world_m"])
            s = n @ (p - C[k]) / (n @ ax[k])                           # axis hits the background at C + s*ax
            dz = f", axis meets its background {s:.2f} m away -> crossing point to background {s - (X - C[k]) @ ax[k]:.2f} m"
        print(f"  {k}: f {cams[k]['f_px']:.0f} px ({cams[k]['focal_mm_equiv']:.1f} mm), at {np.round(C[k], 2)} m, "
              f"{np.linalg.norm(X - C[k]):.2f} m from the crossing point{dz}")
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            print(f"  angle between {a} and {b} axes: {np.degrees(np.arccos(np.clip(ax[a] @ ax[b], -1, 1))):.1f} deg")


# ----------------------------------------------------------------------------------------------- scan

def take_refs(tk, k, length=3.0):
    """Empty-board stretches used as references for camera k in take tk: the end of the stretch before,
    the start of the one after, and the middle of any inside."""
    e = tk["empty_per_camera_s"][k]
    refs = []
    if e["before"]:
        refs.append([max(e["before"][0], e["before"][1] - 0.3 - length), e["before"][1] - 0.3])
    for m in e["mid"]:
        if m:
            c = (m[0] + m[1]) / 2
            refs.append([max(m[0] + 0.3, c - length / 2), min(m[1] - 0.3, c + length / 2)])
    if e["after"]:
        refs.append([e["after"][0] + 0.3, min(e["after"][1], e["after"][0] + 0.3 + length)])
    return [r for r in refs if r[1] - r[0] > 0.5]


def cmd_scan(cfg):
    import tempfile
    from hotair_lib import scan
    S = json.load(open(os.path.join(cfg["out"], "sync.json")))["takes"]
    T = json.load(open(os.path.join(cfg["out"], "takes.json")))
    d = os.path.join(cfg["out"], "scan")
    os.makedirs(d, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=d)
    for tk in T["takes"]:
        times = np.arange(tk["start_s"] + 0.5, tk["end_s"] - 0.5, 0.1)
        for k, c in cfg["cameras"].items():
            dst = os.path.join(d, f"{tk['name']}_{k}.npy")
            if os.path.exists(dst):
                continue
            paths = [os.path.join(cfg["clips_dir"], f) for f in c["takes"]]
            refs = take_refs(tk, k)
            rows = scan.scan_camera(paths, S[k]["offset_s"], refs, times, tmp)
            np.save(dst, rows)
            print(f"  {tk['name']} {k}: {len(rows)} samples, refs {refs}", flush=True)


# -------------------------------------------------------------------------------------------- package

PKG_NAME = "hotair_capture_2026-12-02"


def pkg_dirs(cfg):
    base = os.path.dirname(cfg["out"])
    return os.path.join(base, "build", PKG_NAME), os.path.join(base, "outbox", PKG_NAME)


def sha256(path, bs=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def write_manifest(root):
    files = []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            if rel == "manifest.json" or f == ".DS_Store":
                continue
            files.append(dict(path=rel, size=os.path.getsize(p), sha256=sha256(p)))
    files.sort(key=lambda x: x["path"])
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump(dict(package=os.path.basename(root), files=files), fh, indent=1)
    return files


def deliver(cfg, rels):
    """Copy verified files (relative paths) from the build folder to the outbox, check their hashes
    there, and rewrite the outbox manifest. Never writes anything half-done into the outbox."""
    import shutil
    build, outbox = pkg_dirs(cfg)
    for rel in rels:
        src, dst = os.path.join(build, rel), os.path.join(outbox, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        if os.path.getsize(src) > 50e6:             # big files: hard link (same disk, no second copy)
            if os.path.exists(tmp):
                os.remove(tmp)
            os.link(src, tmp)
        else:
            shutil.copy2(src, tmp)
            if sha256(tmp) != sha256(src):
                raise RuntimeError(f"copy of {rel} does not match")
        os.replace(tmp, dst)
    files = write_manifest(outbox)
    print(f"  delivered {len(rels)} file(s); outbox manifest lists {len(files)} files, "
          f"{sum(f['size'] for f in files) / 1e6:.1f} MB")


def cmd_package_base(cfg):
    """project.json, raw_clips.json, sync/, calib/, logs/ into the build folder, then the outbox."""
    import shutil
    from hotair_lib import rigcal
    build, _ = pkg_dirs(cfg)
    out = cfg["out"]
    for d in ("sync", "calib/detections", "logs"):
        os.makedirs(os.path.join(build, d), exist_ok=True)
    inv = json.load(open(os.path.join(out, "inventory.json")))
    S = json.load(open(os.path.join(out, "sync.json")))
    T = json.load(open(os.path.join(out, "takes.json")))
    cal = json.load(open(os.path.join(out, "calibration.json")))
    dmg = json.load(open(os.path.join(out, "damage.json")))
    sha = dict(reversed(l.split()) for l in open(os.path.join(out, "raw_sha256.txt")) if l.strip())
    # raw_clips.json
    clips = []
    for k, c in cfg["cameras"].items():
        for kind in ("calib", "takes"):
            tl_inv = inv[f"{k}_{kind}"]
            first = 0
            for n, f in enumerate(c[kind]):
                p = os.path.join(cfg["clips_dir"], f)
                from hotair_lib.timeline import probe_file
                pr = probe_file(p)
                clips.append(dict(camera=k, recording=kind, part=n + 1, of=len(c[kind]), filename=f,
                                  size=os.path.getsize(p), sha256=sha[f], frames=pr["frames"], fps=tl_inv["fps_exact"],
                                  first_frame_on_camera_timeline=first, start_on_camera_timeline_s=first / tl_inv["fps"],
                                  timecode=pr["timecode"], codec="h264 High 4:2:0 8-bit full range (yuvj420p)",
                                  damaged_spans_file_s=dmg.get(f, [])))
                first += pr["frames"]
    json.dump(dict(note="Raw clips are uploaded separately (not in this package). A camera's split files are one "
                        "continuous recording: frame i of the camera timeline is frame (i - first_frame_on_camera_timeline) "
                        "of the file it falls in; the timecodes chain with no gap.", clips=clips),
              open(os.path.join(build, "raw_clips.json"), "w"), indent=1)
    # project.json
    proj = dict(project="Hot Air (CMU Experimental Capture): 3-camera BOS of breath and speech, cold garage (~5 C)",
                shoot_date="2026-12-02", reference_clock=f"camera {cfg['anchor']}'s timeline (seconds), per recording "
                "(calib and takes are separate recordings with separate clocks)",
                cameras={k: dict(model=c["model"], lens=f"{c['lens_mm']} mm nominal", sensor_width_mm=c["sensor_width_mm"],
                                 width=3840, height=2160, fps=inv[f"{k}_takes"]["fps"], fps_exact=inv[f"{k}_takes"]["fps_exact"],
                                 views_background=f"dot board '{c['board']}'", calib_clips=c["calib"], take_clips=c["takes"],
                                 settings_from_metadata="1/125 s, f/7.1, " + ("ISO 6400, 210 mm" if k == "C" else "ISO 12800, 105 mm")
                                                        + "; 8-bit 4:2:0 H.264 (yuvj420p, full range)")
                         for k, c in cfg["cameras"].items()},
                layout="crossing: each camera looks through the speaker's mark at its own printed dot board on the far side",
                dot_boards=dict(R6II="1.05 x 1.45 m, 1.64 mm dots (sheets A/B)", R50="1.0 x 0.7 m, 0.48 mm dots",
                                generator="tools/make_bos_background.py (seeded, default seed 1)"),
                charuco=cfg["charuco"] | dict(shown_on="MacBook screen", note="square_mm measured on the screen"),
                measurements=dict(tape="none taken; geometry comes from the calibration (calib/cameras.json)",
                                  derived=dict(axes_cross_world_m=[0, 0, 6.06],
                                               camera_to_crossing_m={k: None for k in cfg["cameras"]},
                                               crossing_to_background_m={k: None for k in cfg["cameras"]})),
                known_issues=["Camera R (R6 II serial ...8530) writes a damaged block every 192 MiB (~6.9 s at 232 Mb/s): "
                              "0.0-0.55 s of video around each is unusable; listed in raw_clips.json and flagged per frame "
                              "in the flow files (usable=False). Same defect as 4E1A1799.MP4 earlier: check that body/card."])
    X = np.array([0, 0, 6.06])
    for k, c in cal["cameras"].items():
        o = np.array(c["centre_world_m"])
        a = np.array(c["R"])[2]
        bp = c["background_plane"]
        n, pp = np.array(bp["normal_world"]), np.array(bp["point_world_m"])
        sB = n @ (pp - o) / (n @ a)
        proj["measurements"]["derived"]["camera_to_crossing_m"][k] = round(float(np.linalg.norm(X - o)), 3)
        proj["measurements"]["derived"]["crossing_to_background_m"][k] = round(float(sB - (X - o) @ a), 3)
    json.dump(proj, open(os.path.join(build, "project.json"), "w"), indent=1)
    # sync
    offs = dict(convention="time_in_camera_timeline = time_on_reference_clock + offset_s (float64 seconds, sub-frame). "
                           "Camera timeline = the camera's split files read in sequence; frame i at i / fps.",
                reference_camera=cfg["anchor"], method="audio onset cross-correlation, 200 Hz coarse then 2 kHz fine with "
                "sub-sample peak; strength = best peak / next best (>3 solid). Calibration offsets confirmed by the loudest "
                "clap pair (within 2 ms); every take slice checked on its own (within 5.3 ms).",
                calib=S["calib"], takes=S["takes"],
                calib_time_delays_s=cal.get("time_delays_s"))
    json.dump(offs, open(os.path.join(build, "sync", "offsets.json"), "w"), indent=1)
    tk = dict(clock=T["clock"], claps_s=T["claps_s"], takes=[], empty_all_cameras_s=T["empty_all_s"])
    for t in T["takes"]:
        tk["takes"].append(dict(name=t["name"], start_s=t["start_s"], end_s=t["end_s"], clap_s=t["clap_s"],
                                speaker_s=t["speaker_s"], speaker_segments_s=t["speaker_segments_s"],
                                empty_before_s=t["empty_before_s"], empty_inside_s=t["empty_mid_s"],
                                empty_after_s=t["empty_after_s"], empty_per_camera_s=t["empty_per_camera_s"],
                                notes="speaker stepped out at 543.5-547.3 s and came back without a clap (same take)"
                                if t["empty_mid_s"] else ""))
    json.dump(tk, open(os.path.join(build, "sync", "takes.json"), "w"), indent=1)
    shutil.copy2(os.path.join(out, "takes_timeline.png"), os.path.join(build, "sync", "takes_timeline.png"))
    # bad frames: same detector as the flow code (hotair_lib.bosflow.detect_damage)
    from hotair_lib import bosflow
    bad = []
    for k, c in cfg["cameras"].items():
        for kind in ("calib", "takes"):
            f0 = 0
            for f in c[kind]:
                p = os.path.join(cfg["clips_dir"], f)
                from hotair_lib.timeline import probe_file
                pr = probe_file(p)
                fps = float(pr["fps"])
                rngs, spans = bosflow.detect_damage(p, f0, fps, os.path.join(out, "damage_cache"))
                off = S[kind][k]["offset_s"]
                bad.append(dict(camera=k, recording=kind, file=f, frame0_on_camera_timeline=f0,
                                spans=[dict(file_s=[a, b], camera_frames=r, ref_clock_s=[r[0] / fps - off, r[1] / fps - off],
                                            n_frames=r[1] - r[0] + 1) for (a, b), r in zip(spans, rngs)]))
                f0 += pr["frames"]
    json.dump(dict(detector="hotair_lib/bosflow.py detect_damage -> tools/bos_single.py damaged_spans: every video packet "
                            "is parsed; a packet with a zero or impossible NAL length or 3 zero bytes inside a NAL is broken. "
                            "A broken non-reference frame spoils itself; a broken reference frame spoils everything to the next "
                            "keyframe. camera_frames is widened by one frame each side (inclusive).",
                   rule="frames in these spans get usable=False in the flow files and zero weight; never interpolated",
                   clips=bad), open(os.path.join(build, "sync", "bad_frames.json"), "w"), indent=1)
    # calib/cameras.json
    cams = {}
    for k, c in cal["cameras"].items():
        K = np.array(c["K"])
        cams[k] = dict(model=c["model"], image_size=[3840, 2160], fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], K=c["K"],
                       dist=[0, 0, 0, 0, 0], R=c["R"], t=c["t"], centre_world_m=c["centre_world_m"],
                       f_sigma_px=c["f_sigma_px"], f_nominal_px=c["f_nominal_px"], focal_mm_equiv=c["focal_mm_equiv"],
                       reprojection_rms_px=c["reproj_rms_px"], board_at_mark_m=c["board_at_mark_m"],
                       background_plane=c["background_plane"],
                       intrinsics_method="focal length only (square pixels, principal point at the image centre, no "
                                         "distortion), from the joint bundle adjustment of all three cameras",
                       extrinsics_method="joint bundle adjustment over simultaneous board views (other cameras' corners "
                                         "interpolated to the anchor's frame times), robust loss, worst views dropped")
    calj = dict(world=cal["world"], anchor=cal["anchor"], projection=cal["projection"],
                pixel_convention="native 3840x2160 pixels; pixel centres at integer coordinates; cx = (3840-1)/2",
                time_delays_s=cal["time_delays_s"], pair_checks=cal["pair_checks"], cameras=cams,
                detection="ChArUco 8x5 DICT_5X5_100, 28.36 mm squares on a MacBook screen; detected at 1920 px (as is, "
                          "CLAHE, gamma 2; tolerant marker decoding), corners per frame refined on the native 4K frame where "
                          "that fits the planar board better (homography residual), every frame in the board windows; "
                          "damaged frames (camera R) skipped")
    json.dump(calj, open(os.path.join(build, "calib", "cameras.json"), "w"), indent=1)
    for f in ("calibration_detections.png", "rig_topdown.png"):
        shutil.copy2(os.path.join(out, f), os.path.join(build, "calib", "detections", f))
    dets = rigcal.load(os.path.join(out, "calib_detections_refined.pkl"))
    for k, d in dets.items():
        n = np.array([len(x[2]) for x in d])
        np.savez_compressed(os.path.join(build, "calib", "detections", f"charuco_{k}.npz"),
                            t_ref_s=np.array([x[0] for x in d]), frame_index=np.array([x[3] for x in d]),
                            count=n, offsets=np.r_[0, np.cumsum(n)], ids=np.concatenate([x[2] for x in d]).astype(np.int16),
                            corners_px=np.concatenate([x[1] for x in d]).astype(np.float32),
                            note=np.array("corners of detection j: corners_px[offsets[j]:offsets[j+1]] (native px), ids "
                                          "likewise (ChArUco corner ids); t_ref_s on the calibration reference clock"))
    for f in os.listdir(out):
        if f.endswith(".log"):
            shutil.copy2(os.path.join(out, f), os.path.join(build, "logs", f))
    rels = []
    for dp, _, fs in os.walk(build):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), build)
            if not rel.startswith(("flow", "previews")) and rel != "manifest.json" and f != ".DS_Store":
                rels.append(rel)
    for rel in rels:                                         # verify: JSON parses, npz loads
        p = os.path.join(build, rel)
        if p.endswith(".json"):
            json.load(open(p))
        if p.endswith(".npz"):
            np.load(p).files
    print(f"  built {len(rels)} files in {build}")
    deliver(cfg, rels)


# ----------------------------------------------------------------------------------------------- jobs

FLOW_PARAMS = dict(store_factor=1, ref_frames=120, ref_span_s=8.0, mask_blur_px=16, dark=0.45, mask_grow_px=32, conf_ramp_px=64,
                   norm_px=12)


def ref_stretches(tk, k, t0, t1):
    """Nearest empty stretches before and after the window for camera k: (stretch, side) each."""
    e = tk["empty_per_camera_s"][k]
    before = [e["before"]] + [m for m in e["mid"] if m and m[1] <= t0]
    after = [m for m in e["mid"] if m and m[0] >= t1] + [e["after"]]
    A = max([b for b in before if b], key=lambda x: x[1])
    Bs = min([b for b in after if b], key=lambda x: x[0])
    return dict(stretch_s=[A[0], A[1] - 0.3], side="end"), dict(stretch_s=[Bs[0] + 0.3, Bs[1]], side="start")


def camera_sources(cfg, k, inv_key):
    from hotair_lib.timeline import probe_file
    src, f0 = [], 0
    dmg = json.load(open(os.path.join(cfg["out"], "damage.json")))
    for f in cfg["cameras"][k]["takes"]:
        p = os.path.join(cfg["clips_dir"], f)
        pr = probe_file(p)
        fps = float(pr["fps"])
        src.append(dict(path=f, frame0=f0))
        f0 += pr["frames"]
    return src


def make_jobs(cfg, windows, outdir, flow_root):
    S = json.load(open(os.path.join(cfg["out"], "sync.json")))["takes"]
    T = {t["name"]: t for t in json.load(open(os.path.join(cfg["out"], "takes.json")))["takes"]}
    inv = json.load(open(os.path.join(cfg["out"], "inventory.json")))
    os.makedirs(outdir, exist_ok=True)
    out = []
    for w in windows:
        for k in cfg["cameras"]:
            A, Bs = ref_stretches(T[w["take"]], k, w["t0_s"], w["t1_s"])
            job = dict(camera=k, fps=inv[f"{k}_takes"]["fps"], offset_s=S[k]["offset_s"],
                       window=dict(name=w["name"], take=w["take"], t0_s=w["t0_s"], t1_s=w["t1_s"]),
                       refA=A, refB=Bs, params=dict(FLOW_PARAMS), dis={}, sources=camera_sources(cfg, k, f"{k}_takes"),
                       raw_dir=cfg["clips_dir"],
                       out=f"flow/{w['name']}/{k}.npz")
            p = os.path.join(outdir, f"{w['name']}_{k}.json")
            json.dump(job, open(p, "w"), indent=1)
            out.append(p)
    return out


# ----------------------------------------------------------------------------------------------- clip

def verify_flow(path):
    """Checks a flow npz: keys, shapes, dtypes, finite values, valid/usable sanity. Returns a summary dict."""
    z = np.load(path)
    need = ["dx", "dy", "valid", "confidence", "t", "frame_index", "usable", "scale_to_native", "noise_px",
            "shake_global", "shake_rows", "shake_cols", "ref_frames", "meta"]
    miss = [k for k in need if k not in z.files]
    assert not miss, f"missing keys {miss}"
    T = len(z["t"])
    s = int(z["scale_to_native"])
    for k in ("dx", "dy", "valid", "confidence"):
        assert z[k].shape == (T, 2160 // s, 3840 // s), (k, z[k].shape)
    assert z["dx"].dtype == np.float16 and z["valid"].dtype == bool
    assert np.all(np.diff(z["frame_index"]) == 1), "frames not consecutive"
    assert np.all(np.diff(z["t"]) > 0)
    dx = z["dx"]
    assert np.isfinite(dx[:, ::8, ::8]).all() and np.isfinite(z["dy"][:, ::8, ::8]).all()
    meta = json.loads(str(z["meta"]))
    return dict(frames=T, valid=float(z["valid"][:, ::4, ::4].mean()), usable=int(z["usable"].sum()),
                noise_px=[float(x) for x in z["noise_px"]], t=[float(z["t"][0]), float(z["t"][-1])],
                p99_abs=float(np.percentile(np.abs(dx[:, ::4, ::4][z["valid"][:, ::4, ::4]].astype(np.float32)), 99)),
                size_gb=os.path.getsize(path) / 1e9, refs=[meta["references"]["A"]["half_vs_half_flow_rms_px"],
                                                            meta["references"]["B"]["half_vs_half_flow_rms_px"]])


def cmd_deliver_flow(cfg):
    """bos_rig.py deliver-flow rig.json WINDOW CAM SRC_ROOT [--box REMOTE]: verify, move into the build, deliver to
    the outbox, rclone copy (never sync) the new files to Box."""
    import shutil, subprocess
    w, k, src_root = sys.argv[3], sys.argv[4], sys.argv[5]
    build, outbox = pkg_dirs(cfg)
    rels = []
    for ext in (".npz", ".json"):
        rel = f"flow/{w}/{k}{ext}"
        os.makedirs(os.path.dirname(os.path.join(build, rel)), exist_ok=True)
        shutil.move(os.path.join(src_root, rel), os.path.join(build, rel))
        rels.append(rel)
    v = verify_flow(os.path.join(build, rels[0]))
    print(f"  verified {rels[0]}: {json.dumps(v)}")
    deliver(cfg, rels)
    if "--box" in sys.argv:
        remote = sys.argv[sys.argv.index("--box") + 1]
        for rel in rels + ["manifest.json"]:
            subprocess.run(["rclone", "copyto", os.path.join(outbox, rel), f"{remote}/{rel}"], check=True)
        print(f"  copied to {remote}")


def cmd_jobs_takes(cfg):
    """bos_rig.py jobs-takes rig.json JOBDIR [WINDOW_S]: v2 jobs (blosc2 folders) covering every speaker segment of
    every take in consecutive windows (default 10 s), all three cameras; references cached per take segment."""
    jobdir = sys.argv[3]
    wlen = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
    T = json.load(open(os.path.join(cfg["out"], "takes.json")))["takes"]
    wins = []
    for tk in T:
        for s0, s1 in tk["speaker_segments_s"]:
            n = max(1, int(np.ceil((s1 - s0) / wlen)))
            edges = np.linspace(s0, s1, n + 1)
            for a, b in zip(edges[:-1], edges[1:]):
                wins.append(dict(name=f"{tk['name']}_{a:07.2f}", take=tk["name"], t0_s=float(a), t1_s=float(b)))
    paths = make_jobs(cfg, wins, jobdir, None)
    for p in paths:
        j = json.load(open(p))
        j["params"]["store"] = "b2"
        j["params"]["flow_quant_px"] = 0.001
        j["out"] = f"flow_takes/{j['window']['take']}/{j['window']['name']}/{j['camera']}"
        j["refs_cache_dir"] = "refs_cache"
        json.dump(j, open(p, "w"), indent=1)
    print(f"  {len(wins)} windows x {len(cfg['cameras'])} cameras = {len(paths)} jobs in {jobdir}")


def cmd_jobs(cfg):
    """bos_rig.py jobs rig.json windows.json JOBDIR FLOWROOT"""
    w = json.load(open(sys.argv[3]))["windows"]
    for p in make_jobs(cfg, w, sys.argv[4], sys.argv[5]):
        print("  " + p)


def cmd_clip(cfg, kind, t0, t1, dst, width=640):
    """All cameras side by side between t0 and t1 on the shared clock, with the anchor's sound."""
    import subprocess
    import tempfile
    import cv2
    S = json.load(open(os.path.join(cfg["out"], "sync.json")))[kind]
    tls = timelines(cfg, kind)
    anchor = cfg["anchor"]
    fps = tls[anchor].fps
    n = int((t1 - t0) * fps)
    ts = t0 + np.arange(n) / fps
    gens = {}
    for k, tl in tls.items():           # each camera read once, sequentially; pick the frame nearest each time
        idx = np.round((ts + S[k]["offset_s"]) * tl.fps).astype(int)
        gens[k] = (idx, tl.read(idx[0], idx[-1] - idx[0] + 1, width=width, color=True))
    H = int(round(tls[anchor].height * width / tls[anchor].width / 2) * 2)
    sr = 48000
    a = tls[anchor].audio(sr)
    seg = a[int(t0 * sr):int(t1 * sr)]
    wav = tempfile.NamedTemporaryFile(suffix=".raw", delete=False).name
    (np.clip(seg, -32768, 32767).astype(np.int16)).tofile(wav)
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                          f"{width * len(tls)}x{H}", "-r", str(fps), "-i", "-", "-f", "s16le", "-ar", str(sr), "-ac", "1",
                          "-i", wav, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-shortest", dst], stdin=subprocess.PIPE)
    cur = {k: (-1, None) for k in tls}
    for j, t in enumerate(ts):
        tiles = []
        for k in tls:
            idx, g = gens[k]
            want = idx[j] - idx[0]
            i, f = cur[k]
            while i < want:
                f = next(g, f)
                i += 1
            cur[k] = (i, f)
            im = f.copy()
            cv2.putText(im, f"{k}  {t:.2f}s", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(im)
        p.stdin.write(np.hstack(tiles).tobytes())
    p.stdin.close()
    p.wait()
    os.remove(wav)
    print("  ->", dst)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cfg = load(sys.argv[2])
    if sys.argv[1] == "clip":     # bos_rig.py clip rig.json takes|calib T0 T1 out.mp4
        return cmd_clip(cfg, sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6])
    {"inventory": cmd_inventory, "sync": cmd_sync, "thumbs": cmd_thumbs, "takes": cmd_takes,
     "calib-detect": cmd_calib_detect, "calib-dense": cmd_calib_dense,
     "calib-fit": cmd_calib_fit, "scan": cmd_scan, "package-base": cmd_package_base, "jobs": cmd_jobs, "jobs-takes": cmd_jobs_takes, "deliver-flow": cmd_deliver_flow}[sys.argv[1]](cfg)


if __name__ == "__main__":
    main()
