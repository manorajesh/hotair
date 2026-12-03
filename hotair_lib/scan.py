"""Quick proxy BOS scan of the takes, only for choosing hero windows (nothing here is stored as data).

Every camera is sampled every `step` seconds of the shared clock at 960 px wide. Activity is measured only
in a band in front of the head: outside the silhouette by at least ~30 native px, within ~250 native px of
it, above shoulder level, and away from silhouette edges that moved since the previous sample (hands,
head turns). Body motion = how fast the silhouette area changes.
"""
import multiprocessing as mp

import cv2
import numpy as np

from .bosrig import Measurer, median_ref, B
from .timeline import Timeline

W_SCAN = 960


def _job(job):
    paths, offset, times, refs_npz = job
    cv2.setNumThreads(1)
    tl = Timeline(paths)
    H = int(round(tl.height * W_SCAN / tl.width / 2) * 2)
    z = np.load(refs_npz)
    refs = [(float(z[f"t{n}"]), z[f"r{n}"]) for n in range(int(z["n"]))]
    meas = Measurer(refs, W_SCAN, H, W_SCAN, H, 12, 24, 0.0)
    full = tl.width / W_SCAN
    s = W_SCAN / 3840
    m_in, m_out = max(2, int(round(30 * s))), int(round(250 * s))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m_in + 1, 2 * m_in + 1))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m_out + 1, 2 * m_out + 1))
    idx = np.round((np.asarray(times) + offset) * tl.fps).astype(int)
    want = {int(i): t for i, t in zip(idx, times)}
    out, prev = [], None
    for gi, f, filled in tl.read_flagged(int(idx.min()), int(idx.max() - idx.min() + 1), width=W_SCAN):
        if gi not in want:
            continue
        t = want[gi]
        if filled or tl.bad(gi):
            out.append((t, np.nan, np.nan, np.nan, 1))
            prev = None
            continue
        meas.reset()
        dx, dy, v, _, fgshare = meas(f, t)
        g = f.astype(np.float32)
        ws = meas.weights(t)
        refb = sum(w * r for w, r in zip(ws, meas.refb))
        ratio = cv2.GaussianBlur(g, (0, 0), meas.msig) / np.maximum(refb, 1.0)
        kk = float(np.median(ratio[meas.lit])) if meas.lit.any() else 1.0
        fg = (meas.lit & (ratio < meas.dark * kk)).astype(np.uint8)
        band = (cv2.dilate(fg, k_out) > 0) & ~(cv2.dilate(fg, k_in) > 0) & v
        if fg.any():
            rows = np.flatnonzero(fg.any(1))
            band[rows[0] + int(0.45 * H):] = False                    # head height and a little below
        motion = np.nan
        if prev is not None:
            moved = cv2.dilate((fg ^ prev).astype(np.uint8), k_in) > 0
            band &= ~moved
            motion = float((fg ^ prev).mean())
        prev = fg
        mag = np.hypot(dx, dy) * full
        act = float(np.percentile(mag[band], 99)) if band.sum() > 300 else np.nan
        out.append((t, act, motion, float(fg.mean()), 0))
    return out


def scan_camera(paths, offset, refs, times, tmpdir, jobs=12):
    """refs: [(t0, t1), ...] empty stretches (shared clock). Returns array rows (t, act, motion, fgshare, bad)."""
    tl = Timeline(paths)
    H = int(round(tl.height * W_SCAN / tl.width / 2) * 2)
    rr = [((a + b) / 2, median_ref(tl, a, b, offset, W_SCAN)) for a, b in refs]
    rr.sort(key=lambda r: r[0])
    f = f"{tmpdir}/refs_{abs(hash((tuple(paths), tuple(map(tuple, refs))))) % 10 ** 8}.npz"
    np.savez(f, n=len(rr), **{f"t{n}": r[0] for n, r in enumerate(rr)}, **{f"r{n}": r[1] for n, r in enumerate(rr)})
    parts = [p for p in np.array_split(np.asarray(times), jobs * 2) if len(p)]
    with mp.get_context("spawn").Pool(jobs) as pool:
        res = pool.map(_job, [(paths, offset, p.tolist(), f) for p in parts])
    return np.array(sorted([x for r in res for x in r]))
