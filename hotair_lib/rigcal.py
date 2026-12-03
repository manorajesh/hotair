"""Calibration of the BOS rig from the ChArUco board on a laptop screen.

Detection: every calibration clip is sampled at the same moments on the shared clock (so board views
are simultaneous across cameras). The board is looked for at 1920 px wide in three versions of each
frame (as is, CLAHE, gamma 2: the bright screen blooms in the soft views) with tolerant marker
decoding; corners are reported in full-resolution pixels (ChArUco's own sub-pixel refinement at 1920).
"""
import multiprocessing as mp
import pickle

import cv2
import numpy as np

from .calibrate import make_board
from .timeline import Timeline


DETECT_W = 1920


def detector(board):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMax = 63
    p.minMarkerPerimeterRate = 0.01
    p.perspectiveRemoveIgnoredMarginPerCell = 0.35     # read the bit centres only: the white bits bloom
    p.perspectiveRemovePixelPerCell = 8
    p.errorCorrectionRate = 1.0
    p.maxErroneousBitsInBorderRate = 0.6
    return cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), p)


def detect_frame(det, small, clahe, lut, scale):
    """Corners (Nx2, full-res pixels = small-frame pixels x scale) and ids of the board, or None.
    The frame is looked at as is, CLAHE-enhanced and with gamma 2 (the bright screen blooms in soft views);
    the version with the most corners wins. ChArUco's own sub-pixel corners at 1920 px are kept: refining
    them again on the 4K frame made them worse (homography residual 2-4 px instead of ~0.4 px), because the
    soft, blooming corners are wider than any small refinement window."""
    best = None
    for img in (small, clahe.apply(small), cv2.LUT(small, lut)):
        cc, ci, _, _ = det.detectBoard(img)
        if ci is not None and (best is None or len(ci) > len(best[1])):
            best = (cc.reshape(-1, 2) * scale, ci.ravel())
    if best is None or len(best[1]) < 6:
        return None
    return best[0].astype(np.float32), best[1]


def _job(job):
    paths, offset, times, board_cfg = job
    cv2.setNumThreads(1)
    tl = Timeline(paths)
    board = make_board(board_cfg)
    det = detector(board)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    lut = (255 * (np.arange(256) / 255.0) ** 2.0).astype(np.uint8)
    idx = np.round((np.asarray(times) + offset) * tl.fps).astype(int)
    want = {}
    for t, i in zip(times, idx):
        want.setdefault(int(i), t)
    i0, i1 = int(idx.min()), int(idx.max())
    out = []
    for j, f in enumerate(tl.read(i0, i1 - i0 + 1, width=DETECT_W)):
        i = i0 + j
        if i not in want:
            continue
        r = detect_frame(det, f, clahe, lut, tl.width / DETECT_W)
        if r is not None:
            # time on the shared clock of the frame actually used (nearest to the sample time)
            out.append((i / tl.fps - offset, r[0], r[1]))
    return out


def detect_all(clips, offsets, t0, t1, rate, board_cfg, jobs=12, log=print):
    """clips: {cam: [paths]}, offsets: {cam: s}. Returns {cam: [(t_shared, corners, ids)]} sorted by time."""
    times = np.arange(t0, t1, 1.0 / rate)
    nchunk = max(1, jobs * 2 // len(clips))
    work, owner = [], []
    for k, paths in clips.items():
        for ch in np.array_split(times, nchunk):
            if len(ch):
                work.append((paths, offsets[k], ch.tolist(), board_cfg))
                owner.append(k)
    dets = {k: [] for k in clips}
    with mp.get_context("spawn").Pool(jobs) as pool:
        for n, (k, r) in enumerate(zip(owner, pool.imap(_job, work)), 1):
            dets[k] += r
            log(f"  detection chunk {n}/{len(work)} ({k}): {len(r)} frames with the board", flush=True)
    for k in dets:
        dets[k].sort(key=lambda x: x[0])
    return dets


def _dense_job(job):
    paths, offset, i0, i1, board_cfg = job
    cv2.setNumThreads(1)
    tl = Timeline(paths)
    det = detector(make_board(board_cfg))
    clahe = cv2.createCLAHE(3.0, (8, 8))
    lut = (255 * (np.arange(256) / 255.0) ** 2.0).astype(np.uint8)
    out = []
    for gi, f, filled in tl.read_flagged(i0, i1 - i0, width=DETECT_W):
        if filled or tl.bad(gi):                       # damaged packets: frame missing or corrupted
            continue
        r = detect_frame(det, f, clahe, lut, tl.width / DETECT_W)
        if r is not None:
            out.append((gi, gi / tl.fps - offset, r[0], r[1]))
    return out


def detect_dense(clips, offsets, windows, board_cfg, jobs=12, log=print):
    """Every native frame of every camera whose shared time falls in one of the windows.
    Returns {cam: [(t_shared, corners, ids, frame_index)]}."""
    work, owner = [], []
    for k, paths in clips.items():
        tl = Timeline(paths)
        for a, b in windows:
            i0, i1 = int(np.ceil((a + offsets[k]) * tl.fps)), int((b + offsets[k]) * tl.fps)
            n = max(1, (i1 - i0) // 300)
            for c in np.array_split(np.arange(i0, i1), n):
                work.append((paths, offsets[k], int(c[0]), int(c[-1]) + 1, board_cfg))
                owner.append(k)
    dets = {k: [] for k in clips}
    with mp.get_context("spawn").Pool(jobs) as pool:
        for n, (k, r) in enumerate(zip(owner, pool.imap(_dense_job, work)), 1):
            dets[k] += [(t, c, ids, i) for i, t, c, ids in r]
            if n % 6 == 0 or n == len(work):
                log(f"  dense detection {n}/{len(work)} chunks", flush=True)
    for k in dets:
        dets[k].sort(key=lambda x: x[0])
    return dets


def save(dets, path):
    with open(path, "wb") as fh:
        pickle.dump(dets, fh)


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ------------------------------------------------------------------------------------------------ fit

Z5 = np.zeros(5)


def motion(dets, k):
    """Largest median corner displacement (px) to the neighbouring samples (same ids), or inf."""
    t, c, ids = dets[k]
    m = dict(zip(ids.tolist(), c))
    v = []
    for j in (k - 1, k + 1):
        if 0 <= j < len(dets) and abs(dets[j][0] - t) < 0.16:
            mm = dict(zip(dets[j][2].tolist(), dets[j][1]))
            com = [i for i in m if i in mm]
            if len(com) >= 6:
                v.append(np.median([np.linalg.norm(m[i] - mm[i]) for i in com]))
    return max(v) if len(v) == 2 else np.inf


def still(dets, max_px):
    return [d for k, d in enumerate(dets) if motion(dets, k) < max_px]


def K_of(f, size):
    w, h = size
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], float)


def focal_only(views, board, size, f0):
    """Focal length (px) with a centred principal point and no distortion; worst views dropped until the
    per-view error is small. Returns f, its 1-sigma, rms, kept views, per-view board poses."""
    allc = board.getChessboardCorners().astype(np.float32)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    views = list(views)
    while True:
        obj = [allc[ids] for _, _, ids in views]
        img = [c.astype(np.float32) for _, c, _ in views]
        rms, K, _, rv, tv, sdi, _, pve = cv2.calibrateCameraExtended(obj, img, size, K_of(f0, size), Z5.copy(),
                                                                     flags=flags)
        pve = pve.ravel()
        w = int(np.argmax(pve))
        if pve[w] < max(1.0, 3 * np.median(pve)) or len(views) <= 8:
            break
        views.pop(w)
    return dict(f=float(K[0, 0]), f_sigma=float(sdi[0, 0]), rms=float(rms), views=views,
                poses=[(cv2.Rodrigues(r)[0], t.ravel()) for r, t in zip(rv, tv)])


def stereo_pair(dA, dB, KA, KB, board, size, log=print):
    """Pose of camera B relative to A, x_B = R x_A + T, from simultaneous still views (both lists already
    filtered to still frames), roughly one per pose, worst views dropped one by one."""
    allc = board.getChessboardCorners().astype(np.float32)
    tB = np.array([x[0] for x in dB])
    items = []
    for ta, ca, ia in dA:
        if not len(tB):
            break
        j = int(np.argmin(np.abs(tB - ta)))
        if abs(tB[j] - ta) > 0.05:
            continue
        com = np.intersect1d(ia, dB[j][2])
        if len(com) < 8:
            continue
        mA, mB = dict(zip(ia.tolist(), ca)), dict(zip(dB[j][2].tolist(), dB[j][1]))
        items.append((ta, allc[com], np.array([mA[i] for i in com], np.float32),
                      np.array([mB[i] for i in com], np.float32)))
    sel = []
    for it in items:                                   # one view per 0.3 s at most
        if not sel or it[0] - sel[-1][0] > 0.3:
            sel.append(it)
    if len(sel) < 4:
        return None
    while True:
        rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
            [x[1] for x in sel], [x[2] for x in sel], [x[3] for x in sel], KA, Z5, KB, Z5, size,
            flags=cv2.CALIB_FIX_INTRINSIC)
        e = []
        for _, o, pa, pb in sel:                       # each view: board pose from A, predicted in B
            Ra, ta, _ = board_pose(pa, np.arange(len(o)), KA, None, obj=o)
            P, _ = cv2.projectPoints(o, cv2.Rodrigues(R @ Ra)[0], R @ ta + T.ravel(), KB, Z5)
            e.append(float(np.sqrt(np.mean(np.sum((P.reshape(-1, 2) - pb) ** 2, 1)))))
        e = np.array(e)
        w = int(np.argmax(e))
        if (e[w] < max(1.5, 3 * np.median(e))) or len(sel) <= 6:
            break
        sel.pop(w)
    return dict(R=R, T=T.ravel(), rms=float(rms), views=len(sel), times=[x[0] for x in sel],
                view_err=e.tolist())


def board_pose(c, ids, K, board, obj=None):
    """Board pose in the camera (x_cam = R x_board + t) and the rms reprojection error."""
    o = (board.getChessboardCorners().astype(np.float32)[ids] if obj is None else obj).astype(np.float32)
    ok, rv, tv = cv2.solvePnP(o, c.astype(np.float32), K, Z5, flags=cv2.SOLVEPNP_IPPE)
    rv, tv = cv2.solvePnPRefineLM(o, c.astype(np.float32), K, Z5, rv, tv)
    P, _ = cv2.projectPoints(o, rv, tv, K, Z5)
    err = float(np.sqrt(np.mean(np.sum((P.reshape(-1, 2) - c) ** 2, 1))))
    return cv2.Rodrigues(rv)[0], tv.ravel(), err


def board_centre(board):
    sx, sy = board.getChessboardSize()
    sq = board.getSquareLength()
    return np.array([sx * sq / 2, sy * sq / 2, 0.0])


# ------------------------------------------------------------------------- simultaneous views, rig fit

class Tracks:
    """One camera's dense detections; corners interpolated linearly in time between neighbouring frames."""

    def __init__(self, dets, fps):
        self.fps = fps
        self.t = np.array([d[0] for d in dets])
        self.m = [dict(zip(d[2].tolist(), d[1])) for d in dets]
        self.fi = np.array([d[3] for d in dets])

    def at(self, t):
        """(ids, xy, speed px/s) at shared time t, or None."""
        i = int(np.searchsorted(self.t, t)) - 1
        if i < 0 or i + 1 >= len(self.t) or self.fi[i + 1] - self.fi[i] != 1:
            return None
        a, b = self.m[i], self.m[i + 1]
        com = [k for k in a if k in b]
        if len(com) < 6:
            return None
        w = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        A = np.array([a[k] for k in com])
        B = np.array([b[k] for k in com])
        sp = float(np.median(np.linalg.norm(B - A, axis=1)) * self.fps)
        return np.array(com), (1 - w) * A + w * B, sp

    def exact(self, t, tol):
        i = int(np.argmin(np.abs(self.t - t))) if len(self.t) else -1
        if i < 0 or abs(self.t[i] - t) > tol:
            return None
        ids = np.array(sorted(self.m[i]))
        xy = np.array([self.m[i][k] for k in ids])
        prev = self.at(self.t[i] - 0.5 / self.fps)
        return ids, xy, prev[2] if prev else np.inf


def rt_inv(R, t):
    return R.T, -R.T @ t


def views_at(tracks, anchor, times, delays, max_speed, min_corners=8):
    """For each anchor frame time: {cam: (ids, xy)} for cameras that see the board then (anchor exactly,
    others interpolated at t + delay[cam]) and move slower than max_speed px/s."""
    out = []
    for t in times:
        v = {}
        for k, tr in tracks.items():
            r = tr.exact(t, 0.25 / tr.fps) if k == anchor else tr.at(t + delays.get(k, 0.0))
            if r is not None and len(r[0]) >= min_corners and r[2] < max_speed:
                v[k] = (r[0], r[1].astype(np.float64))
        if len(v) >= 2:
            out.append((t, v))
    return out


def init_relative(views, K, board, a, b):
    """Pose of b relative to a (x_b = R x_a + t) averaged over single-view PnP pairs."""
    rs, ts = [], []
    for _, v in views:
        if a in v and b in v:
            Ra, ta, ea = board_pose(v[a][1], v[a][0], K[a], board)
            Rb, tb, eb = board_pose(v[b][1], v[b][0], K[b], board)
            R = Rb @ Ra.T
            rs.append(cv2.Rodrigues(R)[0].ravel())
            ts.append(tb - R @ ta)
    if len(rs) < 3:
        return None
    rs, ts = np.array(rs), np.array(ts)
    rm = np.median(rs, 0)
    keep = np.linalg.norm(rs - rm, axis=1) < 3 * np.median(np.linalg.norm(rs - rm, axis=1)) + 1e-6
    return cv2.Rodrigues(np.median(rs[keep], 0))[0], np.median(ts[keep], 0), int(keep.sum())


def bundle(views, cams, anchor, f0, rel0, board, size, fix_f=(), loss_px=1.0, log=print):
    """Joint fit: focal length per camera, pose of every camera relative to the anchor, one board pose per
    view. Returns dict with f, R, t (x_cam = R x_anchor + t), per-view per-camera rms, sigma estimates."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    allc = board.getChessboardCorners().astype(np.float64)
    others = [k for k in cams if k != anchor]
    free_f = [k for k in cams if k not in fix_f]
    nf, nc, nv = len(free_f), len(others), len(views)
    # initial board poses (in anchor coordinates) from whichever camera sees it best
    bp = []
    Kc = {k: K_of(f0[k], size) for k in cams}
    for _, v in views:
        k = anchor if anchor in v else max(v, key=lambda c: len(v[c][0]))
        R, t, _ = board_pose(v[k][1], v[k][0], Kc[k], board)
        if k != anchor:
            Rr, tr = rel0[k]
            R, t = Rr.T @ R, Rr.T @ (t - tr)
        bp.append(np.r_[cv2.Rodrigues(R)[0].ravel(), t])
    x0 = np.r_[[np.log(f0[k]) for k in free_f],
               np.concatenate([np.r_[cv2.Rodrigues(rel0[k][0])[0].ravel(), rel0[k][1]] for k in others]) if nc else [],
               np.concatenate(bp)]
    obs = []                                         # (view, cam, ids, xy)
    for i, (_, v) in enumerate(views):
        for k, (ids, xy) in v.items():
            obs.append((i, k, ids, xy))
    nres = sum(2 * len(o[2]) for o in obs)
    w, h = size
    cxy = np.array([(w - 1) / 2, (h - 1) / 2])

    def unpack(x):
        f = dict(f0)
        for j, k in enumerate(free_f):
            f[k] = float(np.exp(x[j]))
        rel = {anchor: (np.eye(3), np.zeros(3))}
        for j, k in enumerate(others):
            p = x[nf + 6 * j: nf + 6 * j + 6]
            rel[k] = (cv2.Rodrigues(p[:3])[0], p[3:])
        B = x[nf + 6 * nc:].reshape(nv, 6)
        return f, rel, B

    def resid(x):
        f, rel, B = unpack(x)
        out = []
        for i, k, ids, xy in obs:
            Rb = cv2.Rodrigues(B[i, :3])[0]
            X = allc[ids] @ Rb.T + B[i, 3:]
            R, t = rel[k]
            Y = X @ R.T + t
            p = f[k] * Y[:, :2] / Y[:, 2:3] + cxy
            out.append((p - xy).ravel())
        return np.concatenate(out)

    J = lil_matrix((nres, len(x0)), dtype=int)
    r = 0
    for i, k, ids, xy in obs:
        n = 2 * len(ids)
        if k in free_f:
            J[r:r + n, free_f.index(k)] = 1
        if k != anchor:
            j = nf + 6 * others.index(k)
            J[r:r + n, j:j + 6] = 1
        j = nf + 6 * nc + 6 * i
        J[r:r + n, j:j + 6] = 1
        r += n
    sol = least_squares(resid, x0, jac_sparsity=J, loss="soft_l1", f_scale=loss_px, x_scale="jac", max_nfev=200)
    f, rel, B = unpack(sol.x)
    res = resid(sol.x)
    per = {}
    r = 0
    for i, k, ids, xy in obs:
        n = 2 * len(ids)
        per.setdefault(i, {})[k] = float(np.sqrt(np.mean(res[r:r + n] ** 2) * 2))
        r += n
    # 1-sigma from the Gauss-Newton covariance (inliers), scaled by the residual spread
    sigma = {}
    try:
        Jd = sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac
        m = np.abs(res) < 3 * loss_px
        s2 = np.sum(res[m] ** 2) / max(1, m.sum() - len(x0))
        npar = nf + 6 * nc
        JtJ = Jd[m].T @ Jd[m]
        cov = np.linalg.pinv(JtJ)[:npar, :npar] * s2
        for j, k in enumerate(free_f):
            sigma[f"f_{k}"] = float(np.sqrt(cov[j, j]) * f[k])
        for j, k in enumerate(others):
            c = cov[nf + 6 * j + 3: nf + 6 * j + 6, nf + 6 * j + 3: nf + 6 * j + 6]
            sigma[f"t_{k}_m"] = np.sqrt(np.diag(c)).tolist()
    except Exception as e:                            # noqa: BLE001 - diagnostics only
        log(f"  (no uncertainty estimate: {e})")
    rms = {k: float(np.sqrt(np.mean([per[i][k] ** 2 for i in per if k in per[i]]))) for k in cams}
    return dict(f=f, rel=rel, board_poses=B, per_view=per, rms=rms, sigma=sigma, cost=float(sol.cost),
                n_obs=len(obs))


def stretches(ts, gap=1.0):
    out = []
    for t in ts:
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def fit_plane(P):
    """Plane through 3D points: (centroid, unit normal, rms distance)."""
    c = P.mean(0)
    _, s, vt = np.linalg.svd(P - c)
    n = vt[-1]
    return c, n, float(np.sqrt(np.mean(((P - c) @ n) ** 2)))


def far_poses(tr, K, board, min_dist, max_speed=400.0):
    """Board views farther than min_dist (m) from the camera: [(t, R, t_vec, err)]. Speed matters little
    here (one camera, no simultaneity needed); fast frames are blurred, so a loose limit stays."""
    out = []
    for n, x in enumerate(tr.t):
        r = tr.exact(x, 1e-3)
        if not r or r[2] > max_speed or len(r[0]) < 10:
            continue
        R, t, e = board_pose(r[1], r[0], K, board)
        if np.linalg.norm(t) > min_dist and e < 1.5:
            out.append((x, R, t, e))
    return out


def background_plane(fp, board, tol_m=0.02):
    """Robust plane through the board corners of the far views: start from the farthest third of the
    views, then keep every view whose corners lie within tol_m of the plane (the laptop flat against the
    dot board), refit. Views of the laptop on its way there or back fall off the plane and are dropped."""
    allc = board.getChessboardCorners().astype(np.float64)
    pts = [allc @ R.T + t for _, R, t, _ in fp]
    d = np.array([np.linalg.norm(t) for _, _, t, _ in fp])
    keep = d >= np.percentile(d, 67)
    for _ in range(10):
        c, n, _ = fit_plane(np.concatenate([p for p, k in zip(pts, keep) if k]))
        dev = np.array([np.abs((p - c) @ n).mean() for p in pts])
        new = dev < tol_m
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    c, n, rms = fit_plane(np.concatenate([p for p, k in zip(pts, keep) if k]))
    return c, n, rms, keep


def refine_native(full, corners, win=7, max_move=1.5):
    """Sub-pixel refinement of 1920-px ChArUco corners on the native 4K frame. A corner keeps its refined
    position only if it moved less than max_move px (soft, blooming corners can pull the refinement off)."""
    c = corners.astype(np.float32).reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(full, c, (win, win), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.005))
    c = c.reshape(-1, 2)
    moved = np.linalg.norm(c - corners, axis=1)
    return np.where((moved < max_move)[:, None], c, corners), moved


def homography_rms(board, c, ids):
    allc = board.getChessboardCorners().astype(np.float64)
    Hm, _ = cv2.findHomography(allc[ids][:, :2], c, 0)
    p = cv2.perspectiveTransform(allc[ids][:, :2].reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((p - c) ** 2, 1))))


def _refine_job(job):
    paths, items, board_cfg = job
    cv2.setNumThreads(1)
    tl = Timeline(paths)
    board = make_board(board_cfg)
    out = []
    for n, (fi, c, ids) in items:
        full = next(tl.read(fi, 1))
        c2, _ = refine_native(full, c, win=15)
        h0, h1 = homography_rms(board, c, ids), homography_rms(board, c2, ids)
        out.append((n, c2 if h1 < h0 else c, h0, min(h0, h1)))
    return out


def refine_dets(dets, paths, want, board_cfg, jobs=12):
    """Native-resolution refinement for the detections whose frame index is in `want`; per frame, the
    refined corners are kept only if they fit the planar board (homography) better. In place.
    Returns (n_refined_better, n_total, median rms before, after)."""
    items = [(n, (d[3], d[1], d[2])) for n, d in enumerate(dets) if d[3] in want]
    chunks = [items[i::jobs] for i in range(jobs) if items[i::jobs]]
    res = []
    with mp.get_context("spawn").Pool(jobs) as pool:
        for r in pool.imap_unordered(_refine_job, [(paths, ch, board_cfg) for ch in chunks]):
            res += r
    better = 0
    for n, c, h0, h1 in res:
        t, _, ids, fi = dets[n]
        dets[n] = (t, c, ids, fi)
        better += h1 < h0
    return better, len(res), float(np.median([r[2] for r in res])) if res else 0, float(np.median([r[3] for r in res])) if res else 0
