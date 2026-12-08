"""Reader for the Mac's capture package (hotair_capture_<date>/).

    pkg = Package("/path/to/hotair_capture_2026-12-03")
    pkg.verify()                                  # sha256 of every file in manifest.json
    cams = pkg.cameras()                          # intrinsics, extrinsics, background board plane per camera
    fl = pkg.flow("w1")                           # memory-mapped flow of hero window "w1", all cameras
    f = fl.at(12.345)                             # every camera's flow at one reference-clock time (s)
    f["L"].dx, f["L"].dy, f["L"].valid, ...       # native-pixel units, on that camera's flow grid

Nothing is loaded whole: arrays are memory-mapped straight out of uncompressed .npz members, or (for compressed
.npz) converted once to .npy files in a cache folder and memory-mapped from there.

Conventions assumed until the package README says otherwise (all checked in `Package.describe`):
  * world -> camera: X_cam = R @ X_world + t (OpenCV), metres; intrinsics at the native sensor resolution;
  * flow-grid pixel (i, j) sits at native pixel ((j + 0.5) * s - 0.5, (i + 0.5) * s - 0.5), s = scale_to_native;
  * t is the reference-clock time of each flow frame (float64 s).
"""
import hashlib
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- small helpers
def _first(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


def sha256_file(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _npy_header(fp):
    """Parse a .npy header at the current position: returns (shape, dtype, fortran_order, data_offset_from_start)."""
    start = fp.tell()
    fmt = np.lib.format
    version = fmt.read_magic(fp)
    read = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    shape, fortran, dtype = read(fp)
    return shape, dtype, fortran, fp.tell() - start


def npz_members(path):
    """Memory-map the members of an .npz. Returns {name: array or None}; None for compressed members (convert those)."""
    out = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as fp:
        for info in z.infolist():
            name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            if info.compress_type != zipfile.ZIP_STORED:
                out[name] = None
                continue
            fp.seek(info.header_offset)
            lh = fp.read(30)                                  # local file header: names/extra may differ from central dir
            n_name, n_extra = int.from_bytes(lh[26:28], "little"), int.from_bytes(lh[28:30], "little")
            data0 = info.header_offset + 30 + n_name + n_extra
            fp.seek(data0)
            shape, dtype, fortran, hoff = _npy_header(fp)
            if dtype.hasobject:
                out[name] = None
                continue
            out[name] = np.memmap(path, dtype=dtype, mode="r", offset=data0 + hoff, shape=shape,
                                  order="F" if fortran else "C") if int(np.prod(shape)) else np.zeros(shape, dtype)
    return out


def open_npz(path, cache_dir=None):
    """All members of an .npz, memory-mapped. Compressed members are converted once to .npy files in cache_dir."""
    mem = npz_members(path)
    if all(v is not None for v in mem.values()):
        return mem
    cache_dir = cache_dir or (os.path.splitext(path)[0] + "_npy")
    os.makedirs(cache_dir, exist_ok=True)
    stamp = os.path.join(cache_dir, ".source")
    src = f"{os.path.getsize(path)} {os.path.getmtime(path)}"
    if not (os.path.exists(stamp) and open(stamp).read() == src):
        with zipfile.ZipFile(path) as z:
            for name, v in mem.items():
                if v is None:
                    with z.open(name + ".npy") as f:      # streams: one member at a time, written in chunks
                        shape, dtype, fortran, _ = _npy_header(f)
                        dst = np.lib.format.open_memmap(os.path.join(cache_dir, name + ".npy"), "w+", dtype, shape, fortran)
                        flat = dst.reshape(-1, order="F" if fortran else "C")
                        step = max(1, (64 << 20) // max(dtype.itemsize, 1))
                        for i in range(0, flat.size, step):
                            n = min(step, flat.size - i)
                            flat[i:i + n] = np.frombuffer(f.read(n * dtype.itemsize), dtype, n)
                        dst.flush()
                        del dst, flat
        open(stamp, "w").write(src)
    for name, v in mem.items():
        if v is None:
            mem[name] = np.load(os.path.join(cache_dir, name + ".npy"), mmap_mode="r", allow_pickle=False)
    return mem


# ---------------------------------------------------------------- cameras
@dataclass
class Camera:
    name: str
    K: np.ndarray          # 3x3, native pixels
    R: np.ndarray          # world -> camera rotation
    t: np.ndarray          # world -> camera translation (m)
    width: int
    height: int
    dist: np.ndarray       # distortion coefficients (OpenCV order), zeros if none
    board_point: np.ndarray
    board_normal: np.ndarray
    fps: float = None
    meta: dict = None

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, X):
        X = np.atleast_2d(X)
        p = (self.K @ (self.R @ X.T + self.t[:, None])).T
        return p[:, :2] / p[:, 2:3]

    def ray(self, u, v):
        """Unit ray directions (world) through native pixel coordinates (u, v), ignoring distortion."""
        pix = np.stack([np.asarray(u, float), np.asarray(v, float), np.ones_like(np.asarray(u, float))], -1)
        d = pix @ np.linalg.inv(self.K).T @ self.R
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def board_hit(self, d):
        """Distance along rays d from the camera centre to the background board plane."""
        n = self.board_normal
        return ((self.board_point - self.center) @ n) / (d @ n)


def _mat(x, shape):
    a = np.array(x, float)
    return a.reshape(shape)


def parse_camera(name, c):
    if "K" in c:
        K = _mat(c["K"], (3, 3))
    else:
        intr = _first(c, "intrinsics", default=c)
        fx, fy = float(_first(intr, "fx", "f")), float(_first(intr, "fy", "f", "fx"))
        K = np.array([[fx, 0, float(intr["cx"])], [0, fy, float(intr["cy"])], [0, 0, 1.0]])
    ext = _first(c, "extrinsics", default=c)
    R = _mat(_first(ext, "R", "rotation"), (3, 3))
    t = _mat(_first(ext, "t", "translation"), (3,))
    if _first(ext, "convention", default="world_to_camera") in ("camera_to_world", "cam2world"):
        R, t = R.T, -R.T @ t
    b = _first(c, "board_plane", "board", "background", "background_plane", default={})
    pt = np.array(_first(b, "point_world_m", "point", "p", "origin", default=[np.nan] * 3), float)
    nm = np.array(_first(b, "normal_world", "normal", "n", default=[np.nan] * 3), float)
    nm = nm / np.linalg.norm(nm) if np.all(np.isfinite(nm)) else nm
    intr = _first(c, "intrinsics", default=c)
    size = _first(c, "image_size", default=None)
    w = int(size[0]) if size else int(_first(intr, "width", "w", default=_first(c, "width", default=0)) or 0)
    h = int(size[1]) if size else int(_first(intr, "height", "h", default=_first(c, "height", default=0)) or 0)
    dist = np.array(_first(intr, "dist", "distortion", default=[]) or [], float)
    return Camera(name, K, R, t, w, h, dist, pt, nm, _first(c, "fps"), c)


# ---------------------------------------------------------------- flow
@dataclass
class FlowFrame:
    dx: np.ndarray         # (H, W) float32, native pixels
    dy: np.ndarray
    confidence: np.ndarray  # (H, W) float32 (ones if the package has none)
    valid: np.ndarray      # (H, W) bool
    t: float
    frames: tuple          # (i0, i1, weight of i1)


class CameraFlow:
    """One camera's flow in one window, memory-mapped."""

    def __init__(self, path, name, cache_dir=None):
        self.path, self.name = path, name
        a = open_npz(path, cache_dir)
        self.arrays = a
        self.dx, self.dy = a["dx"], a["dy"]
        self.t = np.asarray(a["t"], np.float64)
        self.confidence = _first(a, "confidence", "conf")
        self.valid = a.get("valid")
        s = a.get("scale_to_native")
        self.scale = float(np.asarray(s).reshape(-1)[0]) if s is not None else 1.0
        sx = np.asarray(s).reshape(-1) if s is not None else np.array([1.0])
        self.scale_xy = (float(sx[0]), float(sx[-1]))
        npx = a.get("noise_px")
        self.noise_px = np.asarray(npx, np.float64) if npx is not None else None
        us = a.get("usable")
        # frames in damaged spans (camera R) or not decoded: weight 0, never interpolated across
        self.usable = np.asarray(us, bool).copy() if us is not None else np.ones(len(np.asarray(a["t"])), bool)
        self.T, self.H, self.W = self.dx.shape
        assert len(self.t) == self.T, f"{path}: {len(self.t)} times for {self.T} frames"
        assert np.all(np.diff(self.t) > 0), f"{path}: frame times not increasing"

    @property
    def fps(self):
        return 1.0 / float(np.median(np.diff(self.t))) if self.T > 1 else float("nan")

    def native_grid(self):
        """Native pixel coordinates (u, v) of the flow grid's pixel centres, each (W,) and (H,)."""
        sx, sy = self.scale_xy
        return (np.arange(self.W) + 0.5) * sx - 0.5, (np.arange(self.H) + 0.5) * sy - 0.5

    def frame(self, i):
        """dx, dy, confidence, valid of frame i; an unusable frame comes back with valid all False and weight 0."""
        if not self.usable[i]:
            z = np.zeros((self.H, self.W), np.float32)
            return z, z.copy(), z.copy(), np.zeros((self.H, self.W), bool)
        conf = np.asarray(self.confidence[i], np.float32) if self.confidence is not None else np.ones((self.H, self.W), np.float32)
        val = np.asarray(self.valid[i], bool) if self.valid is not None else np.isfinite(np.asarray(self.dx[i]))
        return np.asarray(self.dx[i], np.float32), np.asarray(self.dy[i], np.float32), conf, val

    def at(self, t, max_gap=None):
        """Flow at reference-clock time t, linear in time between the two nearest frames. None outside the window,
        and None if either neighbouring frame is unusable (a damaged frame is never bridged by interpolation)."""
        if t < self.t[0] - 1e-9 or t > self.t[-1] + 1e-9:
            return None
        i1 = int(np.searchsorted(self.t, t))
        if i1 < self.T and abs(self.t[i1] - t) < 1e-7:
            return FlowFrame(*self.frame(i1), t=t, frames=(i1, i1, 0.0)) if self.usable[i1] else None
        i0, i1 = max(i1 - 1, 0), min(i1, self.T - 1)
        if not (self.usable[i0] and self.usable[i1]):
            return None
        if max_gap is not None and self.t[i1] - self.t[i0] > max_gap:
            return None
        a = (t - self.t[i0]) / (self.t[i1] - self.t[i0]) if i1 != i0 else 0.0
        x0, y0, c0, v0 = self.frame(i0)
        x1, y1, c1, v1 = self.frame(i1)
        return FlowFrame((1 - a) * x0 + a * x1, (1 - a) * y0 + a * y1, np.minimum(c0, c1), v0 & v1, t, (i0, i1, float(a)))


class _B2Frames:
    """Per-frame view of a flow-v2 blosc2 array (one chunk per frame) restricted to frame indices `idx`."""

    def __init__(self, path, idx, kind, W=None, q=1e-3):
        import blosc2
        self.a, self.idx, self.kind, self.Wn, self.q = blosc2.open(path), np.asarray(idx), kind, W, q
        self.shape = (len(self.idx), *(self.a.shape[1:] if kind != "valid" else (self.a.shape[1], W)))
        self.dtype = np.float32 if kind != "valid" else np.bool_

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = self.a[int(self.idx[i])]
        if self.kind == "flow":
            return x.astype(np.float32) * self.q
        if self.kind == "conf":
            return x.astype(np.float32) / 255.0
        return np.unpackbits(x, axis=-1, count=self.Wn).astype(bool)


class CameraFlowV2(CameraFlow):
    """One camera's flow from the take-flow package (flow v2: a folder of blosc2 arrays per 10 s chunk), optionally
    several consecutive chunks joined and clipped to [t0, t1] on the reference clock. Same interface as CameraFlow."""

    def __init__(self, dirs, name, t0=None, t1=None):
        self.path, self.name = dirs, name
        parts = []
        for d in dirs:
            fr = np.load(os.path.join(d, "frames.npz"))
            t = np.asarray(fr["t"], np.float64)
            sel = np.ones(len(t), bool)
            if t0 is not None:
                sel &= t >= t0 - 1e-6
            if t1 is not None:
                sel &= t <= t1 + 1e-6
            if parts:                                         # chunks touch: keep times strictly increasing
                sel &= t > parts[-1][1][-1] + 1e-6
            parts.append((d, t[sel], np.where(sel)[0], np.asarray(fr["usable"], bool)[sel], fr))
        parts = [p_ for p_ in parts if len(p_[1])]
        self.t = np.concatenate([p_[1] for p_ in parts])
        self.usable = np.concatenate([p_[3] for p_ in parts])
        W = int(parts[0][4]["native_size"][0]); q = float(parts[0][4]["flow_quant_px"])
        self._parts = []
        for d, t, idx, _, fr in parts:
            self._parts.append(dict(dx=_B2Frames(os.path.join(d, "dx.b2nd"), idx, "flow", q=q),
                                    dy=_B2Frames(os.path.join(d, "dy.b2nd"), idx, "flow", q=q),
                                    conf=_B2Frames(os.path.join(d, "confidence.b2nd"), idx, "conf"),
                                    valid=_B2Frames(os.path.join(d, "valid.b2nd"), idx, "valid", W=W), n=len(t)))
        self._start = np.cumsum([0] + [p_["n"] for p_ in self._parts])
        s_ = float(np.asarray(parts[0][4]["scale_to_native"]).reshape(-1)[0])
        self.scale, self.scale_xy = s_, (s_, s_)
        nps = [np.asarray(p_[4]["noise_px"], np.float64) for p_ in parts]
        self.noise_px = np.mean(nps, 0)
        self.arrays = {"t": self.t, "usable": self.usable}
        self.T = len(self.t); self.H, self.W = self._parts[0]["dx"].shape[1:]
        self.dx = self.dy = self.confidence = self.valid = None
        assert np.all(np.diff(self.t) > 0), f"{dirs}: frame times not increasing"

    def _loc(self, i):
        k = int(np.searchsorted(self._start, i, side="right") - 1)
        return self._parts[k], i - self._start[k]

    def frame(self, i):
        if not self.usable[i]:
            z = np.zeros((self.H, self.W), np.float32)
            return z, z.copy(), z.copy(), np.zeros((self.H, self.W), bool)
        p_, j = self._loc(i)
        return p_["dx"][j], p_["dy"][j], p_["conf"][j], p_["valid"][j]


class WindowFlow:
    """All cameras' flow for one hero window."""

    def __init__(self, cams):
        self.cams = cams

    def __getitem__(self, k):
        return self.cams[k]

    @property
    def span(self):
        """Reference-clock times covered by every camera."""
        return max(c.t[0] for c in self.cams.values()), min(c.t[-1] for c in self.cams.values())

    def at(self, t):
        return {k: c.at(t) for k, c in self.cams.items()}


# ---------------------------------------------------------------- package
class Package:
    def __init__(self, root, cache=None):
        self.root = os.path.abspath(root)
        self.cache = cache or os.path.join(self.root, ".cache")

    def path(self, *p):
        return os.path.join(self.root, *p)

    def json(self, *p):
        with open(self.path(*p)) as f:
            return json.load(f)

    def exists(self, *p):
        return os.path.exists(self.path(*p))

    # -- manifest
    def manifest_entries(self):
        """[(relative path, size, sha256)] from manifest.json, whatever its exact layout."""
        m = self.json("manifest.json")
        files = _first(m, "files", "entries", default=m)
        out = []
        if isinstance(files, dict):
            for p, e in files.items():
                out.append((p, _first(e, "size", "bytes"), _first(e, "sha256", "hash")))
        else:
            for e in files:
                out.append((_first(e, "path", "file", "name"), _first(e, "size", "bytes"), _first(e, "sha256", "hash")))
        return out

    def verify(self, only=None, workers=8, log=print):
        """Check size and sha256 of every manifest entry present (or every entry under `only`, a path prefix).
        Returns {path: 'ok' | 'missing' | 'size' | 'sha256'}."""
        ents = [e for e in self.manifest_entries() if only is None or e[0].startswith(only)]

        def one(e):
            p, size, sha = e
            fp = self.path(p)
            if not os.path.exists(fp):
                return p, "missing"
            if size is not None and os.path.getsize(fp) != int(size):
                return p, "size"
            if sha and sha256_file(fp) != sha.lower():
                return p, "sha256"
            return p, "ok"
        res = dict(ThreadPoolExecutor(workers).map(one, ents))
        bad = {p: r for p, r in res.items() if r != "ok"}
        log(f"verify {self.root}: {sum(r == 'ok' for r in res.values())}/{len(res)} ok"
            + "".join(f"\n  {r:8s} {p}" for p, r in sorted(bad.items())))
        return res

    # -- sync, takes, calibration
    def offsets(self):
        return self.json("sync", "offsets.json")

    def takes(self):
        return self.json("sync", "takes.json")

    def windows(self):
        """Hero windows: {name: dict(start, end, ...)} on the reference clock."""
        if self.exists("handoff", "handoff.json"):
            ws = _first(self.json("handoff", "handoff.json"), "windows", default=None)
            if ws:
                return {w["name"]: w for w in ws}
        tk = self.takes()
        ws = _first(tk, "windows", "hero_windows", default=[])
        if isinstance(ws, dict):
            return {k: v for k, v in ws.items()}
        return {_first(w, "name", "id"): w for w in ws}

    def cameras(self):
        c = self.json("calib", "cameras.json")
        cams = _first(c, "cameras", default=c)
        return {k: parse_camera(k, v) for k, v in cams.items() if isinstance(v, dict)}

    def reference_camera(self):
        for src in (("calib", "cameras.json"), ("sync", "offsets.json"), ("project.json",)):
            if self.exists(*src):
                r = _first(self.json(*src), "reference_camera", "reference", "ref_camera")
                if isinstance(r, str):
                    return r
        return None

    # -- flow
    def flow_windows(self):
        d = self.path("flow")
        return sorted(w for w in os.listdir(d) if os.path.isdir(os.path.join(d, w))) if os.path.isdir(d) else []

    def flow(self, window, cams=None):
        d = self.path("flow", window)
        if os.path.exists(os.path.join(d, "window.json")):            # a window over the take-flow (v2) chunks
            w = json.load(open(os.path.join(d, "window.json")))
            names = [c for c in (cams or w.get("cameras", ["C", "L", "R"]))]
            return WindowFlow({k: CameraFlowV2([os.path.join(c_, k) for c_ in w["chunks"]], k, w.get("t0"), w.get("t1"))
                               for k in names})
        files = {os.path.splitext(f)[0]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".npz")}
        if cams:
            files = {k: v for k, v in files.items() if k in cams}
        with ThreadPoolExecutor(max(1, len(files))) as ex:      # compressed .npz: cameras convert in parallel
            fl = dict(zip(files, ex.map(lambda kp: CameraFlow(kp[1], kp[0], os.path.join(self.cache, "flow", window, kp[0])),
                                        files.items())))
        return WindowFlow(fl)

    # -- raw clips (uploaded separately)
    def check_raw(self, raw_dir, workers=6, log=print):
        rc = self.json("raw_clips.json")
        clips = _first(rc, "clips", "files", default=rc)
        items = clips.items() if isinstance(clips, dict) else [(_first(e, "filename", "name", "file", "path"), e) for e in clips]

        def one(it):
            name, e = it
            fp = os.path.join(raw_dir, name)
            if not os.path.exists(fp):
                alt = os.path.join(raw_dir, os.path.basename(name))
                fp = alt if os.path.exists(alt) else fp
            if not os.path.exists(fp):
                return name, "missing"
            size, sha = _first(e, "size", "bytes"), _first(e, "sha256", "hash")
            if size is not None and os.path.getsize(fp) != int(size):
                return name, f"size {os.path.getsize(fp)} != {size}"
            if sha and sha256_file(fp) != sha.lower():
                return name, "sha256"
            return name, "ok"
        res = dict(ThreadPoolExecutor(workers).map(one, list(items)))
        log(f"raw clips in {raw_dir}: {sum(v == 'ok' for v in res.values())}/{len(res)} ok"
            + "".join(f"\n  {v:10s} {k}" for k, v in sorted(res.items()) if v != "ok"))
        return res

    # -- overview
    def describe(self, log=print):
        log(f"package {self.root}")
        ref = self.reference_camera()
        if self.exists("calib", "cameras.json"):
            for k, c in self.cameras().items():
                f = c.K[0, 0]
                log(f"  camera {k}{' (reference)' if k == ref else ''}: {c.width}x{c.height}, f {f:.0f} px, "
                    f"centre {np.round(c.center, 3)} m, board {np.round(c.board_point, 2)} m "
                    f"normal {np.round(c.board_normal, 2)}, dist. to board {np.linalg.norm(c.board_point - c.center):.2f} m")
        if self.exists("sync", "takes.json"):
            for k, w in self.windows().items():
                log(f"  window {k}: {json.dumps(w)[:160]}")
        for w in self.flow_windows():
            fl = self.flow(w)
            for k, c in fl.cams.items():
                log(f"  flow {w}/{k}: {c.T} x {c.H} x {c.W} {c.dx.dtype}, {c.fps:.3f} fps, t {c.t[0]:.3f}-{c.t[-1]:.3f} s, "
                    f"scale_to_native {c.scale_xy}, noise_px {None if c.noise_px is None else np.round(np.ravel(c.noise_px)[:2], 4)}, "
                    f"usable {int(c.usable.sum())}/{c.T}, keys {sorted(c.arrays)}")
