"""Max-quality BOS flow for one camera over one window (native resolution, native frame rate).

Per frame (all at native 3840x2160, 8-bit luma decoded losslessly):
  1. light level k = median(blur(frame) / blur(reference)) over the dot board;
  2. person mask = much darker than the reference (computed on blurred images, so dots don't count),
     widened by `mask_grow_px`; the person and the plain wall are replaced by the (scaled) reference so the
     flow's coarse levels see a perfect match there and nothing is dragged along the silhouette;
  3. the camera's slow creep is tracked and both images are moved half-way (sub-pixel, bicubic), so the
     flow is measured near zero shift;
  4. DIS optical flow reference -> frame on locally contrast-normalised images, finest settings;
  5. total shift = flow + tracked creep; minus w(t) * D_AB (the flow from the start reference A to the end
     reference B, measured once per window: blending flows vs A and B to first order, so slow light/paper
     drift between the two references cancels);
  6. shake terms removed and STORED: whole-frame median (global), then each row's median, then each
     column's median, over valid pixels; field = total - drift - global - rows - cols.
  7. soft confidence in [0, 1]: dot texture of the reference x distance from the silhouette x photometric
     agreement after warping the reference by the flow.
No temporal or extra spatial smoothing is applied to the stored field.
Shifts are in native pixels; sign: where reference content appears in the frame (reference -> frame).
"""
import json
import multiprocessing as mp
import os
import time

import cv2
import numpy as np

from .timeline import Timeline

DIS_DEFAULT = dict(finest_scale=0, patch_size=8, patch_stride=3, grad_iters=25, var_iters=10,
                   var_alpha=20.0, var_delta=5.0, var_gamma=10.0, mean_norm=True, spatial_prop=True)


def make_dis(p):
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d.setFinestScale(p["finest_scale"])
    d.setPatchSize(p["patch_size"])
    d.setPatchStride(p["patch_stride"])
    d.setGradientDescentIterations(p["grad_iters"])
    d.setVariationalRefinementIterations(p["var_iters"])
    d.setVariationalRefinementAlpha(p["var_alpha"])
    d.setVariationalRefinementDelta(p["var_delta"])
    d.setVariationalRefinementGamma(p["var_gamma"])
    d.setUseMeanNormalization(p["mean_norm"])
    d.setUseSpatialPropagation(p["spatial_prop"])
    return d


def disk(r):
    r = max(int(round(r)), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def local_norm(g, s):
    m = cv2.GaussianBlur(g, (0, 0), s)
    return np.clip(g / np.maximum(m, 1.0) * 110.0, 0, 255).astype(np.uint8)


def translate(img, sx, sy):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


def masked_median(a, valid, axis, step=4):
    import warnings
    m = np.where(valid[:, ::step], a[:, ::step], np.nan) if axis == 1 else np.where(valid[::step], a[::step], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = np.nanmedian(m, axis=axis)
    return np.nan_to_num(r).astype(np.float32)


def dot_texture(ref):
    """Where the reference has dot texture (the board): local high-pass energy, as a soft 0-1 map and a mask."""
    hp = ref - cv2.GaussianBlur(ref, (0, 0), 3)
    e = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 20))
    lo, hi = np.percentile(e, 2), np.percentile(e, 98)
    m = (e > 0.35 * np.percentile(e, 95)).astype(np.uint8)          # bos_single's rule (textured background)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(20))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    if n > 1:                                     # the camera's own board = the largest textured region; other
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))   # boards in view lie at another depth
        keep[lab == big] = 1
    soft = np.clip((e - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    return cv2.erode(keep, disk(12)) > 0, soft


def median_frames(frames):
    """Per-pixel median of a list of uint8 frames, in row blocks (memory)."""
    st = np.stack(frames)
    out = np.empty(st.shape[1:], np.float32)
    for r in range(0, st.shape[1], 128):
        out[r:r + 128] = np.median(st[:, r:r + 128], axis=0)
    return out


class Measurer:
    def __init__(self, refA, refB, tA, tB, dAB, p, dis_params):
        cv2.setNumThreads(1)
        self.refA, self.refB, self.tA, self.tB = refA, refB, tA, tB
        self.dAB = dAB                                   # (H, W, 2) flow A -> B, or None
        self.p = p
        self.dis = make_dis(dis_params)
        self.blurA = cv2.GaussianBlur(refA, (0, 0), p["mask_blur_px"])
        self.blurB = cv2.GaussianBlur(refB, (0, 0), p["mask_blur_px"]) if refB is not None else self.blurA
        board, self.tex = dot_texture(refA)
        rb = np.minimum(self.blurA, self.blurB)
        lit = rb > 0.2 * np.percentile(rb, 99)         # dim but dotted parts of the board count (R's upper left)
        # near-saturated areas (lamps, glare) and their surroundings, judged on the BLURRED reference (single
        # white dots reach 255 at native resolution and must not count), widened by ~62 px (bos_single: 31 at 1920)
        sat = cv2.dilate((np.maximum(self.blurA, self.blurB) > 235).astype(np.uint8), disk(31)) > 0
        self.lit = (cv2.erode(lit.astype(np.uint8), disk(8)) > 0) & board & ~sat
        self.grow = disk(p["mask_grow_px"])
        self.ramp = p["conf_ramp_px"]
        self.fillk = disk(8)
        self.shift = None

    def weight(self, t):
        if self.refB is None or self.tB == self.tA:
            return 0.0
        return float(np.clip((t - self.tA) / (self.tB - self.tA), 0, 1))

    def __call__(self, f, t):
        p = self.p
        g = f.astype(np.float32)
        w = self.weight(t)
        refb = (1 - w) * self.blurA + w * self.blurB
        ratio = cv2.GaussianBlur(g, (0, 0), p["mask_blur_px"]) / np.maximum(refb, 1.0)
        k = float(np.median(ratio[self.lit][::16])) if self.lit.any() else 1.0
        fg = self.lit & (ratio < p["dark"] * k)
        fg8 = fg.astype(np.uint8)
        near = cv2.dilate(fg8, self.grow) > 0
        valid = self.lit & ~near
        fill = ~self.lit | (cv2.dilate(fg8, self.fillk) > 0)
        ref = self.refA
        if self.shift is None:
            fl = self.dis.calc(local_norm(ref, p["norm_px"]), local_norm(np.where(fill, ref * k, g), p["norm_px"]), None)
            self.shift = (float(np.median(fl[..., 0][valid][::16])), float(np.median(fl[..., 1][valid][::16]))) \
                if valid.any() else (0.0, 0.0)
        sx, sy = self.shift
        rm = translate(ref, sx / 2, sy / 2)
        gm = np.where(fill, rm * k, translate(g, -sx / 2, -sy / 2))
        a, b = local_norm(rm, p["norm_px"]), local_norm(gm, p["norm_px"])
        fl = self.dis.calc(a, b, None)
        # photometric agreement: warp the (moved) reference by the flow and compare with the frame
        H, W = g.shape
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        warped = cv2.remap(a, gx - fl[..., 0], gy - fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        resid = cv2.GaussianBlur(np.abs(b.astype(np.float32) - warped.astype(np.float32)), (0, 0), 4)
        if valid.any():
            self.shift = (sx + float(np.median(fl[..., 0][valid][::16])), sy + float(np.median(fl[..., 1][valid][::16])))
        tx = fl[..., 0] + sx
        ty = fl[..., 1] + sy
        if self.dAB is not None and w > 0:
            tx = tx - w * self.dAB[..., 0]
            ty = ty - w * self.dAB[..., 1]
        gxm = float(np.median(tx[valid][::16])) if valid.any() else 0.0
        gym = float(np.median(ty[valid][::16])) if valid.any() else 0.0
        tx -= gxm
        ty -= gym
        rx, ry = masked_median(tx, valid, 1), masked_median(ty, valid, 1)
        tx -= rx[:, None]
        ty -= ry[:, None]
        cx, cy = masked_median(tx, valid, 0), masked_median(ty, valid, 0)
        tx -= cx[None, :]
        ty -= cy[None, :]
        # soft confidence
        dist = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 5) - p["mask_grow_px"]
        edge = np.clip(dist / self.ramp, 0, 1)
        rq = np.median(resid[valid][::16]) if valid.any() else 1.0
        photo = np.exp(-(resid / (3 * max(rq, 1e-3))) ** 2)
        conf = (edge * np.clip(self.tex * 1.5, 0, 1) * photo).astype(np.float32)
        conf[~valid] = 0
        tx[~valid] = 0
        ty[~valid] = 0
        return dict(dx=tx, dy=ty, valid=valid, conf=conf, gx=gxm, gy=gym, rx=rx, ry=ry, cx=cx, cy=cy,
                    k=k, fg_share=float(fg[self.lit].mean()) if self.lit.any() else 0.0, w=w)


def down_mean(a, s):
    if s == 1:
        return a
    H, W = a.shape[:2]
    return a[:H // s * s, :W // s * s].reshape(H // s, s, W // s, s, *a.shape[2:]).mean((1, 3))


# --------------------------------------------------------------------------------------------- sources

def detect_damage(path, frame0, fps, cache_dir=None):
    """Damaged frames of one file, found by inspecting every video packet (tools/bos_single.damaged_spans:
    zeroed blocks, impossible NAL lengths); returned as camera-timeline frame ranges [a, b] (inclusive,
    widened by one frame each side). Cached by file name and size."""
    import importlib.util
    key = f"{os.path.basename(path)}_{os.path.getsize(path)}.json"
    if cache_dir and os.path.exists(os.path.join(cache_dir, key)):
        spans = json.load(open(os.path.join(cache_dir, key)))
    else:
        spec = importlib.util.spec_from_file_location(
            "bos_single", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "bos_single.py"))
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        spans = [list(x) for x in B.damaged_spans(path, fps)]
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            json.dump(spans, open(os.path.join(cache_dir, key), "w"))
    return [[frame0 + int(np.floor(a * fps - 0.6)), frame0 + int(np.ceil(b * fps + 0.6))] for a, b in spans], spans


def resolve_sources(sources, raw_dir=None, cache_dir=None, log=print):
    """Fill in absolute paths (bare file names are looked up in raw_dir) and detect damaged frames in every
    file (the job's own list, if any, is only compared against)."""
    out = []
    for s in sources:
        s = dict(s)
        if raw_dir and not os.path.isabs(s["path"]):
            s["path"] = os.path.join(raw_dir, s["path"])
        tl = Timeline([s["path"]], software=[])
        found, spans = detect_damage(s["path"], s["frame0"], tl.fps, cache_dir)
        if "damaged_frames" in s and sorted(map(list, s["damaged_frames"])) != sorted(found):
            log(f"    note: {os.path.basename(s['path'])}: detected damage differs from the job's list; using detected")
        s["damaged_frames"] = found
        s["damaged_spans_file_s"] = spans
        out.append(s)
    return out


class Sources:
    """The frames of one camera as a list of files, each placed on the camera timeline by `frame0` (the
    camera-timeline index of the file's frame 0). Works the same for the original split clips (frame0 =
    cumulative frame counts) and for stream-copied cuts of them. Damaged spans are camera-timeline frame
    ranges; files with damage are decoded in software."""

    def __init__(self, sources):
        self.src = []
        for s in sorted(sources, key=lambda x: x["frame0"]):
            dmg = [tuple(d) for d in s.get("damaged_frames", [])]
            tl = Timeline([s["path"]], software=[s["path"]] if dmg else [])
            tl.damaged = [(a - s["frame0"], b - s["frame0"]) for a, b in dmg]
            self.src.append((s["frame0"], s["frame0"] + tl.frames, tl))
        self.fps = self.src[0][2].fps
        self.width, self.height = self.src[0][2].width, self.src[0][2].height

    def read(self, i0, n):
        """Yield (camera_index, frame, bad) for camera-timeline frames i0..i0+n-1, crossing files."""
        i, end = i0, i0 + n
        for f0, f1, tl in self.src:
            if i >= end:
                break
            if i >= f1 or end <= f0:
                continue
            if i < f0:
                raise ValueError(f"frames {i}..{f0 - 1} are in none of the sources")
            m = min(end, f1) - i
            for gi, f, filled in tl.read_flagged(i - f0, m):
                yield gi + f0, f, bool(filled or tl.bad(gi))
            i += m
        if i < end:
            raise ValueError(f"frames {i}..{end - 1} are in none of the sources")


_CACHE = {}


def _measurer(refs_npz, p, dis_params):
    if refs_npz not in _CACHE:
        _CACHE.clear()
        z = np.load(refs_npz)
        _CACHE[refs_npz] = (z["refA"], z["refB"], float(z["tA"]), float(z["tB"]), z["dAB"])
    refA, refB, tA, tB, dAB = _CACHE[refs_npz]
    return Measurer(refA, refB, tA, tB, dAB, p, dis_params)


def run_chunk(job):
    (sources, i0, i1, offset, refs_npz, p, dis_params, mm) = job
    cv2.setNumThreads(1)
    src = Sources(sources)
    meas = _measurer(refs_npz, p, dis_params)
    s = p["store_factor"]
    F = {n: np.load(path, mmap_mode="r+") for n, path in mm.items()}
    rows = []
    t_start = time.time()
    for gi, f, bad in src.read(i0, i1 - i0):
        j = gi - p["i_first"]
        t = gi / src.fps - offset
        r = meas(f, t)
        if bad:
            meas.shift = None                            # don't track the creep through a damaged frame
        v = r["valid"]
        if s > 1:
            ok = down_mean(v.astype(np.float32), s) > 0.999
            F["dx"][j] = np.where(ok, down_mean(r["dx"], s), 0).astype(np.float16)
            F["dy"][j] = np.where(ok, down_mean(r["dy"], s), 0).astype(np.float16)
            F["valid"][j] = ok
            F["conf"][j] = (down_mean(r["conf"], s) * ok).astype(np.float16)
        else:
            F["dx"][j] = r["dx"].astype(np.float16)
            F["dy"][j] = r["dy"].astype(np.float16)
            F["valid"][j] = v
            F["conf"][j] = r["conf"].astype(np.float16)
        F["rows"][j] = np.stack([r["rx"], r["ry"]], -1)
        F["cols"][j] = np.stack([r["cx"], r["cy"]], -1)
        nz = v[::4, ::4]
        mad = [1.4826 * float(np.median(np.abs(a[::4, ::4][nz]))) if nz.any() else np.nan for a in (r["dx"], r["dy"])]
        if p.get("native_dump") is not None and j in p["native_dump"]:
            np.savez(os.path.join(os.path.dirname(mm["dx"]), f"native_{j:05d}.npz"), dx=r["dx"], dy=r["dy"], valid=v)
        rows.append((j, gi, t, bad, r["gx"], r["gy"], r["k"], r["fg_share"], r["w"], mad[0], mad[1]))
    for a in F.values():
        a.flush()
    return rows, time.time() - t_start, i1 - i0


def flow_between(a, b, p, dis):
    """Flow a -> b (native, pre-aligned by the median shift)."""
    fl = dis.calc(local_norm(a, p["norm_px"]), local_norm(b, p["norm_px"]), None)
    sx, sy = float(np.median(fl[..., 0][::8, ::8])), float(np.median(fl[..., 1][::8, ::8]))
    fl = dis.calc(local_norm(translate(a, sx / 2, sy / 2), p["norm_px"]),
                  local_norm(translate(b, -sx / 2, -sy / 2), p["norm_px"]), None)
    fl[..., 0] += sx
    fl[..., 1] += sy
    return fl


def build_ref(src, offset, stretch, n, side, p, dis_params, log):
    """Per-pixel median of the n usable frames of `stretch` (reference clock) closest to the window
    (side 'end': the last n, 'start': the first n). Quality: flow between the medians of the even and
    the odd frames (rms over the board, px) and the mean temporal std of the board pixels (DN)."""
    a, b = stretch
    i0, i1 = int(np.ceil((a + offset) * src.fps)), int(np.floor((b + offset) * src.fps))
    span = int(round(p.get("ref_span_s", 8.0) * src.fps))     # sample n frames spread over the part of the
    if side == "end":                                         # stretch nearest the window (up to ref_span_s)
        i0 = max(i0, i1 - span)
    else:
        i1 = min(i1, i0 + span)
    targets = list(np.unique(np.round(np.linspace(i0, i1, n)).astype(int)))
    fr = []
    for gi, f, bad in src.read(i0, i1 - i0 + 1):          # keep the first usable frame at or after each target
        if targets and gi >= targets[0] and not bad:
            fr.append((gi, f))
            while targets and targets[0] <= gi:
                targets.pop(0)
    idx = [gi for gi, _ in fr]
    st = [f for _, f in fr]
    ref = median_frames(st)
    h1, h2 = median_frames(st[0::2]), median_frames(st[1::2])
    fl = flow_between(h1, h2, p, make_dis(dis_params))
    board, _ = dot_texture(ref)
    q = float(np.sqrt(np.mean(np.sum(fl[board] ** 2, -1)))) if board.any() else float("nan")
    tstd = float(np.std(np.stack(st[:32]).astype(np.float32), 0)[board].mean())
    info = dict(stretch_ref_clock_s=[a, b], frames=[int(idx[0]), int(idx[-1])], n_frames=len(idx), frame_list=[int(x) for x in idx],
                t_ref_clock_s=float((np.mean(idx)) / src.fps - offset),
                half_vs_half_flow_rms_px=q, pixel_temporal_std_dn=tstd, board_share=float(board.mean()))
    log(f"    reference {a:.2f}-{b:.2f} s: frames {idx[0]}-{idx[-1]} ({len(idx)}), half-vs-half flow rms "
        f"{q:.4f} px, pixel temporal std {tstd:.2f} DN")
    return ref, info, idx


B2_CPARAMS = dict(codec="ZSTD", clevel=3, filters=["SHUFFLE"])


def write_b2(out, F, small, meta, log=print, nthreads=8):
    """Format v2 (a folder): dx.b2nd, dy.b2nd (T, H, W) int16 steps of flow_quant_px (default 0.001 px); confidence.b2nd (T, H, W) uint8 = round(255 *
    confidence); valid.b2nd (T, H, ceil(W/8)) uint8 = np.packbits(valid, axis=-1) (bitorder big); all blosc2 NDArrays,
    zstd level 3 + byte shuffle (lossless), one chunk per frame. frames.npz: the per-frame and small arrays
    (same keys as v1). meta.json. Read with hotair_lib.bosflow.read_b2."""
    import blosc2
    tmp = out.rstrip("/") + ".part"
    os.makedirs(tmp, exist_ok=True)
    cp = {"codec": blosc2.Codec.ZSTD, "clevel": 3, "filters": [blosc2.Filter.BITSHUFFLE], "nthreads": nthreads}
    T, H, W = F["dx"].shape
    step = float(meta["params"].get("flow_quant_px", 0.001))
    clipped = np.zeros((T, 2), np.int64)

    def quant(j, k):
        x = np.asarray(F[k][j], np.float32) / step
        clipped[j, 0 if k == "dx" else 1] = int((np.abs(x) > 32767).sum())
        return np.clip(np.round(x), -32767, 32767).astype(np.int16)
    arrays = {"dx": (np.int16, (T, H, W), lambda j: quant(j, "dx")),
              "dy": (np.int16, (T, H, W), lambda j: quant(j, "dy")),
              "confidence": (np.uint8, (T, H, W), lambda j: np.round(np.asarray(F["conf"][j], np.float32) * 255).astype(np.uint8)),
              "valid": (np.uint8, (T, H, (W + 7) // 8), lambda j: np.packbits(F["valid"][j], axis=-1))}
    for name, (dt, shape, get) in arrays.items():
        cpa = dict(cp, filters=[blosc2.Filter.BITSHUFFLE if dt == np.int16 else blosc2.Filter.SHUFFLE])
        a = blosc2.empty(shape, dtype=dt, chunks=(1,) + shape[1:], blocks=(1, min(shape[1], 270)) + shape[2:],
                         urlpath=os.path.join(tmp, name + ".b2nd"), mode="w", cparams=cpa)
        for j in range(T):
            a[j] = get(j)
        del a
    np.savez(os.path.join(tmp, "frames.npz"), **small, flow_quant_px=np.float64(step), clipped=clipped)
    meta = dict(meta, format="hotair BOS flow v2 (folder of blosc2 arrays)",
                storage=dict(dx=f"int16, native px = value * {step} (flow_quant_px in frames.npz); |shift| > 32.767 px "
                                "clipped (count per frame in frames.npz 'clipped')",
                             dy="same as dx", confidence="uint8, value/255",
                             valid="np.packbits(valid, axis=-1), bitorder big; unpack with np.unpackbits(..., axis=-1, count=W)",
                             quantisation_error=f"rms {step / 12 ** 0.5:.5f} px (uniform rounding), about 1-1.5% of the "
                                                "measured noise (0.02-0.04 px)",
                             compression="blosc2 zstd clevel 3 (bitshuffle for dx/dy, byte shuffle for the uint8 arrays), lossless on the stored values; one chunk per frame"))
    with open(os.path.join(tmp, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if os.path.exists(out):
        import shutil
        shutil.rmtree(out)
    os.replace(tmp, out)


def read_b2(folder, frames=None):
    """Load a v2 flow folder (or frames=slice/list of it). Returns a dict like the v1 npz: dx, dy (float32 px),
    valid (bool), confidence (float32 0-1), the per-frame arrays and meta."""
    import blosc2
    W = None
    small = dict(np.load(os.path.join(folder, "frames.npz")))
    W = int(small["native_size"][0]) // int(small["scale_to_native"])
    sel = slice(None) if frames is None else frames
    out = {k: blosc2.open(os.path.join(folder, k + ".b2nd"))[sel] for k in ("dx", "dy", "confidence", "valid")}
    out["valid"] = np.unpackbits(out["valid"], axis=-1, count=W).astype(bool)
    q = float(small.get("flow_quant_px", 0))
    if q:                                          # int16 steps -> float32 px
        out["dx"] = out["dx"].astype(np.float32) * q
        out["dy"] = out["dy"].astype(np.float32) * q
    out["confidence"] = out["confidence"].astype(np.float32) / 255
    for k, v in small.items():
        out[k] = v if v.ndim == 0 or frames is None or k in ("scale_to_native", "native_size", "ref_frames", "ref_t", "noise_px",
                                                            "flow_quant_px") else v[sel]
    out["meta"] = json.load(open(os.path.join(folder, "meta.json")))
    return out


def process(job, workdir, jobs=10, log=print, chunk=12):
    """job: dict (see handoff README). Writes job['out'] (npz) and a sidecar JSON next to it."""
    t_all = time.time()
    p = dict(job["params"])
    dis_params = dict(DIS_DEFAULT) | job.get("dis", {})
    os.makedirs(workdir, exist_ok=True)
    job = dict(job, sources=resolve_sources(job["sources"], job.get("raw_dir"), os.path.join(workdir, "damage_cache"), log))
    src = Sources(job["sources"])
    fps, offset = src.fps, job["offset_s"]
    refs_npz = os.path.join(workdir, "refs.npz")
    log(f"  {job['camera']} {job['window']['name']}: references")
    cache = None
    if job.get("refs_cache_dir"):                 # windows of one take share their two references
        import hashlib
        key = hashlib.sha1(json.dumps([job["camera"], job["refA"], job["refB"], p["ref_frames"], p.get("ref_span_s"),
                                       dis_params, p["norm_px"]], sort_keys=True).encode()).hexdigest()[:16]
        cache = os.path.join(job["refs_cache_dir"], f"{job['camera']}_{key}.npz")
    if cache and os.path.exists(cache):
        z = np.load(cache)
        refA, refB, dAB = z["refA"], z["refB"], z["dAB"]
        infoA, infoB = json.loads(str(z["infoA"])), json.loads(str(z["infoB"]))
        log(f"    references from the cache {os.path.basename(cache)}")
    else:
        refA, infoA, idxA = build_ref(src, offset, job["refA"]["stretch_s"], p["ref_frames"], job["refA"]["side"], p, dis_params, log)
        refB, infoB, idxB = build_ref(src, offset, job["refB"]["stretch_s"], p["ref_frames"], job["refB"]["side"], p, dis_params, log)
        dAB = flow_between(refA, refB, p, make_dis(dis_params))
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache + ".part.npz", refA=refA, refB=refB, dAB=dAB, infoA=json.dumps(infoA), infoB=json.dumps(infoB))
            os.replace(cache + ".part.npz", cache)
    board, _ = dot_texture(refA)
    log(f"    reference A -> B: median shift ({np.median(dAB[..., 0][board]):+.3f}, {np.median(dAB[..., 1][board]):+.3f}) px")
    np.savez(refs_npz, refA=refA, refB=refB, tA=infoA["t_ref_clock_s"], tB=infoB["t_ref_clock_s"], dAB=dAB)
    w0, w1 = job["window"]["t0_s"], job["window"]["t1_s"]
    i_first = int(np.ceil((w0 + offset) * fps))
    i_last = int(np.floor((w1 + offset) * fps))
    T = i_last - i_first + 1
    s = p["store_factor"]
    H, W = src.height, src.width
    Hs, Ws = H // s, W // s
    p["i_first"] = i_first
    mm = {}
    for n, shape, dt in (("dx", (T, Hs, Ws), np.float16), ("dy", (T, Hs, Ws), np.float16), ("valid", (T, Hs, Ws), bool),
                         ("conf", (T, Hs, Ws), np.float16), ("rows", (T, H, 2), np.float32), ("cols", (T, W, 2), np.float32)):
        mm[n] = os.path.join(workdir, f"{n}.npy")
        np.lib.format.open_memmap(mm[n], "w+", dt, shape).flush()
    chunks = [(job["sources"], a, min(a + chunk, i_last + 1), offset, refs_npz, p, dis_params, mm)
              for a in range(i_first, i_last + 1, chunk)]
    log(f"    frames {i_first}-{i_last} ({T}) in {len(chunks)} chunks on {jobs} processes")
    rows, done, t0 = [], 0, time.time()
    with mp.get_context("spawn").Pool(jobs) as pool:
        for r, el, n in pool.imap_unordered(run_chunk, chunks):
            rows += r
            done += n
            if done % (chunk * jobs) < chunk or done == T:
                rate = done / (time.time() - t0)
                log(f"    {done}/{T} frames, {rate:.2f} frames/s, {(T - done) / max(rate, 1e-6) / 60:.1f} min left")
    rows.sort()
    assert len(rows) == T and [r[0] for r in rows] == list(range(T)), "missing frames"
    R = np.array([r[1:] for r in rows], dtype=np.float64)
    usable = R[:, 2] == 0
    noise = np.nanmedian(R[usable][:, 8:10], 0) if usable.any() else np.array([np.nan, np.nan])
    meta = dict(format="hotair BOS flow v1", camera=job["camera"], window=job["window"], take=job["window"].get("take"),
                code_commit=job.get("code_commit"), units="native sensor pixels (3840x2160 grid)",
                sign="shift of the background as seen through the air: where reference content appears in the frame "
                     "(reference -> frame); +x right, +y down",
                stored_grid=f"{Ws}x{Hs}: cell (r, c) = mean over native pixels [r*s, r*s+s) x [c*s, c*s+s), s = "
                            f"scale_to_native = {s}; native pixel centre of cell (r, c) = (c*s + (s-1)/2, r*s + (s-1)/2)",
                field="dx, dy = total shift - global median - row medians - column medians (stored separately); "
                      "raw per frame: no temporal smoothing, no extra spatial smoothing",
                time="t_s on the reference clock (camera C's take recording); frame_index on this camera's timeline",
                references=dict(A=infoA, B=infoB, blend="w = clip((t - tA)/(tB - tA), 0, 1); field measured against A "
                                "minus w * flow(A -> B)"),
                params=p | dict(native_dump=None), dis=dis_params, fps=fps, offset_s=offset,
                sources=[dict(file=os.path.basename(x["path"]), frame0=x["frame0"], damaged_frames=x["damaged_frames"])
                         for x in job["sources"]],
                unusable_frames="usable=False: frame in a damaged span of the file (detected from the packets) or not "
                                "delivered by the decoder; its field is computed but must not be trusted",
                noise_px=dict(dx=float(noise[0]), dy=float(noise[1]),
                              method="median over frames of 1.4826 * MAD of the field over valid pixels"),
                processing_s=time.time() - t_all)
    out = job["out"]
    F = {n: np.load(path, mmap_mode="r") for n, path in mm.items()}
    small = dict(t=R[:, 1], frame_index=R[:, 0].astype(np.int64), usable=usable,
                 scale_to_native=np.int32(s), native_size=np.array([W, H], np.int32),
                 ref_frames=np.array([infoA["frames"], infoB["frames"]], np.int64),
                 ref_t=np.array([infoA["t_ref_clock_s"], infoB["t_ref_clock_s"]]),
                 noise_px=noise.astype(np.float32), noise_px_frame=R[:, 8:10].astype(np.float32),
                 shake_global=R[:, 3:5].astype(np.float32), shake_rows=np.asarray(F["rows"]), shake_cols=np.asarray(F["cols"]),
                 light_level=R[:, 5].astype(np.float32), person_share=R[:, 6].astype(np.float32),
                 ref_weight_B=R[:, 7].astype(np.float32))
    if p.get("store", "npz") == "b2":
        write_b2(out, F, small, meta, log)
    else:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".part.npz"
        np.savez_compressed(tmp, dx=F["dx"], dy=F["dy"], valid=F["valid"], confidence=F["conf"], **small,
                            meta=np.array(json.dumps(meta)))
        os.replace(tmp, out)
        with open(os.path.splitext(out)[0] + ".json", "w") as fh:
            json.dump(meta, fh, indent=1)
    size = os.path.getsize(out) if os.path.isfile(out) else sum(
        os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
    log(f"    -> {out} ({size / 1e9:.2f} GB), noise {noise[0]:.4f}/{noise[1]:.4f} px, {time.time() - t_all:.0f} s")
    return out
