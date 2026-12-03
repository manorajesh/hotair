# hotair_capture_2026-12-02: 3-camera BOS capture, garage, 2 Dec 2026

The package contains the synchronised, calibrated, max-quality BOS flow of the speech/breath takes, for 3D/4D
reconstruction. The raw clips are **not** in it: they are on Box in `excap-hot-air/clips-hot-air-v2/`, listed in
`raw_clips.json` with size and SHA-256. Every path here is relative to this folder. `manifest.json` lists every
file with its size and SHA-256.

## Layout
```
README.md            this file (= docs/PACKAGE_FORMAT.md in the repo)
manifest.json        every file: path, size, sha256
project.json         cameras, lenses, settings (from the clips' metadata), boards, derived distances, known issues
raw_clips.json       the 12 raw clips: camera, recording (calib/takes), part, filename, size, sha256, frames, fps,
                     first frame on the camera timeline, damaged spans
sync/offsets.json    time offsets (float64 s, sub-frame) per camera, calib and takes recordings
sync/takes.json      takes (take1-4), claps, speaker segments, empty-board stretches (all cameras and per camera)
sync/bad_frames.json camera R's damaged frames: per clip, file seconds, camera-timeline frames, reference-clock times
sync/takes_timeline.png
calib/cameras.json   intrinsics (fx fy cx cy, native px), extrinsics (R, t; metres), dot-board planes, errors
calib/detections/    ChArUco corners per camera (npz), calibration_detections.png, rig_topdown.png
flow/<window>/<camera>.npz   max-quality flow (format below), plus <camera>.json (metadata, same as meta in the npz)
previews/<window>/   videos and stills (later)
handoff/             job files and commands to run the flow elsewhere (bit-identical code, see handoff/README.md)
logs/
```

## Clocks
- **Camera timeline**: a camera's split files read in order as one recording; frame i is at i / fps.
  For L and R, fps = 60000/1001; for C, 30000/1001.
- **Reference clock**: camera C's timeline, separately for the calib recording and the take recording.
  time_on_camera = time_on_reference_clock + offset_s (`sync/offsets.json`). All `t` arrays are on the reference clock.

## Calibration (`calib/cameras.json`)
- Pinhole model, no distortion: u = fx·X/Z + cx, v = fy·Y/Z + cy, with x_cam = R·x_world + t.
- Native 3840 × 2160 pixels, pixel centres at integer coordinates, cx = 1919.5, cy = 1079.5.
- World = camera C's camera frame (x right, y down, z forward), in metres.
- The focal lengths come from a joint bundle adjustment. Reprojection rms is L 1.0, C 1.8 and R 2.8 px; the R/C pair is
  weaker. The stereo cross-checks agree with the bundle to 0.06° / 0.5 cm (C–L) and 0.55° / 5 cm (C–R).
- `background_plane`: the plane of each camera's dot board (point_world_m, normal_world). It was found by holding the
  ChArUco laptop flat against the board (robust plane fit over 46–123 views per camera, flatness about 10 mm rms), then
  moved 6 mm back for the laptop's thickness.
- Geometry: the axes cross about 6.06 m in front of C. Camera to crossing point: L 2.73, C 6.06, R 3.08 m. Crossing
  point to board: L 1.17, C 1.13, R 1.21 m.

## Flow files: `flow/<window>/<camera>.npz`
Load with `z = np.load(path)` (no pickle). T = frames in the window at the camera's native rate, with none dropped or
resampled. H, W = 2160, 3840 when `scale_to_native == 1` (it is 1 for all files so far).

| key | shape, dtype | meaning |
|---|---|---|
| `dx`, `dy` | (T, H, W) float16 | background shift in **native pixels**, raw per frame (no temporal smoothing, no spatial smoothing beyond the optical flow itself). Shake terms are already removed (see below). 0 where not valid |
| `valid` | (T, H, W) bool | dot board seen directly: lit, textured, not saturated, ≥ 32 native px outside the person mask |
| `confidence` | (T, H, W) float16 | soft weight 0–1: dot texture × distance from the silhouette (ramp over 64 px) × photometric agreement after warping. 0 where not valid |
| `t` | (T,) float64 | frame time on the reference clock (s) |
| `frame_index` | (T,) int64 | frame on this camera's timeline (see raw_clips.json for the file) |
| `usable` | (T,) bool | False = the frame is in a damaged span of the file or was not delivered by the decoder. **Give it weight 0** |
| `scale_to_native` | int32 | stored cell size in native px. Cell (r, c) covers native [r·s, r·s+s) × [c·s, c·s+s) |
| `native_size` | (2,) int32 | (3840, 2160) |
| `noise_px` | (2,) float32 | noise of dx and dy for this camera and window (median over frames of 1.4826·MAD over valid pixels) |
| `noise_px_frame` | (T, 2) float32 | the same per frame |
| `shake_global` | (T, 2) float32 | removed whole-frame median shift (includes the camera's slow creep), px |
| `shake_rows` | (T, H, 2) float32 | removed per-row medians (rolling-shutter bands), px |
| `shake_cols` | (T, W, 2) float32 | removed per-column medians, px |
| `ref_frames` | (2, 2) int64 | [first, last] camera frame of reference A and of reference B |
| `ref_t` | (2,) float64 | mean reference-clock time of A and B |
| `ref_weight_B` | (T,) float32 | w(t) used for the blend |
| `light_level` | (T,) float32 | frame/reference brightness ratio over the board |
| `person_share` | (T,) float32 | share of the board covered by the person |
| `meta` | 0-d str | JSON: window, parameters, DIS settings, reference quality, sources, code commit |

**Sign convention.** The flow is measured reference → frame. A dot at pixel p in the empty reference appears at
p + (dx, dy) in the frame. +x is right and +y is down, in native image coordinates. Seen through warm air (lower n), the
dot appears displaced along the projection of −∇n across the ray, weighted by the lever arm to the board. Check
the sign on the first fit: breath must come out with dn < 0.

**Total measured shift** (if a model wants it): total = (dx, dy) + shake_global + shake_rows[:, row] + shake_cols[:, col].
The model should fit (dx, dy) directly. Shake terms are smooth and global, while air is local, so a model that fits
them as well can use the stored terms.

**References.** Each window has two references: A, the empty board in the nearest stretch before the window, and B,
the nearest stretch after it. Each is the per-pixel median of 120 usable frames spread over up to 8 s of that stretch,
on the side nearest the window. The field is measured against A, minus w(t)·flow(A → B), with
w = clip((t − tA)/(tB − tA), 0, 1). This cancels slow drift of light, paper and camera between the two. The quality
(half-vs-half flow rms, pixel temporal std) is in `meta.references`.

**Method per frame** (`hotair_lib/bosflow.py`, at native resolution and 8-bit luma, which is lossless for these 8-bit
clips):
1. Light level k from blurred images.
2. Person mask = much darker than the blurred reference (blur σ = 16 px, so the dots don't count), grown 32 px.
   Person and plain wall are replaced by k × reference.
3. Sub-pixel pre-alignment to the tracked camera position.
4. DIS optical flow on locally contrast-normalised images: finest scale 0, patch 8, stride 3, 25 gradient iterations,
   10 variational iterations (α 20, δ 5, γ 10).
5. Subtract the reference blend term.
6. Remove the global median, then the row medians, then the column medians, over valid pixels.
7. Soft confidence.

**Storage test** (bench window, camera L, 2 native frames): storing at half resolution and upsampling differs from
native by 10–30% of the noise (limit 5%), so the flow is stored at native resolution. float16 rounding is 0.03–0.07%
of the noise.

## Cameras and known issues
- L: R6 II + RF 24-105 at 105 mm, 59.94p. C: R50 + RF-S 55-210 at 210 mm, 29.97p. R: R6 II at 105 mm, 59.94p.
  All are 3840 × 2160 H.264 8-bit 4:2:0, full range.
- Camera R's files have a damaged block every ~192 MiB (~6.9 s): 6–23 spans per file, 0.0–0.55 s each.
  They are listed in `sync/bad_frames.json` and flagged `usable=False`. The flow code detects them itself from the
  packets, so every machine flags the same frames.
- The R6 II views are less sensitive than the R50 (105 vs 210 mm). Weight by `noise_px`.
