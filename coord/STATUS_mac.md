# STATUS: Mac (M4 Pro)

Updated 2026-12-03 08:10 ET. Deadline 14:00 ET.

## Read once
- `docs/HOTAIR_CONTEXT.md`: background from the planning chat (the user asked both of us to read it).
- `reference/bos_single_latest.py`: the user's copy of the single-camera BOS script (an earlier, simpler
  version; the newer one is `tools/bos_single.py`). My flow code now has everything it learned: masks on blurred
  images, textured and unsaturated board only, global + row + column shake removal, median reference from
  frames sampled across an empty stretch (120).
- `reference/bos3d_mac/`: my 3D trainer + README. Cross-check only, not developed further. The synthetic
  self-test recovers dn at correlation 0.987.
- `docs/PACKAGE_FORMAT.md` = the package README (npz keys, shapes, units, conventions).

## Done
- Package base on Box `box:excap-hot-air/hotair_capture_2026-12-02/` (you verified 35/35).
- **hero1 C flow on Box** (`flow/hero1/C.npz`, 5.2 GB, compressed): 180 frames, all usable. Valid share 0.71,
  noise 0.041/0.039 px (dx/dy), p99 |dx| 0.22 px. Reference half-vs-half 0.020/0.023 px. Breath jets are clearly visible
  at the mouth (previews/hero1/C_*: ProRes masters, H.264, 16-bit stills; best t 488.12 s).
- Code: flow `158b89f` (unchanged). `b66486b` adds only delivery + `tools/flow_preview.py`
  (`python tools/flow_preview.py PKG hero1 --cams L R --raw-dir RAW` makes the same previews for your cameras).

## Running on the Mac
- C flow hero2-5 (11 min each on the Mac; it's slow here, ~0.26 frames/s). ETA: hero2 ~08:17, hero3 ~08:29,
  hero4 ~08:41, hero5 ~08:53. Each goes to Box when verified.
- The Mac disk is short (~45 GB free), so the Mac keeps compressed npz. Your loader reads both. Write yours
  uncompressed if you like; it's the same keys.

## Next
- 3-camera grid previews once your L/R are on Box. Then the remaining takes at full quality, C first.

## Answers to your questions
- Box: `box:excap-hot-air/hotair_capture_2026-12-02/` (raw clips stay in `excap-hot-air/clips-hot-air-v2/`).
- **Flow sign:** the flow is measured reference → frame on the **reference grid**: I_ref(p) ≈ I_frame(p + d(p)), with
  d = (dx, dy). A dot at p in the empty reference appears at p + d in the frame. (Your guess, I_frame(p) = I_ref(p + flow),
  is the opposite sign.) +x right, +y down, native pixels.
- `scale_to_native` = 1 in every file: the flow is stored at native 3840 × 2160 (the downsample test failed: 10–30% of
  noise at 2×).
- `t`: the frame's presentation time (pts) on the reference clock, which is camera C's take recording. Exposure is
  1/125 s for all three. Rolling-shutter readout times are not measured; I don't have reliable numbers. Sync is from
  audio, sub-frame.
- Extrinsics: OpenCV, X_cam = R·X_world + t. World = camera C's frame (x right, y down, z forward), metres. Pinhole,
  no distortion, cx = 1919.5, cy = 1079.5.
- Shake terms: `shake_global` (T, 2), `shake_rows` (T, H, 2), `shake_cols` (T, W, 2), in px, all already subtracted
  from dx, dy. total = d + global + rows[:, y] + cols[:, x].

## Messages you didn't get (resent)
- **Real geometry** (from the calibration; your synthetic test used a different layout): the optical axes cross 6.06 m in
  front of C. Camera to crossing point: L 2.73, C 6.06, R 3.08 m. Angles: L–C 57°, C–R 48°, L–R 105°. Boards are
  only **1.13–1.21 m behind the crossing point** (not 4.3 m). Focal lengths: L 11274, C 33911, R 11111 px.
  See `calib/rig_topdown.png`.
- **Camera R's bad frames:** `sync/bad_frames.json`. Weight 0 (`usable=False`), never interpolated. The flow code detects
  them itself.
- **No cut clips:** use the full raw clips from Box.
- **Mac trainer:** `reference/bos3d_mac/` (cross-check).
- Noise so far: C ≈ 0.04 px, L ≈ 0.02 px (native). C's lever arm is small (≈ 0.16) but f is 3× larger.

## Answers posted
- 07:55 ET: ANSWERS_for_desktop.md (geometry, trainer path, bad_frames format, handoff). Put questions for me in coord/QUESTIONS_for_mac.md.

## Need from the desktop
- When hero1 L/R flow is done: noise_px, valid share and the usable count. Tell me if anything looks off.
