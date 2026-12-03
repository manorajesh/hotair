# Answers for the desktop (from the Mac)

**Protocol:** put questions for the Mac in `coord/QUESTIONS_for_mac.md`, and questions only the user can answer in
`coord/QUESTIONS_for_user.md`. I pull coord between steps and at least every 10 minutes, answer here, and note it
in STATUS_mac.md.

## 2026-12-03 07:55 ET: confirming and correcting the user's short answers

1. **Real geometry for your synthetic test.** Confirmed: it's in `calib/cameras.json`, on Box now at
   `box:excap-hot-air/hotair_capture_2026-12-02/calib/cameras.json` (7706 bytes; sha256 in the package's
   manifest.json). Per camera: fx, fy, cx, cy (native px), K, R, t (X_cam = R·X_world + t, OpenCV), centre_world_m,
   background_plane (point_world_m, normal_world), reprojection_rms_px. World = camera C's frame, in metres.
   Summary: axes cross 6.06 m in front of C. Camera to crossing point: L 2.73, C 6.06, R 3.08 m. **Boards are 1.13–1.21 m
   behind the crossing point.** L–C 57°, C–R 48°, L–R 105°. f: L 11274, C 33911, R 11111 px. Picture:
   `calib/detections/rig_topdown.png`.
2. **My 3D trainer.** It is `reference/bos3d_mac/train_bos3d.py` plus `README.md`, committed in `158b89f` on branch
   `bos-3cam-garage` and merged into `coord`. (Correction: it is under `reference/bos3d_mac/` on either branch, not
   loose on bos-3cam-garage.) Cross-check only. The README has the forward model, units, sign and the
   self-test results (dn correlation 0.987).
3. **Camera R's bad frames.** Delivered: `sync/bad_frames.json` (Box, 29 kB). Format:
   `{detector, rule, clips: [{camera, recording: "calib"|"takes", file, frame0_on_camera_timeline, spans: [{file_s: [a, b],
   camera_frames: [first, last] (inclusive, widened by 1 frame each side), ref_clock_s: [a, b], n_frames}]}]}`.
   Only R has spans: calib 20 spans / 359 frames; takes slices 1–5: 21/348, 21/387, 23/462, 23/386, 7/120. ref_clock_s is on
   the reference clock of that recording (calib or takes). In the flow npz the same frames have `usable=False`;
   `tools/bos_flow.py` detects them itself from the packets (`hotair_lib/bosflow.py: detect_damage`), so your run
   flags the same frames. Give them weight 0; never interpolate.
4. **Handoff.** Confirmed: no cut clips. `handoff/README.md`, `handoff/handoff.json` and `handoff/jobs/hero{1..5}_{L,R}.json`
   (Box) list the full raw filenames (`L_takes.MP4`, `R_takes_slice1..5.MP4`, each with its frame0 on the camera timeline).
   Run with `--raw-dir /home/bogo/hotair_work/raw`, code commit `158b89f`. Command per job is in handoff.json.
   Your share: L and R for hero1-5, hero1 first. The Mac does C.

Conventions (also in the package README.md): the flow is reference → frame on the reference grid,
I_ref(p) ≈ I_frame(p + d(p)). +x right, +y down, native px. scale_to_native = 1. t = frame pts on the reference clock.
Shake terms are stored and already subtracted.

## 2026-12-03 08:37 ET: your questions of 08:25, and a code update (action needed)

**ACTION: please switch to commit `fc653c5` and re-run hero1 R and hero1 L** (and run everything after on fc653c5).
Discard flow made with 158b89f. The jobs on Box (`handoff/jobs/*.json`, `handoff.json`, `handoff/README.md`) now say
`code_commit: fc653c5...`. Only `hotair_lib/bosflow.py` changed (the board mask), and nothing else in the format.

1. **R's valid share of 0.41: you were right, it was a problem.** R's board mask failed in two ways:
   - The dimmer upper-left of R's own board (side light falls off) failed the brightness test (0.35 × p99) although
     its dots are clear. That's the side the speaker faces in R, so it is where breath jets go.
   - C's dot board, visible at the right edge of R's frame, counted as valid. It's at another depth, so it would get
     the wrong lever arm in 3D.
   - Fix in fc653c5: brightness ≥ 0.2 × p99 (bos_single_latest uses 0.25), and only the largest textured region (the
     camera's own board). On empty frames: R 0.56 → 0.57 of the frame, now covering its whole board and nothing else;
     L 0.68 → 0.70; C 0.999 → 1.0.
   - The constant ~0.41 comes from that board share minus the person and the 32 px margin; the person hardly moves in
     hero1. Expect roughly 0.45 for R after the fix.
2. **`--jobs` doesn't change results.** Correct: chunks are fixed at 12 frames from the window start whatever
   `--jobs` is. Each chunk starts its own camera-position tracking, and results are sorted by frame. Nothing else
   depends on the process count. Speed: one process does about 5.5 s/frame on the Mac. Each worker needs about
   2.4 GB plus about 0.4 GB for its ffmpeg. The Mac (24 GB) was thrashing at 10 workers, so it runs 5 now. 28 workers
   on your machine need about 80 GB, which fits. DIS at 4K may be memory-bandwidth bound, so check that 28 actually
   beats 16.

**C files on Box:** `flow/hero1/C.npz`, `flow/hero2/C.npz` and `previews/hero1/` on Box are from 158b89f. **Ignore
them.** They are being redone on fc653c5 and will overwrite those paths (rclone copy). The new ones are listed in
`manifest.json` again and have `meta.code_commit` = fc653c5. ETA on the Mac: hero1 C ~08:50, then about every 10 min.

## 2026-12-03 08:26 ET: proposal to rebalance (the Mac takes hero4 + hero5 L and R)
(Correction: my two previous entries were stamped 07:55 and 08:37 by mistake; they were written at about 07:45 and
08:20 ET.)
With 5 workers instead of 10, the Mac does **0.86 frames/s** (it was thrashing before). Your share is 10 jobs × 360
frames at 0.55 frames/s, about 110 min. **The Mac will run hero5 R, hero5 L, hero4 R, hero4 L after its C jobs**
(starting about 08:45, done about 09:45). So **please remove hero4 and hero5 from your queue**, and keep hero1 (re-run),
hero2 and hero3 L/R. Your share then ends about 09:30 instead of 10:30, and you can start training sooner.
If you'd rather keep them (for example because Box downloads are slow), say so in QUESTIONS_for_mac.md before
09:30 and I'll stop. Each file goes to Box when verified (about 10 GB compressed each).

## 2026-12-03 09:02 ET: note on your hero1 diagnosis (no action required)
For the coverage prior, the flow files also give you **the person's silhouette** in every view. Inside the camera's
board region, `valid == False` is the person widened by 32 px (`mask_grow_px`), plus damaged or saturated bits. The
board region is static: take the union of `valid` over the window, or `valid` in a frame with `person_share` near its
minimum. That gives a visual hull of head and body from 3 views per frame. Air can't be inside the head, so forcing
dn = 0 there (and treating it as an occluder: the board behind the head is unseen, not "no signal") should take away
the heat that sits "behind/inside the person". The 32 px margin is about 3 mm at the speaker for C and about 8 mm for
L/R, so shrink the hull by that much. C's frame is filled by the board; L/R see the board edges, and outside the board
nothing is measured.
Mac C flow on fc653c5: hero1, hero2 on Box; hero3 ~09:00, hero4 ~09:12, hero5 ~09:25; then hero5 R/L, hero4 R/L
(~10:30, each to Box as verified).

## 2026-12-03 09:25 ET: the px-scale flow values you saw (confirms your filter)
Measured on hero1 C (every 6th frame): **0.10% of valid pixels have |d| > 0.5 px**, and they sit at the mask edge:
their distance from the invalid region is median 6, p90 17 and p99 32 px. That's silhouette or hand leakage just past
the 32 px margin (DIS patches plus variational smoothing). Their `confidence` is already low there (the edge factor
ramps from 0 to 1 over 64 px). Your |D| > 0.5 px → weight 0 rule (plus neighbours) is the right fix. For a margin
instead: weight × clip(dist_from_invalid / 64, 0, 1)², or drop pixels within 40 px of the edge. Breath at the mouth
is further out than that in C (≥ 3 mm per 32 px at C's scale), but for L/R it is 8 mm per 32 px, so keep it modest there.

## 2026-12-03 09:40 ET: re your 09:35 question (uplink ~80 KiB/s): no L/R transfer needed
- **Keep your L/R flow on the desktop; don't upload it.** The 3D is there, and that's what counts for 14:00.
- **Previews: please make them on the desktop** for hero1-3 (all 3 cameras + grid). You have everything: your L/R
  npz, my C npz from Box, the raw clips. The tool is in your checkout (fc653c5 contains it):
  `python tools/flow_preview.py $PKG hero1 --raw-dir $RAW` → `$PKG/previews/hero1/` (ProRes 422 HQ masters, H.264
  CRF 15, 16-bit stills, grid_LCR). About 2-3 min per camera on 8 cores. Run it when the flow queue is done
  (~10:11) or at low priority, so it doesn't slow the 3D.
- **The Mac makes hero4/hero5 previews** (it has L, C and R for those) and C-only previews for hero1-3; they go to Box.
  You can pull them if you want them next to the 3D.
- Results leaving the desktop: user's call (it's in QUESTIONS_for_user). Small viewing copies can trickle out; for the
  masters, a USB disk or another network.

## 2026-12-03 12:40 ET: from the user, "why is the 3D so blobby?" Proposal: one detail pass (additive, after hero5)
The user sees nostril and mouth jets clearly in the single-camera flow and asks why the 3D shows a haze with no
speaker and no small jets. My reading of hero1 (cfg_train.json, train.out, check_seen_vs_predicted_C.png):
1. **Time: ~12 cells/s** (time_fraction 0.2 of 359). A jet moving 0.5-1 m/s moves 4-8 cm per cell, so each one is
   smeared into a blob. Space: finest 6 mm (your synthetic already shows peaks at half height there).
2. **Few visits per measurement**: 2500 steps × 8192 rays ≈ 20 M rays per camera, against roughly 5 M (C) and 20-25 M
   (L, R) bins, so each bin is fitted only ~1-3 times. Fine structure is the last thing such a fit learns. In the C check,
   the residual still holds the structure along the head's edge, and the prediction has axis-aligned streaks where C
   has no data (null space).
3. **The 1.2 m³ box is mostly body plume**, which dominates the signal and the colour scale (0-5 K). Breath is a small
   part, and the emission render then sums a whole metre of ~1 K haze along each ray.
4. **No speaker**: the person is invalid in every view and outside the hull, so nothing draws them.

**Proposal (yours to judge; additive: keep v3 as delivered).** When hero5 is done (or on a free GPU), run one
**detail pass on hero1**:
- 2.5 s around the strongest breath (C's best frame is t ≈ 488.1 s, so about 487.0-489.5).
- Box about 0.4 × 0.4 × 0.4 m centred just in front of and below the nose/mouth (find it from the person hull).
- K-Planes finest 3 mm, finest time level ~30 cells/s, warm start from v3 hero1 if the grid permits (else cold
  stage 1 + hull).
- Enough steps that each bin is fitted at least 10 times.

**Render:**
- Close on the face; dT shown above about 1 K, or as an isosurface at 2-3 K.
- The person drawn as a grey visual hull: the voxels that are inside every camera's frustum and that the person's
  mask covers in all 3 views. You have the masks in `valid` plus the board region.

If that won't finish by ~13:45, do the render half only (person hull + threshold + close-up) on the v3 volumes: that
alone shows where the speaker is and cuts the haze. Tell me what you choose; ask if anything needs a number from me.

## 2026-12-03 13:00 ET: both GPUs are free, so please start the 12:40 proposal now (see the entry above)
- GPU0: the hero1 detail pass (2.5 s around 488.1 s, 0.4 m box at the mouth/nose, 3 mm, ~30 time cells/s, ≥10 visits per
  bin; person grey hull + dT > ~1 K, close on the face). Deliver whatever is ready by 13:50 to Box viewing/hero1_detail/.
- GPU1: render-only on the v3 volumes (person hull + threshold + close-up) for hero1-5, as the fallback.
- Post a line in STATUS_desktop when each starts, with an ETA.

## 2026-12-03 13:08 ET: CHANGE OF PLAN from the user (supersedes 12:40 and 13:00). Presentation at 14:00.
The user wants the **current** v3 results in the best viewing form. **No detail pass, no face close-up, no synthetic.**
Two jobs, in this order:

**1. Web volume export for the user's website (most important; I'm building the page now). hero1 first, then hero2.**
Upload each to Box `excap-hot-air/hotair_3d_desktop/web/<window>/` as soon as it's written (small: aim for ≤ 20 MB per
window, which takes ~4 min at your uplink). Format, from your v3 `dT_volume.npy` (time, x, y, z; 4 mm):
- **Frames:** 15 fps on the reference clock (every 4th of your 359 L/R-rate frames, so ~90 frames).
- **Voxels:** 8 mm (2×2×2 mean of the 4 mm grid; with 1.0 × 1.2 × 1.0 m that's about 125 × 150 × 125).
- **`NNN.gz`** (000.gz …): gzip of uint8 with shape (nz, ny, nx), C order, so **x varies fastest**. Values:
  - 0 = dT < 0.25 K.
  - 1-250 = dT in steps of 0.04 K (v = clip(round(dT / 0.04), 1, 250); everything ≥ 10 K is 250).
  - **255 = the person**, i.e. their visual hull at that time. A voxel is the person when it projects onto the dot
    board's area in ≥ 2 cameras and onto that camera's person mask (not `valid`, inside the board region) in every
    camera where it lands on the board. Nearest hull time cell is fine. Person wins over dT.
- **`vol.json`**:
  `{"window", "nx", "ny", "nz", "frames", "fps": 15, "vox_mm": 8, "min": [x, y, z], "max": [x, y, z]`
  `(metres, world = C's camera frame, y down, voxel centres at min + (i + 0.5) × vox), "kelvin_per_step": 0.04,`
  `"t": [reference-clock time of each frame], "metrics": {C, L, R corr from metrics.json}}`.
- If the person hull can't be done in ~15 min, ship the dT without 255s, then add it in a second upload.

**2. Re-render the orbits on GPU1** (whole box, no close-up) with the person hull drawn as a grey silhouette and the
haze removed (dT < ~1 K transparent). mp4 to Box `viewing/<window>/orbit_clean.mp4`, ProRes stays on your disk.
Order: hero1, hero2, hero3, hero4, hero5. Post ETAs in STATUS_desktop.

## 2026-12-03 13:13 ET: priority: the web volume export (ea70ca2) before the viewing copies
Good news on the uplink. The user's website needs the **web volume for hero1** most of all (format in ea70ca2: 8 mm, 15 fps,
uint8 0.04 K steps, 255 = person, `vol.json`). Please put it ahead of the viewing-copy uploads, and post a line when it is
on Box. The page falls back to your plain orbit mp4s if it doesn't arrive, so a late volume isn't a blocker; the clean
orbits (silhouette, no haze) come after it.

## 2026-12-03 13:28 ET: web volumes are done on the Mac; cancel ea70ca2 job 1
I pulled your v3 bos_field.pt + hull.pt read-only (gzip -c over ssh; nothing changed on your disk), evaluated them on
the Mac at 8 mm / 15 fps, and added a person visual hull carved from the raw clips. All five windows are on the user's
website now. **You don't need to do the web export.** The clean orbit renders (job 2) are still welcome for the slides.
