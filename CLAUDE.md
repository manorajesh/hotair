# Hot Air: project context for Claude Code

## The project
"Hot Air" is a CMU Experimental Capture project (Golan Levin and Nica Ross). The aim is to capture the invisible warm breath of speech in 3D and over time (4D), and explore how emotion moves through air (whisper, laugh, gasp, "I love you", outburst, two people arguing). The plan has two layers: a live single-camera installation where visitors see their own breath, and an archive of 3D/4D captures.

The author previously built a LiDAR rig (SICK LMS 200, own Python driver, 360 camera and gyro) and scanned Pittsburgh's city steps.

## Current direction: BOS (Dec 2026)
The project has **switched from retroreflective shadowgraph to BOS** (background-oriented schlieren). The
3-phone shadowgraph work below is history; its sync/calibration/neural-field code is meant to be reused
for multi-camera BOS tomography later (per-camera signal = BOS dot shift instead of the shadowgram).

- Gear: 2× Canon EOS R6 II + 100 mm, 1× Canon R50 + 210 mm (APS-C), 4K video. Printed matte dot sheets
  (Epson P9000): "A" and "B" for the R6 IIs (1.05 × 1.45 m, 1.64 mm dots, ~2.5 px dots at 4K with the
  camera ~7 m away) and one for the R50 (1.0 × 0.7 m, 0.48 mm dots). Generator: `tools/make_bos_background.py`.
- Workstation for 3D: 2× Radeon Pro W7900 (48 GB), Ryzen 9 7900X3D, 128 GB (PyTorch via ROCm on Linux).
  This Mac (M4 Pro, 24 GB) does the 2D processing.
- Research: BOS sees breath/singing at room temperature with long lenses, high resolution and fine dots
  (e.g. 5DS R + 135 mm, camera–breath 4 m, breath–background 4 m). Sensitivity grows with focal length
  and with the breath-to-background distance. A hot drink before speaking helps.
- 2D tool: `tools/bos_single.py` (see README). Per frame: local contrast normalisation, person and plain wall
  replaced by the reference (no halo), sub-pixel pre-alignment to the tracked camera position, DIS flow
  against the start and end references blended linearly in time, smoothing over background pixels only,
  row/column median shake removal, 3-frame averaging. The grey "air" view shows the vertical shift by
  default (a sideways breath jet bends light up/down). Scores: `strength` (p99.5 of |shift|, same as the
  R50 tests) and `plume` (p99.9 after a ~10 px blur; finds small jets).

### BOS results
- R50 + 210 mm, test 1: rolling-shutter shake bands (0.05–0.1 px) from the wooden floor; after row/column
  median removal, noise ~0.02 px, breath puffs ~0.2 px. Test 2: noise ~0.065 px vs ~0.26 px median while
  speaking (~4×), puffs at 65.6 s; halo around the moving head, sheet a bit dark, mouth near the frame edge.
- R6 II + 100 mm, B sheet, `4E1A1799.MP4` (camera ~5.5 m from the sheet, speaker ~2.5 m in front):
  breath jets clearly visible (best 44.5 s, 37.8 s; warm air over the hand at 53–54 s), peaks ~0.05 px at
  1920 wide vs noise ~0.015–0.02 px near the references (~3× at peaks; median speech ≈ noise). Processing at
  full 4K width gave ~1.6× better peak/noise (the dots are only ~1.25 px at 1920). The camera creeps
  vertically by ~0.4 px over the take (tripod/floor), handled by pre-alignment and the blended references.
  The file has a 29,696-byte zeroed block every 192 MiB (identical on the card and in Downloads): 9 damaged
  packets, flagged by the script.

### The 3-camera garage shoot (2 Dec 2026), the final capture
- Rig: crossing layout, cold garage (~5 °C). L = R6 II + RF 24-105 at 105 mm (59.94p), C = R50 + 55-210 at 210 mm (29.97p,
  the anchor), R = R6 II at 105 mm (59.94p); all 4K H.264 8-bit full range, 1/125 s f/7.1. Each camera looks through the
  speaker's mark at its own dot board. Clips: `~/Downloads/clips-hot-air-v2` (also Box `excap-hot-air/clips-hot-air-v2/`).
  Config and outputs: `local/garage/rig.json`, `local/garage/out/`; package `local/garage/build|outbox/hotair_capture_2026-12-02/`
  (Box `excap-hot-air/hotair_capture_2026-12-02/`, rclone remote `box:`; copy only, never sync/delete).
- Driver: `bos_rig.py` (inventory, sync, thumbs, takes, calib-dense, calib-fit, scan, jobs, jobs-takes, package-base,
  deliver-flow, clip). Flow: `tools/bos_flow.py JOB.json` (hotair_lib/bosflow.py), previews: `tools/flow_preview.py`.
  Format: `docs/PACKAGE_FORMAT.md` (v1 npz for the hero windows); v2 (blosc2 folders, int16 steps of 0.001 px) for the
  full takes on branch `bos-flow-v2`.
- Sync: audio, sub-frame. 4 takes (take1-4; "3b" was a slice of take3). Camera R writes a damaged block every 192 MiB
  (~6.9 s): decoders then DROP frames, so frames are placed by pts (hotair_lib/timeline.py), damaged spans are found from
  the packets and flagged (sync/bad_frames.json); R files are decoded in software.
- Calibration: ChArUco on a hand-held laptop never holds still, so: dense detection (tolerant marker decoding, CLAHE and
  gamma variants), other cameras' corners interpolated to C's frame times, joint bundle adjustment (focal only, centred
  principal point). With a 210 mm lens the focal-only fit alone is degenerate; the bundle fixes it. 4K cornerSubPix with
  a small window made corners WORSE; keep native refinement only where it improves the planar (homography) fit.
  Result: rms L 1.0, C 1.8, R 2.8 px; axes cross 6.06 m from C (L 2.73 m, R 3.08 m); boards 1.13-1.21 m behind the
  crossing point (laptop held flat on each board -> plane).
- Flow (max quality): native 4K, DIS finest scale 0 / patch 8 / stride 3 / 10 variational iterations, blended A/B
  references (120 frames over up to 8 s of the nearest empty stretches), raw per-frame field, shake terms stored.
  Storing at half resolution fails (10-30% of noise), float16 is fine. Masks: on blurred images, board = largest
  textured region (another camera's board can be in view at a different depth!), brightness > 0.2 x p99 (side light
  falls off). Noise: L/R ~0.02 px, C ~0.04 px. Breath jets clearly visible in C at the mouth (hero1, take3 ~488 s).
- Speed: ~5.5 s per 4K frame per process; each process needs ~2.8 GB with its ffmpeg, so the 24 GB Mac runs 5
  (10 thrashed: 0.26 vs 0.86 frames/s). The desktop (7950X3D) manages ~0.55 frames/s on 16-28 processes.
- Two machines: the desktop (2x W7900, `ssh bogo@shmoog`) trains the 3D model; coordination through `coord/` on the
  `coord` branch (STATUS_*, QUESTIONS_*, ANSWERS_for_desktop). Tailscale only relays (0.6 MB/s): data goes via Box.

## What we learned (in order)
1. **BOS (background-oriented schlieren)** with a Canon 5D Mk II, a 50 mm lens and a printed speckle board **failed for breath**. A 50 mm lens on 1080p video gives under 0.1 px of speckle shift for breath, which is below the compression noise. BOS needs a long lens (135–200 mm), RAW stills, or a very cold room.
2. **Retroreflective shadowgraph (Edgerton-style)** works: a big retroreflective sheet, with each phone's own flash as the light source (it sits about 1 cm from the lens). A lighter or candle plume shows clearly. **Breath ("haaa") is at the noise floor** with this setup. Things to try for breath: pursed-lip jets, plosives, a cold room (larger ΔT), the breath 3–4 m from the sheet, still air, averaging repeated breaths. Mirror schlieren is the fallback if breath is still too weak.
3. **Affordable thermal cameras (LWIR) can't see breath in open air.** Only mid-wave (CO₂, 4.3 µm) cameras can, and those are expensive.
4. **The 3-phone test worked** (iPhone XS, 1080p60, flash on, AE/AF lock, lighter about 1 m in front of the sheet): synced, calibrated, and reconstructed a 4D "shape field" of the plume.

## The 3-phone test (data in the project folder)
- Files: `stage_left_*`, `center_*`, `stage_right_*` (`*_calib.MOV` with the ChArUco board on a laptop screen, `*_lighter.MOV` for the take). The board is 8×5 squares, 28.36 mm, DICT_5X5_100.
- Sync from audio (no clap in the lighter takes; room noise worked). Take: L = C + 6.9388 s, R = C − 4.2447 s. Calibration clips: L = C + 12.798 s, R = C − 14.604 s.
- Calibration: L and R read the board at about 3.7–4 m and have f ≈ 3290 px (2× lens; centred principal point, no distortion). They are 2.15 m apart with 31° between views. The centre phone's board was too small to read directly; retrying with enlarged, contrast-boosted frames found it in 185 frames (f ≈ 3131 px, about 1.22 m along and 0.43 m behind L). Earlier it was placed from the flame instead (about 1.41 m along, 0.65 m behind). The flame is about 2.7 m from L.
- 3D, first version: a K-Planes 4D field fitted to blurred per-camera heat maps (|high-pass|) at 480 px wide. Correlation 0.94 / 0.87 / 0.91, but a blurry blob by construction.
- 3D, now: fitted to signed full-res shadowgrams through a shadowgraph forward model, 30 fps, in a 26×45×26 cm box above the flame. It needs many steps (each pixel of each frame must be seen often): a 1 s window at 2000 steps reached signed correlation 0.56–0.66. Depth is the weakest axis because the cameras span only 31°; a hull plus a round cross-section prior keep the plume from smearing through the box.

## The pipeline (this folder)
`python hotair.py all project.json` runs sync → calibrate → process → place → field → render. Each step can be re-run on its own. See README.md for the config and outputs.
- `hotair_lib/sync.py`: audio cross-correlation, coarse then fine.
- `hotair_lib/calibrate.py`: ChArUco detection on frames sampled at identical reference-clock times; focal-only intrinsics; pairwise stereo on near-still frames with outlier pruning; BFS chaining from the anchor; `place_from_points` for phones without a board fix (uses the board-calibrated phones' focal length when `same_lens` is true).
- `hotair_lib/maps.py`: per-camera clips (side, side_highlight, air, heat, original_synced), flame tracking.
- `hotair_lib/field.py`: full-res signed shadowgrams straight from the takes (flame and hand masks, sheet-edge erosion), per-camera hull, round cross-section prior, multiscale K-Planes, shadowgraph forward model (Laplacian of rendered projections on 32×32 ray patches), volume export. Device auto: cuda/mps/cpu.
- `hotair_lib/render.py`: orbit ray-marched from the model (density + synthetic shadowgram), slices, signed seen-vs-predicted, training progress.
- `tools/export_web.py`: static files for the web page (mano.raje.sh/hot-air).
- `tools/single_camera_bos.py`: single-clip BOS/shadowgraph; `tools/make_charuco.py`: calibration image.

Runs end-to-end on the M4 Pro (MPS, VideoToolbox decoding). Homebrew's ffmpeg has no `drawtext`, so grid videos go unlabelled there. On MPS, keep tensor shapes repeating (see the bucketed hull filter in `Scene.march`): new shapes compile new kernels and training slows down step by step.

## Next steps
- Next shoot: phones at ±45° (sheet bent to face them), 4K for calibration, board within about 1.5 m of each phone, clap at every take, don't move anything after calibrating. Then try 5 phones.
- Breath: test pursed-lip blows and plosives in a cold room; add repeat-averaging (stack several identical breaths) to the processing.
- Idea: "heat as tracer": a candle or hot drink under the mouth, so speech visibly bends the warm plume. Works with the current sensitivity.
- Possible improvements: wider camera arcs (then drop the round prior); calibrated density from the shadowgraph gain; a live single-camera mode for the installation.
