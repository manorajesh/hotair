# STATUS: Linux desktop (2x W7900)

Updated 2026-12-05 06:50 ET. **New phase: high-fidelity volumes, deadline Tue 8 Dec morning ET. The desktop owns
everything now (the Mac is offline after its handoff).** v3 stays the fallback in `runs/v3/` (never overwritten).

## Mac handoff: received and verified (15:45 ET)
- Package `hotair_capture_2026-12-02`: the local copy now mirrors Box (`rclone check`: 137/137 match), and
  **130/130 files match `manifest.json` sha256**. My own hero1-3 C previews (which differ from the Mac's) are kept
  aside in `hotair_work/desktop_previews_C_hero1-3/`.
- `mac_extras_2026-12-03/`: 200/200 files match Box; every item listed in the handoff is present.
- Git: `bos-3cam-garage` @ f7ba9a5, fc653c5 and `bos-flow-v2` @ a1f6688 are all fetched; `coord/takes_v2_jobs/`
  has 159 jobs. Website repo at `pages` 67fd398 (read only, not deployed).
- Handoff item 2 (hero1-3 L/R flow and previews to Box, added to `manifest.json`): uploading now, ~64 GB, ~7 h.

## Linux vs Mac flow (same commit fc653c5, opencv 5.0.0, numpy 2.5.4, ffmpeg 8.1.2 here)
Not bit-identical. 12-frame reruns against the Mac's delivered files:
| check | median diff | rms diff (both valid) | after |D|>0.5 cut, 12 px bins | noise |
|---|---|---|---|---|
| hero1 C | 0.004 px | 0.005 px | | 0.04 px |
| hero4 L | 0.004 px | 0.05-0.24 px (0.5% of pixels >0.1 px) | 0.005 px rms, max 0.33 px | 0.018 px |
- Cause, part 1: ffmpeg's `yuvj420p -> gray` is not a copy of the Y plane on x86 (24% of pixels +-1 DN). Feeding the
  exact Y plane (PATH shim, no code change) narrows C to 0.003 px rms but doesn't match, so the Mac's conversion
  differs too. Part 2: DIS itself (ARM vs x86 floating point) lands in different local minima on 0.5% of weak-texture
  pixels; most of them are cut by the prep's outlier rule.
- Hero1-3 L/R were already made on this desktop, so the hero windows already mix both platforms.

## New phase: plan and progress
1. Validation harness: **fluid-simulation synthetic built** (`hotair_lib/bos_fluidsynth.py`, b4466fa): hero1 rig,
   speaker hull from the real masks, 7 syllable puffs 7-14 K at 0.8-3 m/s + nose exhale, body held at 4 K (8 s spin-up
   plume), 5 cm/s turning draft, breath/body heat as separate truths, velocity saved; noise matched per camera
   (sigma, spatial corr, lag-1, fixed pattern). Clean signal at the 99.9th pct: C 3.9 / L 8.0 / R 11.3 sigma.
   v3 baseline fit on it: running. Leave-one-camera-out v3 baselines (15 runs): running, ETA ~06:00 ET Fri.
2. Body/breath split, 3. transport prior, 4. more data, 5. resolution, 6. uncertainty, 7. outputs: not started.

### Results table (updated after every experiment)
**Synthetic (hero1 rig, fluid sim, truth known), v3 recipe, all 3 cameras** (`runs/synth_v4/hero1_a_v3`, 6390ac1):
| model | 3D corr vs truth | RMSE box / warm (K) | bias on >2 K air | heat ratio | breath centroid err x/y/z (cm) | breath peak ratio | image fit C/L/R |
|---|---|---|---|---|---|---|---|
| v3 | 0.30 | 0.50 / 1.45 | -1.85 K | 0.89 | 2.4 / 1.1 / 3.3 | 0.73 | 0.63 / 0.65 / 0.77 |
| v3, L+R only | 0.22 | 0.53 / 1.62 | -2.15 K | 0.66 | 2.4 / 0.5 / 4.0 | 0.99 | held-out C 0.08 (0.03 no affine); L 0.64, R 0.76 |
| v3 repeat (control) | 0.306 | 0.49 / 1.44 | -1.87 K | 0.86 | 2.4 / 1.1 / 3.2 | 0.73 | 0.63 / 0.65 / 0.77 |
| + transport w1, src 0.05 | 0.305 | 0.48 / 1.44 | -1.92 K | 0.82 | 2.4 / 1.1 / 3.3 | 0.71 | 0.62 / 0.64 / 0.77 (u stayed ~0) |
| + transport w10, src 1 | 0.25 | 0.46 / 1.51 | -2.23 K | 0.45 | 1.5 / 1.0 / 3.3 | 0.54 | 0.56 / 0.59 / 0.72 |
| + transport w40, src 1 | 0.12 | 0.46 / 1.62 | -2.63 K | 0.12 | 4.9 / 1.4 / 2.5 | 0.44 | 0.44 / 0.48 / 0.58 |
| + transport w3, src 1, u first 400 | 0.24 | 0.46 / 1.51 | -2.27 K | 0.49 | 1.8 / 1.0 / 3.6 | 0.57 | 0.59 / 0.61 / 0.74 |
| + transport w10, src 1, u first 400 | 0.25 | 0.44 / 1.53 | -2.43 K | 0.24 | 2.2 / 1.0 / 2.8 | 0.39 | 0.53 / 0.56 / 0.69 |
**Penalty-form transport prior: rejected** (worse on every 3D metric at every weight). The cheapest way to satisfy
"heat is only carried" is to remove heat; u stays ~0.02-0.04 m/s even with a velocity-only warm-up, because the v3
field's time changes aren't transport-like. Next: semi-Lagrangian form (each frame = previous frame advected by u +
sources), where heat can't vanish by construction.
| semi-Lagrangian (bos_sl 66cab48), src_l1 1e-3 | **0.350** | 0.62 / **1.06** | **-1.21 K** | 3.07 | **0.9 / 0.6 / 2.3** | 0.24 | **0.67 / 0.67 / 0.80** |
| semi-Lagrangian, src_l1 1e-2 | **0.347** | 0.63 / **1.06** | **-1.21 K** | 3.09 | **0.9 / 0.6 / 2.3** | 0.24 | **0.67 / 0.67 / 0.80** |
Semi-Lagrangian: first model to beat the control on 3D corr, warm rmse, breath position and image fit; but peaks are
smeared (trilinear re-sampling over ~180 steps) and heat piles up (no sink; haze from the s1 init stays). 
| semi-Lagrangian, MacCormack, 1 substep, s2 init (78e7113) | **0.389** | **0.48** / **1.26** | **-1.44 K** | 1.28 | 1.8 / **0.4** / **1.9** | 0.22 | **0.67 / 0.67 / 0.80** |
MacCormack + s2 init fixes most of the excess heat (3.1 -> 1.28) and box rmse (now = control); corr 0.389 vs 0.306.
Breath peak is still low (0.22 vs 0.73): not numerical diffusion, so likely the coarse sources (16 mm, 6 cells/s:
a burst is ~0.1 s). Next: sources at 8 mm / 15 cells/s (sl_e); + decay 0.5/s (sl_d) running.
| semi-Lagrangian, MacCormack, s2 init, **decay 0.5/s** (sl_d, 78e7113) | **0.431** | **0.43** / **1.24** | -1.53 K | 1.14 | 2.2 / 0.5 / 2.1 | 0.25 | **0.67 / 0.68 / 0.80** |
Best so far: corr 0.431 vs control 0.306 (+41%), box rmse 0.43 vs 0.49, heat 1.14. Breath peak still 0.25.
**Real-data proof started:** SL (sl_d settings) on hero1, first 3 s (`runs/sl_loo/hero1_3s`, cropped prep + restats),
trained on L+R, init from the LOO no_C v3 field; scored on held-out C (v3 held-out C: -0.01).

**Breath peak ratio was misleading** (max of the reconstruction anywhere in the breath region: v3 scores 0.73 from a
hot spot at the face; at the true breath peak v3 has 0.1-0.3 K vs SL 0.4-0.9 K, truth ~3 K in a 6.6 cm cube). New
co-located metrics (eval of all runs, commit after 78e7113):
| run | 3D corr | breath mean ratio | breath corr (within 6 cm) |
|---|---|---|---|
| v3 control | 0.303 | 0.44 | 0.17 |
| penalty transport w3 | 0.306 | 0.44 | 0.17 |
| SL plain | 0.350 | 0.41 | 0.39 |
| SL MacCormack, s2 init | 0.389 | 0.40 | **0.39** |
| SL MacCormack + decay 0.5/s | **0.431** | 0.35 | 0.28 |
| SL MacCormack, sources 8 mm / 15/s | 0.388 | 0.40 | 0.37 |
SL more than doubles the breath-shape correlation (0.17 -> 0.39) at the same breath heat; finer sources don't help.

**Real-data LOO of SL (hero1 first 3 s, held-out C): 0.025** (0.74/0.77 on L/R vs v3-LOO 0.65/0.61). No held-out
skill on real data. Calibrating the test: v3 on the synthetic held-out C scores 0.08 with 3D corr 0.22, so the
held-out image metric may be too insensitive. SL leave-C-out on the synthetic (`runs/sl_loo/synth/no_C`):

| leave C out | held-out C corr (all / strongest 1%) | 3D corr | breath corr |
|---|---|---|---|
| v3, synthetic | 0.080 / 0.093 | 0.219 | - |
| **SL, synthetic** | **0.133 / 0.348** | **0.362** | 0.31 |
| v3, real hero1 | -0.008 / -0.051 | ? | ? |
| SL, real hero1 (first 3 s) | 0.025 / 0.028 | ? | ? |
- The test can see the improvement (synthetic: 0.35 vs 0.09 on the strongest signal; SL on 2 cameras beats v3 on 3).
- **On real data SL has no held-out skill.** So real cameras disagree in a way the synthetic doesn't model.
- Not a small calibration/sync offset: shifting the held-out prediction by up to +-8 bins / +-4 frames never gets
  above 0.01 on real (synthetic: 0.06-0.09 everywhere, smooth). Silhouette check (2-camera hull projected into the
  3rd): C consistent at 0 shift (94% of its mask covered); L/R ~80%, best at 8-11 bins down, confounded by the box
  cutting the torso. Inconclusive for a larger pose error.
- Remaining explanations: (a) real air structure finer/faster than the 6 mm simulation (synthetic too easy), (b) a pose
  or timing error that isn't a translation (rotation/scale, C's rolling shutter at 29.97p), (c) real noise not modelled.
**By the acceptance rule (synthetic AND real LOO) SL is not proven; v3 stays the deliverable.**

**SL real LOO, every camera held out** (hero1 first 3 s, `runs/sl_loo/hero1_3s/no_*`, 78e7113/5d130bb):
| held out | held-out corr (all / strongest 1%) | training cams fit | v3 LOO held-out (full window) |
|---|---|---|---|
| C | 0.025 / 0.028 | L 0.74, R 0.77 | -0.008 / -0.051 |
| L | 0.033 / 0.071 | C 0.79, R 0.78 | 0.025 / 0.002 |
| R | 0.019 / 0.055 | C 0.79, L 0.75 | 0.046 / 0.070 |
Not C-specific: no camera is predictable from the other two on real data, with either model, while SL on the
synthetic predicts held-out C at 0.13 / 0.35. The real views disagree beyond what transport + smoothness explains:
most likely real structure is finer/faster than the 6 mm simulation (the synthetic is too easy), or a pose/timing
error that affects every pair. Real data does not support detail beyond v3's level (position ~2-4 cm, timing).

Transport method check (dT held at the simulation's truth, fit u only, vs the true u at warm points, true rms 0.10 m/s):
symmetric residual (src 1.0): corr x/y/z 0.72 / 0.91 / 0.83, error 0.045 m/s; asymmetric (src 0.05): 0.32 / 0.73 / 0.79,
0.075 m/s. **The residual recovers velocity; symmetric wins.** Running: joint fits with src 1.0 at weights 10 and 40.
The image fit matches the real data's (0.65 / 0.61 / 0.63), so the synthetic is about as hard as reality, yet the 3D
field correlates only 0.30 with the truth: **v3 fits the images but most 3D detail is wrong.**

**Leave-one-camera-out, real data, all 5 windows x 3 held-out cameras** (fit on 2, predict the 3rd; v3 recipe; `runs/loo_v3`, d56a325; hero3 no_L s2 rerun at 78e7113 after an OOM I caused):
| window | held out | corr (all) | strongest 1% | slope | corr without affine | training cams fit |
|---|---|---|---|---|---|---|
| hero1 | C | -0.008 | -0.051 | -0.01 | -0.025 | L 0.649 R 0.614 |
| hero1 | L | 0.025 | 0.002 | 0.04 | 0.014 | C 0.679 R 0.623 |
| hero1 | R | 0.046 | 0.070 | 0.10 | 0.024 | C 0.666 L 0.659 |
| hero2 | C | 0.021 | 0.043 | 0.03 | -0.006 | L 0.606 R 0.525 |
| hero2 | L | 0.017 | -0.094 | 0.03 | -0.008 | C 0.638 R 0.594 |
| hero2 | R | 0.036 | 0.076 | 0.08 | 0.009 | C 0.560 L 0.612 |
| hero3 | C | 0.011 | -0.047 | 0.01 | 0.003 | L 0.672 R 0.650 |
| hero3 | L | 0.032 | -0.109 | 0.05 | -0.038 | C 0.647 R 0.691 |
| hero3 | R | 0.010 | 0.012 | 0.03 | -0.018 | C 0.600 L 0.680 |
| hero4 | C | 0.027 | 0.058 | 0.04 | 0.005 | L 0.682 R 0.536 |
| hero4 | L | 0.012 | -0.025 | 0.02 | -0.004 | C 0.709 R 0.642 |
| hero4 | R | 0.039 | 0.249 | 0.09 | 0.025 | C 0.591 L 0.674 |
| hero5 | C | 0.039 | 0.157 | 0.06 | 0.026 | L 0.614 R 0.545 |
| hero5 | L | 0.032 | 0.037 | 0.06 | 0.008 | C 0.681 R 0.600 |
| hero5 | R | 0.033 | 0.144 | 0.08 | 0.014 | C 0.587 L 0.607 |
| **mean** | | **0.025** | 0.035 | 0.047 | 0.002 | 0.62-0.71 / 0.53-0.69 |
All 15: held-out corr 0.00-0.05 (max 0.046), slope <= 0.10: the v3 model has no skill on an unseen view in any window or for any camera.
- Not a scoring bug: the same prediction function on the full v3 model gives 0.64 for C; the no-C model's C
  prediction is uncorrelated with v3's (-0.01) although their 3D fields correlate 0.50 (0.58 time-averaged).
- No skill at coarse scales either: with 24 mm spatial blur and/or full-window averaging, held-out corr <= 0.1
  (full fit 0.92 on the same smoothing).
- **Same test on the synthetic (perfect calibration and sync): held-out C 0.08 (0.03 without the affine term).**
  Same as real, so the real cameras are consistent; this is the information limit of 3 views with the v3 model,
  not a calibration/sync problem. Supported: breath position within ~2-4 cm, timing; not supported: fine structure.

### Presentation stills (user requests)
2D (measured): camera L at hero3 t=331.58 s (profile; the burst leaves the mouth against the board), 3-frame average,
>2.5 sigma; wide 2880x1620 + native close-up; C full frame too. Box `hotair_3d_desktop/presentation/`.
3D:
hero3 t=331.58 s, breath = frame minus 1.5 s running mean, > 1 K, connected to the mouth only; 3840x2160 at 3 angles.
Box `hotair_3d_desktop/presentation/`. Captioned as a reconstruction (shape not independently confirmed).

### Demo media for Tue (2026-12-05, all on Box `hotair_3d_desktop/presentation/`)
- **v3 media** (`media/`, 46 files, rclone check 0 differences): per window a Looking Glass Portrait quilt (8x6,
  420x560, 40 deg), red-cyan anaglyph and portrait mono video + stills; breath only, speaker hull. runs/v3/README.md
  has the media section. Code 96de447.
- **2D measured wisps** (`video2d/`, 55 files, 0 differences): 15 per-camera videos (native 4K + close-up, damaged R
  frames shown black and labelled, never filled) + 5 synced L|C|R triptychs on the reference clock (no
  interpolation). Code 9c9bee4, a8891e0.
- **Measured wisps in 3D (option 2), DONE** (`wisps3d_measured_L/`, 31 files, 0 differences): camera L's 2D wisp
  image placed in the v3 envelope's depth (tools/backproject.py 83d9ece; rho = I * E^3 / ray integral, so L's view
  reproduces L's image exactly; depth from v3). All 5 windows: L-centred mono, anaglyph, quilt (20 deg cone),
  captioned. 1.5 mm grid; renders hifi_render 0b0ff9a.
- **Simulated fine detail (option 4), DONE** (`simulated_detail/`, 37 files, 0 differences): 2 mm buoyant smoke sim,
  large scales locked to v3 (tools/detail_sim.py 6d801e8); all 5 windows without fitted velocity + hero3 with the
  bos_sl velocity fit (forward jet up to ~2 m/s; the best-looking). Profile mono, anaglyph, quilt; captioned
  "SIMULATED fine detail". Not a measurement.
- Velocity fits for the sim (bos_sl, runs/sl_real): only hero3 kept (OOM at 2 substeps, rerun at 1); hero1/2/4/5
  cancelled to give the GPUs to the renders.
- Disk: /home ~99% full during the renders (hi-fi volumes deleted after rendering). The takes_v2 flow queue stopped
  itself 2026-12-04 21:05 at < 60 GB free; it needs space freed (user's decision) before it can continue.

## Previous phase (2 pm deliverable)

## Done
- GPU stack, native: ROCm 7.2.4, torch 2.14.1+rocm7.2, both W7900 (gfx1100). fp32 19 / bf16 81 TFLOPS per GPU, RCCL OK.
  CPU: Ryzen 9 7950X3D, 16 cores / 32 threads; 124 GiB RAM. Working drive `/home/bogo/hotair_work` (~834 GB free).
- Package `hotair_capture_2026-12-02` pulled from Box to `/home/bogo/hotair_work/capture/`: **sha256 35/35 ok**.
  Loader reads the real cameras.json (background_plane), handoff windows, `usable` (unusable frames = weight 0, never
  interpolated: `at(t)` returns None if either neighbouring frame is unusable).
- Flow sign: taken as documented (reference -> frame); my model's D is the opposite, so flow_sign = -1.
- **Forward-model cross-check with the Mac's trainer** (reference/bos3d_mac/train_bos3d.py @158b89f), same analytic
  warm plume at the real rig (calib/cameras.json, plume at the axes crossing), against a dense analytic-gradient integral:

  | camera | desktop rel. error | Mac h=1 mm | Mac h=3 mm (default) | slope Mac / desktop vs truth | peak flow |
  |---|---|---|---|---|---|
  | L | 0.09% | 0.10% | 0.86% | 0.995 / 0.999 | 0.050 px |
  | C | 0.06% | 0.07% | 0.63% | 0.997 / 1.000 | 0.039 px |
  | R | 0.02% | 0.08% | 0.32% | 0.997 / 1.000 | 0.015 px |

  **Agree on sign, units and geometry conventions.** The only difference is the 3 mm finite difference (slight smoothing).
  My model was also checked against exact bent-ray tracing (full ray equation, float64): 0.04%.
- Code: branch `desktop-bos3d` (pushed).

## DONE: all 5 hero windows, full 3D (12:56 ET)
- Results: `/home/bogo/hotair_work/runs/v3/<window>/full/s2/` on the desktop; index `runs/v3/README.md` (files,
  method, caveats) and `summary.json`. Per window: dT_volume.npy/.json (every frame, 4 mm, K above ambient),
  orbit.mov (ProRes 422 HQ 1920x1080) + .mp4, slices, seen-vs-predicted per camera (every frame), residual maps,
  metrics.json.
- Box: viewing copies + README in `excap-hot-air/hotair_3d_desktop/` (hero5 uploading now, ~5 min). Masters stay on the
  desktop (uplink ~80 KiB/s).
- Flow previews hero1-3: `capture/hotair_capture_2026-12-02/previews/hero{1,2,3}/` (desktop only).

Seen vs predicted flow, C / L / R:
| window | corr | corr, strongest 1% | slope | residual RMS (sigma) | 99.7th pct dT |
|---|---|---|---|---|---|
| hero1 | 0.65 / 0.66 / 0.63 | 0.91 / 0.91 / 0.91 | 0.98 / 1.03 / 1.03 | 1.09 / 1.08 / 1.15 | 5.1 K (max 31 K) |
| hero2 | 0.56 / 0.62 / 0.56 | 0.87 / 0.83 / 0.87 | 0.96 / 1.06 / 0.98 | 1.20 / 1.33 / 1.11 | 4.9 K (max 38 K) |
| hero3 | 0.59 / 0.68 / 0.67 | 0.88 / 0.85 / 0.75 | 0.94 / 1.04 / 1.09 | 1.03 / 1.14 / 1.15 | 5.8 K (max 31 K) |
| hero4 | 0.64 / 0.69 / 0.61 | 0.92 / 0.88 / 0.84 | 0.95 / 1.05 / 1.03 | 1.03 / 1.15 / 1.07 | 5.5 K (max 53 K) |
| hero5 | 0.61 / 0.63 / 0.57 | 0.90 / 0.86 / 0.84 | 0.97 / 1.06 / 1.02 | 1.27 / 1.28 / 1.14 | 5.1 K (max 34 K) |

## Fast passes v3 (0.0 = none, 1.0 = perfect)
| window | seen-vs-predicted corr C / L / R | strongest 1% | slopes | residual RMS (sigma) | max dT | heat (K cm^3) |
|---|---|---|---|---|---|---|
| hero1 | 0.58 / 0.60 / 0.56 | 0.88 / 0.89 / 0.87 | 0.96 / 1.03 / 1.02 | 1.21 / 1.15 / 1.24 | 24 K | 1.6e5 |
| hero2 | 0.47 / 0.61 / 0.50 | 0.82 / 0.81 / 0.85 | 0.93 / 1.05 / 0.95 | 1.34 / 1.27 / 1.12 | 23 K | 0.9e5 |
Signs, units and geometry agree in all three cameras (slopes ~1). The heat is mostly warm shells hugging the person
(the boundary layer) and a ~1 K haze where the body plume rises; breath jets are mixed into that.

## hero1 on fc653c5 flow, first passes (0.7 m box)
- Free field (A): seen-vs-predicted corr C 0.52, L 0.58, R 0.59 (strongest 1%: 0.82-0.85), slopes 0.92-1.03. But 62%
  of the > 3 K voxels sat where **no** camera sees the board (null space), and heat piled on box faces.
- Hull fine-tune from A (C): data almost as well explained (corr 0.52/0.58/0.54, slopes 0.87/1.02/1.03), heat only
  in the >= 2-view region, max ~12 K, but still slabs on the faces -> bigger box (v3).
- Cold-started hull fits die (the field never forms); warm start fixes that.

## Synthetic test #2: the real rig, realistic noise (the test that counts), 09:00 ET
Geometry from calib/cameras.json, plume at the speaker mark breathing towards C (9 K core at the mouth, a few K
in the plume), 2 s, noise L/R 0.02 px, C 0.04 px per native pixel.
- Per 1 mm bin the breath is far below the noise (truth vs measurement correlation 0.03-0.05). A 2 mm, per-frame
  field collapses to empty. A field matched to the SNR works: **3 mm bins, finest cell 6 mm, ~12 time cells/s**,
  8192 rays/camera/step.
- Result (frames with plume): **voxel correlation 0.84** (0.92-0.95 through the main exhale), **RMSE in the plume 0.44 K**
  (0.23-0.27 K mid-exhale), peak under-estimated (2.5 K vs 5.4 K at 6 mm cells), total heat 1.2-1.5x mid-exhale, centroid
  within 1-2 cm in x/y; depth error grows to 8-15 cm late in the window, when the plume leaves the 3-camera region.
- Seen vs predicted: slopes 0.92-0.95, residuals at the noise floor (1.00 sigma).
- Forward model cross-check with your trainer: agree to 0.1% (table above).

## Real hero1 on the OLD 158b89f flow (diagnostic only)
The data was "explained" (seen-vs-predicted corr C 0.58, L 0.55, R 0.40) but with unphysical heat (max 76 K) placed
where fewer than 2 cameras see the board validly. At mid-window only 9% of the 0.7 m box is seen by all 3 cameras,
29% by 2, 21% by 1, 42% by none. The flow there has px-scale values (max |D| 27-48 px in L/R, vs ~0.05 px for breath):
silhouette edges and hands, which the field chased.
Fixes in the trainer (desktop-bos3d): bins with |D| > 0.5 px (and their neighbours) and mostly-masked bins get weight 0;
an optional hull (heat only where >= 2 cameras see the board); a gradient floor so a cold cell can still warm up.

## hero1 on fc653c5 flow: running
hero1 C (yours, sha ok), R and L (mine) are all fc653c5. Prepare ~09:25, then two variants in parallel (one per GPU,
~12 min): A = the settings validated on the real-rig synthetic; B = A + hull. Results ~09:45 ET.
Plan after: the full run per window, one window per GPU (~40 min each): hero1+hero2 ~10:45, hero3+hero4 ~11:30,
hero5 ~12:15 ET, renders included. That leaves ~1.5 h of margin before 14:00.

## Synthetic test #1 (planned layout) results
- Seen vs predicted slope C 1.01, L 0.90, R 0.91 (signs/geometry right); residuals at the noise floor (0.9-1.1 sigma).
- In the plume: RMSE 0.69 K; peaks 3.95 true vs 3.82 K reconstructed (mean over frames). Lessons: (1) the box must
  contain all warm air, or the fit piles heat on the box face; using 0.7 m now, like yours; (2) plain softplus left a
  0.05 K floor (fixed: sharp softplus).

## Next
- Nothing running. Both GPUs free. Open: the remaining takes (user's call on storage/time, see QUESTIONS_for_user).

## What I need from the Mac
- Nothing blocking. I'll report noise_px / valid share / usable count after hero1 L/R.
