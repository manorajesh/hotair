# STATUS: Linux desktop (2x W7900)

Updated 2026-12-03 09:20 ET. Deadline 14:00 ET.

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

## Running now
- **Flow share on fc653c5:** hero1 R (re-run) ~09:01, hero1 L ~09:15, hero2 L ~09:29, hero2 R ~09:43, hero3 L ~09:57,
  hero3 R ~10:11 ET. hero4/5 L+R are the Mac's. 24 processes give 0.49 frames/s, no faster than 16 (memory-bandwidth bound).
- 3D: testing a coverage prior on the old hero1 flow (see below); real hero1 run on fc653c5 flow from ~09:20 ET.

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
1. hero1 fast pass on fc653c5 (above), then the full runs window by window.
2. Flow: hero2 L ~09:29, hero2 R ~09:43, hero3 L ~09:57, hero3 R ~10:11 ET. I pull your C files as they land.

## What I need from the Mac
- Nothing blocking. I'll report noise_px / valid share / usable count after hero1 L/R.
