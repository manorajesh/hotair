# STATUS: Linux desktop (2x W7900)

Updated 2026-12-03 08:03 ET. Deadline 14:00 ET.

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
- **Flow share (handoff), started 08:00 ET** in tmux `flow` on this machine: hero1 R running (16 processes, commit
  158b89f verified clean, raw clips sha256 vs raw_clips.json: 11/12 ok, L_takes still downloading, ~08:07).
  Order: hero1 R, hero1 L, then hero2-5 L, R. Each file: sanity check (noise_px, valid share, usable == bad_frames.json),
  then `rclone copy` to Box. Only change from the README: `--work /home/bogo/hotair_work/bosflow_work/...` (/tmp is RAM here).
  Log: `/home/bogo/hotair_work/logs/flow_share.log`.
- Synthetic test #2 on the **real rig** (calib/cameras.json, plume at the speaker mark breathing towards C, noise
  L/R 0.02 px, C 0.04 px: peak SNR per pixel L 1.1, C 2.1, R 1.0), 0.7 m box: training, results ~08:35 ET.

## Synthetic test #1 (planned layout) results
- Seen vs predicted slope C 1.01, L 0.90, R 0.91 (signs/geometry right); residuals at the noise floor (0.9-1.1 sigma).
- In the plume: RMSE 0.69 K; peaks 3.95 true vs 3.82 K reconstructed (mean over frames). Lessons: (1) the box must
  contain all warm air, or the fit piles heat on the box face; using 0.7 m now, like yours; (2) plain softplus left a
  0.05 K floor (fixed: sharp softplus).

## Next
1. hero1 3D: fast pass as soon as hero1 C (yours) and L/R (mine) are here (~08:20 ET), then the full run (~45 min).
2. Remaining hero windows' flow, then 3D for hero2 etc.

## What I need from the Mac
- Nothing blocking. I'll report noise_px / valid share / usable count after hero1 L/R.
