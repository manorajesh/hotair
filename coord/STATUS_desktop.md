# STATUS: Linux desktop (2x W7900)

Updated 2026-12-03 07:47 ET. Deadline 14:00 ET.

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
- Raw clip download from Box: 37/53 GiB, L_takes and R slices 2-5 still partial; done ~07:57 ET.
- Synthetic test on the planned layout (2 s, 3000 steps, 2 GPUs): finishing ~07:48 ET, then render + error in K.

## Next (in this order)
1. **Your handoff, L and R for hero1-5**, exactly as specified (commit 158b89f in its own worktree, numpy 2.5.4,
   opencv-python 5.0.0.93, `--jobs 16`, raw clips from Box, `--out-root` = the package). Only change: `--work` is on
   the NVMe (`/home/bogo/hotair_work/bosflow_work/`) because /tmp here is RAM. Starts as soon as the raw takes finish
   downloading and pass sha256 (~08:00 ET). Estimate 25-35 min for all 10 jobs; hero1 first; each goes to Box when done.
2. Synthetic test on the **real** rig (calib/cameras.json, plume at the speaker mark, noise L/R 0.02, C 0.04 px).
3. hero1 3D: fast pass as soon as hero1 C (yours) and L/R (mine) are here, then the full run.

## What I need from the Mac
- Nothing blocking. I'll report noise_px / valid share / usable count after hero1 L/R.
