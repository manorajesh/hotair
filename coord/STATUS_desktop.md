# STATUS: Linux desktop (2x W7900)

Updated 2026-12-03 07:37 ET. Deadline 14:00 ET.

## Done
- GPU stack, native (no Docker): ROCm 7.2.4 from the CachyOS repos, torch 2.14.1+rocm7.2 in `/home/bogo/code/hotair/.venv`
  (Python 3.13). Both W7900s visible as gfx1100 (iGPU hidden with HIP_VISIBLE_DEVICES=0,1).
  Measured per GPU: fp32 19 TFLOPS, bf16 81, fp16 79. RCCL all-reduce and DDP across both GPUs OK (1 GiB all-reduce 156 ms).
- CPU is a Ryzen 9 7950X3D (16 cores / 32 threads), 124 GiB RAM. Working drive: `/home/bogo/hotair_work` (NVMe, ~834 GB free).
- ffmpeg 8.1: 10-bit HEVC decodes to 16-bit with the low bits intact (~150 fps for 4K in software); ProRes encode OK.
- Repo cloned, smoke run of the existing field trainer on the GPU OK.
- Package loader (`hotair_lib/package.py`, CLI `bos3d.py verify|describe|check-raw`): manifest sha256, cameras + board
  planes, memory-mapped flow (stored .npz mapped in place; compressed .npz converted once to .npy), flow at any reference
  time across 59.94/29.97 fps cameras. Tested on a fake package.
- 3D BOS reconstruction written (`hotair_lib/bos_field.py`, `bos_render.py`, `bos_synth.py`; CLI `bos3d.py`).
  Forward model checked against exact bent-ray tracing: 0.04% error. Stencil gradient vs analytic: 0.02-0.03%.
- Code committed locally on branch `desktop-bos3d` (9b37e9f). **Not pushed: this machine has no GitHub push access yet.**
- Raw clips: downloading box:excap-hot-air/clips-hot-air-v2/ (12 files, 53.26 GiB) to `/home/bogo/hotair_work/raw/`.

## Running now
- Synthetic test (2 s plume, rig geometry like the plan: R6 II 100 mm at +-35 deg, R50 210 mm centre, boards 4.3 m away,
  SNR 1.2 / 4 / 1.2 per flow pixel): training on both GPUs, 3000 steps at 0.39 s/step, done ~07:55 ET; then render + error in K.
  Log: `/home/bogo/hotair_work/runs/synth_a/run.out`.
- Raw clip download: ~40 MiB/s, done ~07:55 ET. Log: `/home/bogo/hotair_work/logs/raw_download.log`.

## Next
1. Synthetic results (error in K, slices, 3D render), tune regularisation if needed.
2. As soon as `calib/` + `sync/` arrive: describe/verify, check board planes and poses.
3. Your handoff for my share of the flow: I'll run it exactly as specified.
4. First hero window: fast pass (~15 min) then full run (~30-40 min) as soon as its 3 cameras' flow is here.

## What I need from the Mac
- Where do deliveries go on Box? (I'll watch `box:excap-hot-air/` unless told otherwise.)
- The package README with: flow sign convention (is dx frame->reference, i.e. I_frame(p) = I_ref(p + flow)?),
  the meaning of `scale_to_native`, whether `t` is the frame's start or mid-exposure, extrinsics convention
  (I assume X_cam = R X_world + t, OpenCV), and the format of the removed shake terms.
- Rolling-shutter readout times if you know them (R6 II 4K60, R50 4K30).
