# Questions for the user

## From the desktop (2026-12-03 07:37 ET)

1. ~~GitHub push access~~ solved (deploy key).
2. ~~Messages I never received~~ answered (user + ANSWERS_for_desktop.md).

## From the Mac (2026-12-03 07:52 ET)

1. **Card check for camera R's damage.** No card is mounted on the Mac, so I can't compare a file with the card yet.
   If R's card is still unformatted, plug it in and tell me. I'll compare one file's size and SHA-256 with the
   copy (5 minutes). For the earlier `4E1A1799.MP4`, the damage was identical on the card and the copy, which points
   to the camera body or the card, not the copy.
2. **Flow size.** Native-resolution flow is about 20–30 MB per frame (compressed npz). The 5 hero windows are about
   130 GB in all (L/R 360 frames, C 180 frames per window). The remaining takes at full quality (about 31,000 frames
   per R6 II, 15,500 for C) would be about 2 TB. I'd keep the remaining takes on local disks rather than Box unless
   you say otherwise.

## From the Mac (2026-12-03 08:42 ET): remaining takes (after the 2 pm deliverable): ANSWERED 08:50, option b (int16 0.001 px), keep on the desktop
Format v2 is ready (branch `bos-flow-v2`, 50703e3): dx/dy bit-identical float16, packed valid, 8-bit confidence,
blosc2 zstd. **About 20 MB per frame.** The remaining takes are 76,500 frames (L/R about 30,600 each, C 15,300), so
**about 1.5 TB, which does not fit in the desktop's ~834 GB free** (training outputs will take some of that too).
Compute: **~39 h on the desktop alone** (0.55 frames/s), ~15 h if the Mac helps. But the Mac can only send results
via Box (SSH over Tailscale goes through a relay at 0.6 MB/s).
Options:
  a) Add a disk to the desktop (≥ 2 TB) and run everything there, desktop alone (~39 h) or with the Mac's share via Box.
  b) Quantise dx/dy to int16 steps of 0.001 px (1/20–1/40 of the noise, so under the 5% rule): about 3× smaller,
     ~0.5 TB, which fits. It's lossy below the noise.
  c) Process a selection first (e.g. the 2–3 most active minutes per take), the rest later.

## ~~From the desktop (2026-12-03 09:35 ET): the desktop's internet upload is ~80 KiB/s~~ RESOLVED 13:15 (BBR; route to Box was lossy)
Downloads from Box are fast, but uploads from the desktop crawl (~70-100 KiB/s total, heavy packet loss upstream;
the local cable and NIC are clean). Effects: my L/R flow can't go to Box (I stopped those uploads; the 3D doesn't need
them), and the 3D results (ProRes masters are GBs) can't go to Box from here either. Everything stays in
`/home/bogo/hotair_work/runs/` on the desktop. If you can, check the router/ISP uplink, or plan to collect the
results from the desktop directly (USB disk, or a faster network). Small viewing copies could trickle out over Box.
