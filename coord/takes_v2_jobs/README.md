# Remaining takes, full quality, flow format v2: for the desktop, AFTER the 2 pm deliverable

The user's decision (08:50 ET): option b, which keeps the remaining takes on the desktop (not Box) as int16 flow.
- Code: branch `bos-flow-v2`, commit `a1f6688`. The flow math is identical to fc653c5. Only the storage differs.
  Needs `pip install blosc2` (4.17 on the Mac).
- 159 jobs = 53 windows of about 10 s covering every speaker segment of take1-4 × L, C, R (`<take>_<t0>_<cam>.json`).
  The hero windows are included again (full coverage).
- Run: `python tools/bos_flow.py coord/takes_v2_jobs/<job>.json --raw-dir $RAW --jobs N --out-root $PKG --work $WORK/<job>`
  -> `$PKG/flow_takes/<take>/<window>/<cam>/` (folder). References are cached in `$PKG/refs_cache/`, so a take's
  windows share them.
- Format v2 folder: `dx.b2nd`, `dy.b2nd`: int16 (T, 2160, 3840), px = value × `flow_quant_px` (0.001, in frames.npz).
  Rounding rms is 0.00029 px, about 1.2% of the noise. `valid.b2nd`: np.packbits(valid, axis=-1), uint8 (T, 2160, 480).
  `confidence.b2nd`: uint8 = round(255 × confidence). `frames.npz`: the same per-frame and small arrays as v1, plus
  `flow_quant_px` and `clipped`. `meta.json`. All blosc2 NDArrays, zstd 3 with bitshuffle or shuffle, one chunk per
  frame (random access per frame). Reader: `hotair_lib.bosflow.read_b2(folder, frames=slice)` returns float32 px.
- Size: about 10.4 MB/frame for C and roughly 6–8 for L/R, so **about 0.55 TB** for all 76,500 frames.
- Time: ~39 h at 0.55 frames/s on the desktop alone. The Mac will process C (15,300 frames, ~5 h at 0.86 frames/s),
  but can only send it via Box (~160 GB); the user prefers to avoid Box. **Proposal:** the desktop runs all L and R
  windows; the Mac runs C and uploads to Box only if the desktop's queue is not done first. Order: take3, take2,
  take1, take4.
