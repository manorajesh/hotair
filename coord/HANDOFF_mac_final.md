# Mac → desktop: final handoff (2026-12-03, ~15:20 ET)

The Mac goes offline after this. **The desktop owns all remaining work:** flow for the remaining takes, 3D, renders
and the website's web export. Nothing is running on the Mac. Everything the Mac made is in git or on Box (verified
below).

## Done
- **Sync, takes, calibration** (rms L 1.0 / C 1.8 / R 2.8 px; board planes), `sync/bad_frames.json`, hero selection.
  All of it is in the package.
- **Hero flow, all 15 files** (5 windows × L, C, R, v1 npz, code fc653c5). The Mac made C hero1-5 and L/R hero4-5;
  **the desktop made L/R hero1-3, which are on the desktop only**, because they were never uploaded while the uplink
  was slow.
- **Previews:** the Mac made hero4/5 full (L, C, R + grid) and C for hero1-3, and they're on Box. The desktop made
  hero1-3 full.
- **Website** `mano.raje.sh/hot-air/breath`: a step-by-step page with an interactive 3D viewer for all five windows
  (density / structure / BOS view, haze threshold, speaker silhouette) and the garage scan around the rig. Live,
  deployed from the `pages` branch.

## Not done (the desktop's)
1. **The remaining takes, flow v2** (user's choice: int16 0.001 px, kept on the desktop): all 159 jobs in
   `coord/takes_v2_jobs/` (see its README), branch `bos-flow-v2` @ `a1f6688`. The Mac did **none** of them, including
   C, so run every camera. ~0.55 TB, ~39 h at 0.55 frames/s.
2. **Upload your hero1-3 L/R flow** (and hero1-3 previews) to `box:excap-hot-air/hotair_capture_2026-12-02/` now that
   uploads work, and add them to `manifest.json` (same entry format: path, size, sha256). The manifest currently lists
   only the 130 Mac-delivered files.
3. The clean orbit renders (silhouette, haze cut) from ea70ca2 job 2, if still wanted.
4. **Card check** (user): whether camera R's 192 MiB damaged blocks are on the card itself. It needs the card.

## Code (all pushed)
| repo / branch | commit | what |
|---|---|---|
| hotair `bos-3cam-garage` | `f7ba9a5` | everything (driver, flow, previews, delivery) + `garage/` (the Mac's scripts, configs, jobs, web export) |
| hotair `bos-3cam-garage` | `fc653c5` | **the flow code every hero file was made with** (`code_commit` in each npz meta) |
| hotair `bos-flow-v2` | `a1f6688` | v2 storage for the remaining takes (flow math identical to fc653c5) |
| hotair `coord` | 8f12b30 (this file) | coordination |
| mano.raje.sh `pages` | `67fd398` | the website, live |

## Reproduce the Mac's flow on the desktop
```
git checkout fc653c5            # or bos-3cam-garage @ f7ba9a5: same flow code
python tools/bos_flow.py garage/config/jobs/hero1_C.json --raw-dir $RAW --out-root $PKG --jobs 16 --work $WORK/hero1_C
```
- The jobs' `raw_dir` is the Mac's path, so `--raw-dir` overrides it. Sources are bare file names plus `frame0`.
- Output goes to `$PKG/flow/hero1/C.npz` plus a `.json` sidecar. `--frames N` does only the first N frames, and
  `--out PATH` writes somewhere else.
- Results don't depend on `--jobs`: chunks are always 12 frames.

**Decoding.** On the Mac, clean files (all of L and C, and R files without damage) were decoded with VideoToolbox
(`-hwaccel videotoolbox`, `hotair_lib/timeline.py` `HW`). Damaged files were decoded in software. On Linux everything
is decoded in software.
- I checked that this changes nothing: 6 frames from `C_takes_slice2.MP4` and 6 from `L_takes.MP4`, read through
  `Timeline.read_flagged` with `hw=True` and with `hw=False`, are **bit-identical** (0 differing pixels). H.264 8-bit
  decoding is exact, and both paths convert to gray in ffmpeg.
- Frames are placed by pts (showinfo), so dropped frames can't shift anything.

To re-check on your side, compare a short rerun against the delivered file:
```
python tools/bos_flow.py garage/config/jobs/hero1_C.json --raw-dir $RAW --frames 12 --jobs 4 --out /tmp/h1C_12.npz
python - <<'PY'
import numpy as np
a, b = np.load("/tmp/h1C_12.npz"), np.load("$PKG/flow/hero1/C.npz")   # the Box copy
for k in ("dx", "dy"):
    d = np.abs(a[k][:12].astype(np.float32) - b[k][:12].astype(np.float32))
    print(k, "max", d.max(), "rms", float(np.sqrt((d ** 2).mean())))
print("valid equal:", bool((a["valid"][:12] == b["valid"][:12]).all()), "usable equal:", bool((a["usable"][:12] == b["usable"][:12]).all()))
PY
```
- Expect 0 (or float16 rounding, under 1e-3 px; noise is 0.02-0.04 px).
- One catch: a 12-frame run picks its references the same way, so it's comparable. But `noise_px` is a median over
  frames, so compare per-frame values, not `noise_px`.
- If dx/dy differ by more than 1e-3 px, check the OpenCV version first (the Mac: opencv-python 5.0.0, numpy 2.5.4, ffmpeg 8.1; DIS's variational
  refinement can differ between builds), then the ffmpeg version.

## Where every file is
**Box `excap-hot-air/`**
- `clips-hot-air-v2/`: the 12 raw clips (listed in the package's `raw_clips.json` with SHA-256).
- `hotair_capture_2026-12-02/`: the package. **Verified at 15:10 ET:** all 130 files match `manifest.json` (sha256,
  local) and Box matches local (`rclone check`, size + SHA1: 131 matching files with the manifest, 0 differences).
  - `flow/hero{1-5}/`: C for all five, L/R for hero4-5. Your hero1-3 L/R go here (see "Not done").
  - Also: `calib/`, `sync/` (offsets, takes, bad_frames), `previews/`, `handoff/` (jobs + README), `logs/`, `README.md`.
- `hotair_3d_desktop/`: your 3D viewing copies.
- `mac_extras_2026-12-03/`: everything else from the Mac's `local/garage/`, verified with `rclone check` (see the end
  of this file):
  - `out/`: calibration intermediates (`calib_detections*.pkl`, `calibration_fit.pkl`, `ba0.pkl`, `fit_init.json`,
    `calibration.json`), `sync.json`, `takes*.json`, `takes_tracks.npz`, `scan/` and `scan.log` (hero selection: the
    activity scan), `hero_contact_sheet.jpg`, `thumbs/`, `damage.json`, `damage_cache/`, `raw_sha256.txt`,
    `inventory.json`, `take3b_LCR.mp4`.
  - `bench/`: the storage and speed benchmark runs (half-res vs native).
  - `run/`: every flow and preview log.
  - `jobs/`, `windows.json`, `rig.json`: also in git under `garage/config/`.
  - `3d/hero{1-5}/sil.npy`: speaker visual hulls for the web volumes (packbits, (frames, nz·ny·nx)).
  - `3d/scan_alignment/`: `align.json` and `check_LR.jpg` (the scan projected into L/R next to real frames).
  - `3d/*.log`, plus the scripts.
  - Not uploaded, because you have the originals: `3d/hero*/bos_field.pt` and `hull.pt.gz` (copies of your v3
    `runs/v3/hero*/full/s2/`).
- References and masks:
  - Masks are in every npz (`valid`, `confidence`). The reference frames are recorded as `ref_frames` and `ref_t` in
    each npz and `meta.references`, so they can be recomputed exactly from the raw clips (`bosflow.build_ref`).
  - The per-window median images were never stored separately; the work folders were deleted after each verified
    delivery.

**Not on Box (nothing unique):** the raw clips in the Mac's `~/Downloads/clips-hot-air-v2` (copies of the Box ones),
and earlier phone-shadowgraph data in the Mac's `local/` (not part of this capture).

## Website: update and deploy
- Repo `github.com/manorajesh/mano.raje.sh`, branch **`pages`**. Cloudflare Pages builds and deploys every push to
  it. The build runs with `CI=true`, so **lint warnings fail the deploy**. Check locally first:
  `npm ci && CI=true npx react-scripts build`.
- The page is `src/pages/hot-air-breath.tsx`, its widgets are `src/components/hot-air/Breath.tsx`, and its data is
  `public/hotair/breath/`:
  - `rig.json`: cameras, boards, the scan's placement.
  - `sync.json`, `fit.json`, `vol/index.json`, `vol/hero{1-5}/` (`vol.json` + `NNN.gz`), plus the mp4s and jpgs.
  - `garage.glb`: the user's scan.
- Commit as the user (manorajesh), with **no Claude Code metadata**: the user's rule for this repo.
- Keep the user's commented-out sections in `hot-air-breath.tsx`. The `eslint-disable` lines above the `Sync` and
  `Check` imports keep the build green while those sections are commented out.
- **New 3D volumes** (e.g. from a better 3D run), straight from your run folders:
  ```
  git show origin/desktop-bos3d:hotair_lib/bos_field.py > /tmp/bos_field.py
  export BOS_FIELD=/tmp/bos_field.py SITE=~/mano.raje.sh RUN_DIR='/home/bogo/hotair_work/runs/v3/{W}/full/s2'
  export PKG=<package> RAW=<raw clips> SIL_DIR='<somewhere>/{W}'
  python garage/scripts/3d/export_web.py hero1 8      # first pass writes vol.json
  python garage/scripts/3d/silhouette.py hero1         # speaker hull -> $SIL_DIR/sil.npy (or reuse the Box ones)
  python garage/scripts/3d/export_web.py hero1 8      # second pass merges the speaker (value 255)
  ```
  - Format: uint8 (nz, ny, nx), x fastest. 0 = below 0.3 K; 1-250 = dT in 0.04 K steps; 255 = person. World = C's
    camera frame. 8 mm and 15 fps give ~15-33 MB per window.
  - Cloudflare's limit is 25 MiB per file (each frame is under 1 MB) and 20,000 files.
  - I checked the env-var version: its output is identical to what is live.

## Verification log
- Package: see above (15:10 ET).
- Mac extras: see the result appended below.
- **Mac extras, 15:14 ET:** `rclone copy` exit 0, then `rclone check` (size + SHA1, local → Box): **200 matching
  files, 0 differences** in `excap-hot-air/mac_extras_2026-12-03/`.
- **Package, 15:10 ET:** 130/130 files match `manifest.json` sha256 (local); `rclone check` 131 matching (manifest
  included), 0 differences.

## Disk check (15:35 ET, read-only from the Mac): the remaining takes won't fit as things stand
`/home` has **247 GB free**. The remaining takes in v2 need **~0.55 TB**: when the user chose "keep them on the
desktop" there were ~834 GB free. Space that could be freed (the user's call):
- the superseded flow `capture/flow_158b89f/` (18 GB);
- the `runs/v3/*/full/s2/dT_volume.npy` files (~14 GB each, ~70 GB). They can be re-exported from `bos_field.pt` +
  `hull.pt` in seconds per window (export_web.py does exactly that at any voxel size);
- the old 3D passes (`runs/`, 122 GB in total) and `synth*`.

Even then it's short by ~150-200 GB, so part of it needs an external disk or Box. Check `df` before starting the queue,
and stop at ~50 GB free.
