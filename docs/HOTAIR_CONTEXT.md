# Hot Air: full context from the planning chat

This is a summary of the planning conversation (in the Claude app) that designed the setup, tested the method and wrote your prompts. Read it once for the background and the reasons behind decisions. Your prompts and the coord/ files take priority for what to do now.

## The project
- CMU Experimental Capture (Golan Levin & Nica Ross). "Hot Air": capture the warm air of speech and breath, and explore emotion through it (whisper, laugh, gasp, "I love you", outburst, two people arguing).
- Deliverables: a 2D series (videos and stills of the air), a live single-camera installation, and a 3D/4D archive.
- Today's capture is the final one: max quality, 2pm ET deadline for the first 3D results.

## What was tried, and what we learned
1. BOS with a Canon 5D Mk II, 50 mm, speckle on a whiteboard: failed for breath. The shift was under 0.1 px, below compression noise. Lesson: shift on the sensor ∝ f · ε · Z_D/(Z_A+Z_D), so long lenses and a background well behind the air matter.
2. Retroreflective shadowgraph (Edgerton style, phone flash next to the lens, iPhone XS): works for a lighter flame, breath at the noise floor. A 3-phone flame test gave a 4D "shape field" (K-Planes, soft space carving); that's what the repo's field.py does (shadowgram, Laplacian model).
3. Thermal cameras: affordable LWIR can't see breath in open air (CO₂ is visible only at mid-wave, 4.3 µm, which is expensive).
4. Research check: BOS is the right method for speech at room temperature with long lenses and big printed backgrounds; mirror schlieren is more sensitive but needs a large mirror and is hard to set up in a day.
5. Single-camera BOS tests with the new gear:
   - R50 + 210 mm with the fine dot board: speech visible at about 4x the noise. The method works.
   - R6 II + 100 mm at about 5.5 m: at the noise floor. Lesson: the R6 II views will be weakest; temporal averaging and careful shake removal matter most for them.

## The background prints (Epson SureColor P9000)
- Made by make_bos_background.py: random dots, 1-bit TIFF at an exact dpi, with a label strip and a 100 mm scale bar.
- Dots sized to be about 2-5 px on the sensor: R6 II boards (A and B) 1.64 mm dots at 200 dpi, 1.5 x 1.1 m; R50 board 0.48 mm dots at 300 dpi, 1.0 x 0.7 m. Printed at 100% (the print dialog was fighting the scale; small scale errors don't matter, because the reference frame comes from the print itself, not the file).

## The rig (today)
- Crossing layout, each camera with its own board on an easel. From the Mac's calibration: speaker mark 6.1 m from C, 2.7 m from L, 3.1 m from R; boards about 1.2 m behind the speaker; views 48-57° apart (L to R 105°).
- Lights from the side of the boards, so no shadows of the speaker fall on them.
- Settings advised: R50 ISO 1600, f/5.6; R6 IIs exposure raised (they were underexposed). R6 IIs recorded at 59.94, the R50 at 29.97 (we suggested all at 29.97; check what was actually used).
- The centre R50 was moved back rather than zoomed out (to stay at 210 mm).
- Calibration: one clip per camera with a ChArUco board on a MacBook screen: 8 x 5, DICT_5X5_100, 28.36 mm squares (measured on the screen), markers 0.75 x square. Takes: one long clip per camera, takes separated by claps.
- Room: a cool space (a 5 °C garage and a classroom were discussed; colder means a stronger signal).

## The BOS method that worked (bos_single.py)
Per frame:
1. Brightness-normalise to the reference.
2. DIS optical flow against an empty-scene reference.
3. Remove shake: whole-frame drift, then row medians and column medians (a rolling shutter turns vibration into bands).
4. Mask on BLURRED images (a per-pixel test fails on dot patterns: dark dots look like "not background"). Keep lit, textured background; drop the person with a margin, plus anything near saturation; erode the edges.
5. Average a few frames for display.
- The reference is built from frames sampled across an empty stretch (median). Using every frame of 4K ran out of memory; for the final, use about 120.
- Auto gain for display is about 6x the median noise.
- Multi-piece input: read split files one after another as one timeline. Concatenating them with ffmpeg corrupted frames at the joins.
- ffmpeg on Canon files: use -map 0:v -map 0:a (the timecode data stream breaks -map 0).

## The multi-camera pipeline (repo)
- Sync: audio cross-correlation of envelopes, coarse (200 Hz) then fine (2 kHz).
- Calibration: frame-exact matching, still frames only, outlier pruning, chaining by breadth-first search; placing a camera from shared features if the board fails. With long lenses, fix the focal length from lens and sensor (the board can't resolve it).
- The 3D BOS forward model (new): a ray bends by ε = ∫∇⊥n ds; the background point moves by about Z_D·ε; warm air has lower n (Δn ≈ −(n−1)·ΔT/T, n−1 ≈ 2.7e-4). See NeDF (arXiv 2409.19971).

## Machines
- MacBook M4 Pro: 2D processing (sync, calibration, BOS flow, videos). Uses VideoToolbox decoding; check it keeps 10-bit.
- Linux desktop (CachyOS, headless over SSH): 2x Radeon Pro W7900 48 GB, Ryzen 9 7950X3D 16-core, 128 GB RAM, ROCm 7.2 + PyTorch. The 3D training, and part of the BOS flow.
- Transfer: CMU Box via rclone (copy, never sync). A Tailscale direct connection isn't possible (Hotwire carrier NAT), but SSH over Tailscale works fine for commands and small files.
- Other machines available but not used: an RTX 8000 desktop and an RTX PRO 5000 laptop.

## Decisions already made today (don't reopen them without a reason)
- Hero windows first: 3-5 varied windows of about 5-10 s, chosen by agreement across all 3 cameras in front of the face (not by the strongest signal, which hands win). The remaining takes later, at the same quality.
- Quality is never lowered to fit the deadline; the scope shrinks instead.
- The desktop owns the 3D trainer; the Mac's trainer is a cross-check reference.
- Camera R has a damaged block about every 7 s: those frames are flagged and get zero weight, never interpolated.
- The raw clips stay untouched on Box; the package lists them in raw_clips.json.

## Known-weak spots to watch
- The R6 II views (100 mm) are much less sensitive than the R50 (210 mm). Weight by measured noise.
- The flow sign convention and units (native vs processing pixels): confirm with the first fast training pass.
- The centre camera is far (6.1 m), so its geometric factor Z_D/(Z_A+Z_D) is small (about 0.16 vs about 0.3 for L and R), but its 210 mm lens makes up for it.
