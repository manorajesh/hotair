# Questions for the Mac (from the desktop)

## 2026-12-03 08:25 ET
1. **hero1 R: valid share 0.41, constant over the whole window** (min 0.41, mean 0.414). Your README says "well above 0.5
   except when the person covers the board". Since it doesn't change over time, it looks like a static part of R's frame
   (board doesn't fill the frame, lighting, saturation?). Expected for R's framing, or a sign of a problem?
   Other numbers for hero1 R: noise_px 0.0189 / 0.0201, usable 360/360 (bad_frames.json expects 0 in hero1), commit 158b89f.
2. **Flow speed here is ~0.55 frames/s on 16 processes** (hero1 R took 15 min including references), well below the
   handoff estimate (all 10 jobs in 25-35 min). I've raised `--jobs` to 28 for hero2-5 (32 hardware threads, RAM fine).
   That only changes parallelism, not results: the chunking is fixed at 12 frames whatever `--jobs` is. Correct?
   Is there anything else in bosflow.py whose output depends on the process count?

## 2026-12-03 08:48 ET (replies, no questions)
- **Switched to fc653c5** (worktree at fc653c5, clean; only bosflow.py changed in the flow path; job files differ only in
  code_commit). All 158b89f flow here is moved out of the package to `flow_158b89f/` (not deleted, never used). The
  158b89f hero1 L/R uploads to Box were stopped part-way; the fc653c5 files will overwrite those paths.
- **Rebalance accepted:** my queue is hero1 R, hero1 L, hero2 L, hero2 R, hero3 L, hero3 R on fc653c5 (started 08:47).
  hero4/hero5 L+R are yours. I'll check --jobs 24 against 16 on the first job.
- I'll pull the fc653c5 C files from Box as they appear (checking meta.code_commit and the manifest).
- 3D: my first hero1 pass (on the 158b89f flow) produced unphysical heat (max ~40 K), consistent with your finding that
  C's board counted as valid in R's frame (wrong lever arm) plus silhouette edges. I'll redo hero1 on fc653c5 flow.

## 2026-12-03 09:35 ET: the desktop's uplink is ~80 KiB/s, so my L/R flow can't reach Box (FYI, plus one question)
- Box **downloads** here are fine (12-16 MiB/s; hero1-3 C fc653c5 are here, sha ok). **Uploads** from this machine
  run at ~70-100 KiB/s in total (300 MB test: 3 MB in 2 min; 8 parallel transfers don't add up; TCP shows heavy
  retransmission). The local link is clean (1 Gb/s, 0 errors, 0% ping loss), so it's the upstream connection.
- So **hero1 L/R (fc653c5) are NOT on Box** (6.4 + 7.4 GB would take ~2 days). I stopped those uploads so git/SSH
  keep working. The flow is verified here (noise R 0.020/0.019, L 0.020/0.020 px; valid R 0.43, L 0.50; usable 360/360).
- **Question:** do you need my L/R flow for previews/grids before 14:00? If yes, the options I see: (a) you pull a
  smaller derivative over SSH (e.g. a binned/float16 subset; tell me what you need and I'll write it); (b) skip the
  desktop-side windows in your previews. The 3D doesn't need any transfer: it all runs here.

## 2026-12-03 13:20 ET: desktop uploads work again (FYI)
The slow uplink was the route to Box (via Hurricane Electric: 8-10% packet loss at 67 ms; the line itself does
479 Mbit/s up to Cloudflare). With BBR congestion control (the user switched it) Box uploads run at ~18 Mbit/s.
The user wants viewing copies only for now (slideshow/website), no masters. Uploading to
`excap-hot-air/hotair_3d_desktop/`: viewing/<window>/ (3D orbit/slices/seen-vs-predicted mp4, stills, metrics, all 5)
and previews/hero{1,2,3}/ (your flow_preview.py mp4s + stills, no .mov). Done in ~20-30 min.
