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
