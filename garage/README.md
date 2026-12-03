# garage/: the Mac side of the 3-camera garage capture (2 Dec 2026)

Scripts and configs that lived in the git-ignored `local/garage/` while the capture was processed on the Mac (3 Dec 2026).
They are kept here so nothing exists only on that machine. Data is not here: the capture package and the Mac's other
outputs are on Box (see `coord/HANDOFF_mac_final.md` on the `coord` branch).

- `config/rig.json`: the bos_rig.py config (cameras, clips folder, outputs). Paths are the Mac's.
- `config/windows.json`: the five hero windows (reference clock). `config/bench_windows.json`: the benchmark window.
- `config/jobs/hero{1-5}_{L,C,R}.json`: the flow jobs (code commit fc653c5), run with `tools/bos_flow.py`.
- `scripts/run/`: how the Mac ran them (5 workers, deliver after each). `run_C4.sh` and `run_LR.sh` are the final ones.
- `scripts/*.py`: one-off diagnostics from calibration and hero selection (`hero.py`, `contact.py` made the contact sheet).
- `scripts/bench/`: storage and speed benchmarks (half-res vs native, lossless checks, profiling).
- `scripts/3d/`: web volumes for mano.raje.sh/hot-air/breath. `pull.sh` copies the desktop's v3 `bos_field.pt` and
  `hull.pt` (read-only), `export_web.py WINDOW 8` samples them (env: RUN_DIR with {W}, SITE, BOS_FIELD, SIL_DIR; cuda/mps/cpu) at 8 mm and 15 fps into uint8 frames, `silhouette.py
  WINDOW` carves the speaker's visual hull from the raw clips (value 255 in the frames). It imports
  `hotair_lib/bos_field.py` from the `desktop-bos3d` branch (the path at the top of export_web.py).
- `website/web_assets.py`: the page's rig.json and sync.json; `website/scan_align.py` + `scan_align.json`: the garage
  scan's placement in the rig view.
- `scripts/coordwatch.sh`, `scripts/jobwatch.sh`: watchers used to coordinate with the desktop.
