"""Max-quality BOS flow for one camera over one window, from a job file.

    python tools/bos_flow.py JOB.json [--jobs 10] [--work DIR] [--frames N]

The job file (written by `bos_rig.py jobs`, or by hand; see handoff/README.md) names the source files
(original clips or stream-copied cuts, each with the camera-timeline index of its frame 0), the sync
offset, the window and the two reference stretches on the reference clock, the parameters and the output
path. Output: <out>.npz (see the package README for the format) and <out>.json (metadata).
--frames N processes only the first N frames of the window (benchmark).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hotair_lib import bosflow  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--work", default=None, help="scratch folder (default: ./work/<window>_<camera>)")
    ap.add_argument("--out-root", default=".", help="package root; output goes to <out-root>/flow/<window>/<camera>.npz")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--out", default=None, help="override the output path")
    ap.add_argument("--raw-dir", default=None, help="folder with the raw clips (job sources are bare file names)")
    ap.add_argument("--native-dump", default=None, help="comma-separated window frame numbers to also dump at native res")
    a = ap.parse_args()
    job = json.load(open(a.job))
    base = os.path.dirname(os.path.abspath(a.job))
    if a.raw_dir:
        job["raw_dir"] = os.path.abspath(a.raw_dir)
    if job.get("refs_cache_dir") and not os.path.isabs(job["refs_cache_dir"]):   # relative to --out-root
        job["refs_cache_dir"] = os.path.normpath(os.path.join(os.path.abspath(a.out_root), job["refs_cache_dir"]))
    if not os.path.isabs(job["out"]):                # flow/<window>/<camera>.npz under --out-root
        job["out"] = os.path.normpath(os.path.join(os.path.abspath(a.out_root), job["out"]))
    if a.out:
        job["out"] = os.path.abspath(a.out)
    if a.frames:
        fps = job["fps"]
        job["window"] = dict(job["window"], t1_s=job["window"]["t0_s"] + (a.frames - 0.5) / fps)
    if a.native_dump:
        job["params"]["native_dump"] = [int(x) for x in a.native_dump.split(",")]
    work = a.work or os.path.abspath(os.path.join("work", f"{job['window']['name']}_{job['camera']}"))
    t0 = time.time()
    bosflow.process(job, work, jobs=a.jobs, log=lambda m: print(m, flush=True))
    print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
