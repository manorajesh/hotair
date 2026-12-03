#!/usr/bin/env python3
"""Hot Air 3D BOS: capture package -> 4D temperature field.

  python bos3d.py verify    PKG [--only flow/w1]        # sha256 of the package files (manifest.json)
  python bos3d.py describe  PKG                          # cameras, boards, windows, flow arrays
  python bos3d.py check-raw PKG RAW_DIR                  # raw clips against raw_clips.json
  python bos3d.py prepare   PKG WINDOW OUT [--cfg c.json] # bin the flow, place the box   -> OUT/prep.pt
  python bos3d.py train     OUT [--cfg c.json] [--gpus 2] # fit the field                  -> OUT/bos_field.pt
  python bos3d.py render    OUT [--cfg c.json]           # volume, slices, orbit, seen-vs-predicted, residuals
  python bos3d.py synth     OUT                          # synthetic plume package for testing

cfg: a JSON file with any of the keys in hotair_lib.bos_field.DEFAULTS (or {"bos": {...}}).
"""
import argparse
import json
import os
import sys


def load_cfg(path):
    if not path:
        return {}
    c = json.load(open(path))
    return c.get("bos", c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--cfg")
    ap.add_argument("--gpus", type=int)
    ap.add_argument("--only")
    ap.add_argument("--set", action="append", default=[], help="key=json_value overrides, e.g. --set steps=1500")
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    if a.cmd in ("verify", "describe", "check-raw"):
        from hotair_lib.package import Package
        pkg = Package(a.args[0])
        if a.cmd == "verify":
            r = pkg.verify(only=a.only)
            sys.exit(0 if all(v == "ok" for v in r.values()) else 1)
        if a.cmd == "describe":
            pkg.describe()
        if a.cmd == "check-raw":
            r = pkg.check_raw(a.args[1])
            sys.exit(0 if all(v == "ok" for v in r.values()) else 1)
    elif a.cmd == "prepare":
        from hotair_lib.package import Package
        from hotair_lib import bos_field as B
        out = a.args[2]
        os.makedirs(out, exist_ok=True)
        log = _logger(out)
        B.prepare(Package(a.args[0]), a.args[1], cfg, os.path.join(out, "prep.pt"), log=log)
        json.dump(cfg, open(os.path.join(out, "cfg_prepare.json"), "w"), indent=1)
    elif a.cmd == "train":
        from hotair_lib import bos_field as B
        out = a.args[0]
        json.dump(cfg, open(os.path.join(out, "cfg_train.json"), "w"), indent=1)
        B.train(os.path.join(out, "prep.pt"), cfg, out, gpus=a.gpus)
    elif a.cmd == "render":
        from hotair_lib import bos_render as Rd
        Rd.render_all(a.args[0], cfg, log=_logger(a.args[0]))
    elif a.cmd == "synth":
        from hotair_lib import bos_synth as S
        S.make_package(a.args[0], **cfg)
    else:
        ap.print_help()
        sys.exit(1)


def _logger(out):
    f = open(os.path.join(out, "log.txt"), "a")

    def log(m):
        print(m, flush=True)
        f.write(m + "\n")
        f.flush()
    return log


if __name__ == "__main__":
    main()
