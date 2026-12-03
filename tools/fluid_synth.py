"""Realistic synthetic BOS window on the real rig (fluid simulation), and evaluation of a run against its truth.

  python tools/fluid_synth.py make  REAL_PREP OUT_DIR [--scen JSON] [--ns 512] [--noise 1.0] [--seed 0]
  python tools/fluid_synth.py eval  RUN_DIR TRUTH_NPZ
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hotair_lib import bos_fluidsynth as F

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
m = sub.add_parser("make"); m.add_argument("prep"); m.add_argument("out"); m.add_argument("--scen", default="{}")
m.add_argument("--ns", type=int, default=512); m.add_argument("--noise", type=float, default=1.0); m.add_argument("--seed", type=int, default=0)
e = sub.add_parser("eval"); e.add_argument("run"); e.add_argument("truth"); e.add_argument("--out", default=None)
a = ap.parse_args()
if a.cmd == "make":
    F.run(a.prep, a.out, scen=json.loads(a.scen), ns=a.ns, noise_scale=a.noise, seed=a.seed)
else:
    F.evaluate(a.run, a.truth, out_json=a.out)
