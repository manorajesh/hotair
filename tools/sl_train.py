"""Train the semi-Lagrangian transport model (hotair_lib/bos_sl.py).
  python tools/sl_train.py RUN_DIR --cfg CFG.json      (RUN_DIR/prep.pt must exist)"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hotair_lib import bos_sl
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--cfg", default=None); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
cfg = json.load(open(a.cfg)) if a.cfg else {}
json.dump(cfg, open(os.path.join(a.run, "cfg_train.json"), "w"), indent=1)
bos_sl.train(os.path.join(a.run, "prep.pt"), cfg, a.run, device=a.device)
