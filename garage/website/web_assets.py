"""Web assets for mano.raje.sh/hot-air/breath from the garage capture package (Mac side)."""
import json, os, subprocess, sys
import numpy as np
PKG = "/Users/mano/code/hotair/local/garage/build/hotair_capture_2026-12-02"
RAW = os.path.expanduser("~/Downloads/clips-hot-air-v2")
OUT = os.path.expanduser("~/code/mano.raje.sh/public/hotair/breath")
J = lambda p: json.load(open(os.path.join(PKG, p)))
cams = J("calib/cameras.json")["cameras"]
offs = J("sync/offsets.json")["takes"]
clips = J("raw_clips.json")["clips"]

# --- rig.json: y up, origin at the speaker mark (axes crossing, 6.06 m along C's axis)
O = np.array([0.0, 0.0, 6.06])
F = np.diag([1.0, -1.0, -1.0])                       # C frame (x right, y down, z fwd) -> page (x right, y up, z back)
P = lambda x: (F @ (np.asarray(x) - O)).round(4).tolist()
D = lambda x: (F @ np.asarray(x)).round(5).tolist()
rig = {"cameras": {}, "boards": {}}
for k, c in cams.items():
    R, t = np.array(c["R"]), np.array(c["t"])
    rig["cameras"][k] = dict(pos=P(-R.T @ t), right=D(R.T @ [1, 0, 0]), up=D(-(R.T @ [0, 1, 0])), forward=D(R.T @ [0, 0, 1]),
                             f=c["fx"], w=3840, h=2160, lens=c.get("model", ""))
    bp = c.get("background_plane")
    if bp:
        rig["boards"][k] = dict(center=P(bp["point_world_m"]), normal=D(bp["normal_world"]),
                                size=[1.0, 0.7] if k == "C" else [1.45, 1.05])
box_c, box_s = np.array([0.0, -0.146, 6.065]), [1.0, 1.2, 1.0]
bc = np.array(P(box_c))
rig["box"] = {"min": (bc - np.array(box_s) / 2).round(4).tolist(), "max": (bc + np.array(box_s) / 2).round(4).tolist()}
json.dump(rig, open(f"{OUT}/rig.json", "w"))
print("rig", {k: v["pos"] for k, v in rig["cameras"].items()}, rig["boards"].keys())

# --- sync.json: onset envelopes around take3's clap, already aligned on the reference clock
def file_at(cam, tc):
    fs = [c for c in clips if c["camera"] == cam and c["recording"] == "takes"]
    f = [c for c in fs if c["start_on_camera_timeline_s"] <= tc][-1]
    return os.path.join(RAW, f["filename"]), tc - f["start_on_camera_timeline_s"]
rate, margin, span, start = 100, 3.0, 16.0, 384.0
tracks = {}
for k in "LCR":
    path, ft = file_at(k, start - margin + offs[k]["offset_s"])
    n = int((span + 2 * margin) * 16000)
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ft:.4f}", "-i", path, "-t", f"{span + 2 * margin}", "-vn",
                                      "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout, np.int16).astype(np.float32)[:n]
    hop = 16000 // rate
    e = np.sqrt((a[: len(a) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1
    db = 20 * np.log10(e)
    k50 = np.ones(51) / 51
    env = (db - np.convolve(db, k50, "same")) / 6
    tracks[k] = np.round(env, 2).tolist()
json.dump(dict(rate=rate, margin=margin, span=span, start=start, reference="C",
               offsets={k: round(v["offset_s"], 4) for k, v in offs.items() if k in "LCR"}, tracks=tracks), open(f"{OUT}/sync.json", "w"))
print("sync", {k: len(v) for k, v in tracks.items()})
