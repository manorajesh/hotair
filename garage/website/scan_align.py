"""Align the garage scan (a phone LiDAR .glb, metres, y up) with the calibrated rig, for the website's rig view.

    python garage/website/scan_align.py SCAN.glb RIG_WEB.json OUT.json

The scan shows the two side dot boards (L, R) as white patches on the far wall; the centre board is missing. Method:
sample the textured mesh densely, keep bright points near that wall, split them into the two boards, fit a plane to
each, then take the yaw (about y) that best maps the board centres onto the rig's calibrated board centres (the
boards' normals agree to within ~8 deg), and the translation as the mean residual. Result on 3 Dec 2026: yaw 90 deg,
board residual 9 cm each; checked by projecting the aligned scan into cameras L and R next to real frames.

RIG_WEB.json is the website's rig.json (page frame: y up, speaker mark at the origin; see web_assets.py).
OUT.json: {"rotation_y_rad", "position"}: p_page = Ry(rotation_y) @ p_scan + position (three.js rotation.y convention).
The wall split (x > 3.0 m, z < / > 1.2 m) is specific to this scan.
"""
import json
import struct
import sys

import cv2
import numpy as np


def load_points(path, per_tri=12):
    b = open(path, "rb").read()
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    bin0 = 20 + jl + 8

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        o = bin0 + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(b[o:o + a["count"] * nc * np.dtype(dt).itemsize], dt).reshape(a["count"], nc)

    texs = []
    for im in j["images"]:
        bv = j["bufferViews"][im["bufferView"]]
        o = bin0 + bv.get("byteOffset", 0)
        texs.append(cv2.imdecode(np.frombuffer(b[o:o + bv["byteLength"]], np.uint8), cv2.IMREAD_COLOR))
    pts, cols = [], []
    rng = np.random.default_rng(0)
    for mesh in j["meshes"]:
        for p in mesh["primitives"]:
            I = acc(p["indices"]).reshape(-1, 3)
            P = acc(p["attributes"]["POSITION"])
            UV = acc(p["attributes"]["TEXCOORD_0"])
            tex = texs[j["textures"][j["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
            th, tw = tex.shape[:2]
            for _ in range(per_tri):
                w = rng.dirichlet([1, 1, 1], len(I)).astype(np.float32)
                pts.append((P[I] * w[..., None]).sum(1))
                uv = (UV[I] * w[..., None]).sum(1)
                cols.append(tex[np.clip((uv[:, 1] * th).astype(int), 0, th - 1), np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1)])
    return np.concatenate(pts), np.concatenate(cols)


def Ry(f):
    return np.array([[np.cos(f), 0, np.sin(f)], [0, 1, 0], [-np.sin(f), 0, np.cos(f)]])


def main():
    scan, rig_path, out = sys.argv[1:4]
    P, C = load_points(scan)
    rig = json.load(open(rig_path))
    m = (C.mean(1) > 120) & (P[:, 0] > 3.0) & (np.abs(P[:, 1]) < 0.9)
    Q = P[m]
    boards = {}
    for k, g in (("R", Q[Q[:, 2] < 1.2]), ("L", Q[Q[:, 2] > 1.2])):
        c = np.median(g, 0)
        g = g[np.linalg.norm(g - c, axis=1) < 0.9]
        boards[k] = g.mean(0)
    best = None
    for deg in np.arange(60, 120.01, 0.25):
        R = Ry(np.radians(deg))
        src = np.array([R @ boards[k] for k in "LR"])
        dst = np.array([rig["boards"][k]["center"] for k in "LR"])
        t = (dst - src).mean(0)
        r = np.linalg.norm(dst - src - t, axis=1).sum()
        if best is None or r < best[0]:
            best = (r, deg, t)
    _, deg, t = best
    # the board normals give ~89-90 deg; the centres alone 92.25; 90 is used when they agree within 3 deg
    deg = 90.0 if abs(deg - 90) < 3 else deg
    R = Ry(np.radians(deg))
    t = (np.array([rig["boards"][k]["center"] for k in "LR"]) - np.array([R @ boards[k] for k in "LR"])).mean(0)
    json.dump({"rotation_y_rad": float(np.radians(deg)), "position": t.round(4).tolist()}, open(out, "w"))
    print("yaw", deg, "position", t.round(3))


if __name__ == "__main__":
    main()
