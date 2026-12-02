#!/usr/bin/env python3
"""Print-ready BOS (background-oriented schlieren) dot backgrounds, sized for a given camera, lens and distance.

  python make_bos_background.py --name R6II_100mm --pixel-um 9.35 --focal-mm 100 --bg-dist-m 7 --width-m 1.5 --height-m 1.1 --dpi 200
  python make_bos_background.py --name R50_210mm  --pixel-um 5.8  --focal-mm 210 --bg-dist-m 7 --width-m 1.0 --height-m 0.7 --dpi 300

pixel-um: size of one pixel in the footage. 4K video: sensor width / 3840 (R6 II 35.9 mm -> 9.35 um; R50 22.3 mm -> 5.8 um).
bg-dist-m: camera to background. Dots come out ~2.5 image pixels across, ~45% black: the usual BOS sweet spot.
Prints at exact physical size: print at 100% / actual size, never "fit to page".
"""
import argparse
import cv2
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--pixel-um", type=float, required=True)
ap.add_argument("--focal-mm", type=float, required=True)
ap.add_argument("--bg-dist-m", type=float, required=True)
ap.add_argument("--width-m", type=float, required=True)
ap.add_argument("--height-m", type=float, required=True)
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--dot-px", type=float, default=2.5, help="dot diameter in image pixels")
ap.add_argument("--coverage", type=float, default=0.45)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

foot_mm = a.pixel_um / 1000 * a.bg_dist_m * 1000 / a.focal_mm     # mm of background per image pixel
dot_mm = a.dot_px * foot_mm
px_per_mm = a.dpi / 25.4
W, H = int(round(a.width_m * 1000 * px_per_mm)), int(round(a.height_m * 1000 * px_per_mm))
margin = int(round(25 * px_per_mm))                                  # 25 mm label strip at the bottom
img = np.full((H, W), 255, np.uint8)
r = dot_mm * px_per_mm / 2
rng = np.random.default_rng(a.seed)
n = int(-np.log(1 - a.coverage) * W * (H - margin) / (np.pi * r * r))
rad = rng.uniform(0.85, 1.15, n) * r
xs = rng.uniform(-r, W + r, n)
ys = rng.uniform(-r, H - margin + r, n)
SH = 4                                                                # sub-pixel accurate circles
for x, y, rr in zip(xs, ys, rad):
    cv2.circle(img, (int(x * 16), int(y * 16)), int(rr * 16), 0, -1, lineType=cv2.LINE_8, shift=SH)
img[H - margin:, :] = 255
# label strip: name, dot size, intended geometry, and a 100 mm scale bar to check the print
y0 = H - margin
bar = int(round(100 * px_per_mm))
cv2.rectangle(img, (margin, y0 + margin // 3), (margin + bar, y0 + margin // 3 + max(3, margin // 12)), 0, -1)
fs = margin / 90
txt = (f"{a.name} | dots {dot_mm:.2f} mm | {a.focal_mm:.0f} mm lens, background {a.bg_dist_m:g} m from camera | "
       f"print at 100% | bar = 100 mm")
cv2.putText(img, txt, (margin + bar + margin // 2, y0 + int(margin * 0.55)), cv2.FONT_HERSHEY_SIMPLEX, fs, 0, max(1, int(fs * 2)), cv2.LINE_AA)
coverage = 1 - (img[:y0] > 127).mean()
im = Image.fromarray(img).convert("1", dither=Image.Dither.NONE)
im.save(f"BOS_{a.name}.tif", compression="group4", dpi=(a.dpi, a.dpi))
crop = img[:min(y0, int(60 * px_per_mm)), :int(80 * px_per_mm)]                  # 80 x 60 mm detail
Image.fromarray(crop).save(f"BOS_{a.name}_detail_80x60mm.png")
print(f"{a.name}: {W}x{H} px at {a.dpi} dpi = {a.width_m} x {a.height_m} m, dots {dot_mm:.2f} mm "
      f"({foot_mm:.3f} mm per image pixel), {coverage*100:.0f}% black")
