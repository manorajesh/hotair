"""Brochure image: one moment (hero3, t = 331.58 s) four ways, 6000 x 3000 (2:1).

  [ 1 capture  ][ 3 recon  ][ 4 detail ]
  [ 2 measured ][          ][          ]

Inputs in DIR (made beforehand):
  L_raw_f18817.png  camera L's raw 4K frame (L_takes.MP4 frame 18817 = t 331.58 on the reference clock)
  L_bos_f64.png     the same frame from runs/present/video2d/hero3/hero3_L_full.mp4 (frame 64)
  p3_mono.png       v3 reconstruction, 1800x3000:  hifi_render.py hero3 mono DIR/p3 --keep_m 0.3 --ns 800 VIEW
  p4_mono.png       simulated detail (hero3, fitted velocity; detail_sim.py --box -0.21 0.23 -0.38 0.27 5.565 6.075
                    --t0 330.6 --t1 331.75 --vel runs/sl_real/hero3), 1800x3000:
                    hifi_render.py hero3 mono DIR/p4 --vol_dir DIR/sim_vel --lo 0.8 --hi 4 --gain 3 --keep_m 0.3 --ns 900 VIEW
  VIEW = --az 250 --el 12 --size 1800 3000 --vfov 40 --dy -0.11 --dz 0.0 --dr -0.03 --t0 331.58 --t1 331.6 --max_frames 1
Camera panels: 2400x1500 crops at native 4K pixels (x 900..3300, y 400..1900; no scaling).

usage: brochure_composite.py DIR   -> DIR/hotair_brochure_2to1.jpg (captions) and DIR/hotair_brochure_2to1_notext.jpg
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = sys.argv[1]
W, H = 6000, 3000
LW, PW = 2400, 1800                      # camera column width, 3D panel width
X0, Y0 = 900, 400                        # camera crop origin (native px)
FONT = "/usr/share/fonts/noto/NotoSans-%s.ttf"

raw = Image.open(f"{D}/L_raw_f18817.png").convert("RGB").crop((X0, Y0, X0 + LW, Y0 + 1500))
bos = Image.open(f"{D}/L_bos_f64.png").convert("RGB").crop((X0, Y0, X0 + LW, Y0 + 1500))
p3 = Image.open(f"{D}/p3_mono.png").convert("RGB"); p4 = Image.open(f"{D}/p4_mono.png").convert("RGB")
assert p3.size == (PW, H) and p4.size == (PW, H), (p3.size, p4.size)

canvas = Image.new("RGB", (W, H), (0, 0, 0))
canvas.paste(raw, (0, 0)); canvas.paste(bos, (0, 1500))
canvas.paste(p3, (LW, 0)); canvas.paste(p4, (LW + PW, 0))
d = ImageDraw.Draw(canvas)
g = 6                                    # separators: thin dark-grey gutters
sep = (28, 28, 30)
d.rectangle([0, 1500 - g // 2, LW, 1500 + g // 2], fill=sep)
d.rectangle([LW - g // 2, 0, LW + g // 2, H], fill=sep)
d.rectangle([LW + PW - g // 2, 0, LW + PW + g // 2, H], fill=sep)
plain = canvas.copy()

num = ImageFont.truetype(FONT % "Medium", 64); head = ImageFont.truetype(FONT % "Medium", 52)
body = ImageFont.truetype(FONT % "Regular", 44)
caps = [  # (x, y of the panel's bottom-left), number, heading, line
    ((0, 1500), "1", "CAPTURE", "Camera view: the speaker against a speckle board. The breath is invisible."),
    ((0, 1500 + 70), "2", "MEASURED", "Schlieren: warm breath bends light, shifting the board's pattern (2D)."),
    ((LW, 3000), "3", "RECONSTRUCTED", "The breath in 3D, from three synchronized cameras."),
    ((LW + PW, 3000), "4", "FINE DETAIL", "Simulated turbulence inside the reconstructed shape."),
]
for (px, py), n, h, line in caps:
    maxw = (LW if px == 0 else PW) - 140
    words, lines, cur = line.split(), [], ""
    for w_ in words:                     # wrap the line to the panel width
        t = (cur + " " + w_).strip()
        if d.textlength(t, font=body) > maxw and cur:
            lines.append(cur); cur = w_
        else:
            cur = t
    lines.append(cur)
    top = (px == 0 and py == 1570)          # panel 2: caption in its empty top-left corner
    x = px + 70; y = py if top else py - 70 - 56 * len(lines) - 66
    if px == 0 and py == 1500:           # panel 1 is bright: a soft dark band behind the text
        bh = 380; band = Image.new("L", (LW, bh), 0); bd = ImageDraw.Draw(band)
        for k in range(bh):
            bd.line([(0, k), (LW, k)], fill=int(238 * min(1, (k / (0.55 * bh))) ** 1.5))
        canvas.paste(Image.new("RGB", (LW, bh), (0, 0, 0)), (0, py - bh), band)
        d = ImageDraw.Draw(canvas)
    d.text((x, y - 6), n, font=num, fill=(120, 190, 235))
    d.text((x + 72, y + 6), h, font=head, fill=(235, 235, 235))
    for k, ln in enumerate(lines):
        d.text((x, y + 80 + 56 * k), ln, font=body, fill=(185, 185, 190))

for im, name in ((canvas, "hotair_brochure_2to1.jpg"), (plain, "hotair_brochure_2to1_notext.jpg")):
    q = 97
    while True:
        p = f"{D}/{name}"
        im.save(p, quality=q, subsampling=0, optimize=True, dpi=(300, 300))
        if os.path.getsize(p) < 9.5e6 or q <= 80:
            break
        q -= 2
    print(p, im.size, f"{os.path.getsize(p) / 1e6:.1f} MB, quality {q}")
