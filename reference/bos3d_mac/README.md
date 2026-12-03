# Reference: the Mac's 3D BOS trainer (cross-check only)

`train_bos3d.py` was written on the Mac before the work was split. The desktop owns the real 3D trainer;
this one is kept as a reference and cross-check and is **not developed further**.

## Forward model
- Field: signed refractive-index change dn(x, y, z, t). It is multiscale K-Planes over (x, y, z, t) plus a small MLP,
  output × 1e-6. The box is centred on the crossing point of the optical axes (default 0.7 × 0.6 × 0.7 m).
- World frame: camera C's camera frame (x right, y down, z along C's axis), in metres. A camera's pose is
  x_cam = R x_world + t, from `calib/cameras.json`.
- For each pixel ray o + s·d, the ray meets that camera's dot-board plane at s_B
  (`background_plane.point_world_m` / `normal_world`).
- Displacement of the apparent background point, in metres across the ray:
  D = Σ_s (s_B − s) ∇⊥n(o + s·d) Δs, where ∇⊥n is the gradient across the ray (central differences, h = 3 mm,
  along two unit vectors e1 and e2 ⟂ d). D is placed on the background plane and projected with K, R, t. The resulting
  pixel shift is compared with the measured flow in native pixels.
- Sign: `sign = −1`, so that predicted shift = −(projected D). The flow is measured reference → frame (where the reference's
  dot appears in the frame). Light bends toward higher n, so the apparent background point moves opposite to ∇n
  across the ray. Because the field is signed, a wrong global sign would only flip dn; warm breath should come out
  with dn < 0. **Check this on the first real fit.** The plume above the mouth must come out negative.
- Loss: Huber on (measured − predicted) / noise_px, weighted by the confidence map; invalid and unusable frames get
  weight 0. Regularisation: plane smoothness in space and time, plus L1 on dn. Every 10th frame is held out.

## Units
- Flow: native sensor pixels (3840 × 2160 grid), float16. `scale_to_native` maps stored cells to native pixels.
- Times: seconds on the reference clock (camera C's take recording), so all three cameras share one clock.
- dn: dimensionless, reported × 1e6. For scale, ΔT = +10 K near room temperature gives dn ≈ −9e-6.

## Synthetic self-test (`--selftest`, on MPS, about 2.3 min, 600 steps)
The test is a Gaussian warm blob with peak dn = −3e-6, seen by three cameras at the calibrated layout on a 96 × 54
grid, with noise 0.01 px. The synthetic peak shifts were L 0.016, C 0.026 and R 0.014 px, which is about real
breath level.

| | |
|---|---|
| recovered vs true dn, 21³ grid at t = 0.5 s | correlation **0.987**, peak −2.60 vs −3.00 (× 1e-6) |
| held-out frames, measured vs predicted | L 0.22, C 0.42, R 0.17 (low because noise ≈ signal per pixel; the field itself is recovered) |

The sign, geometry and units are consistent end to end on synthetic data. The real data has not been tested.

Usage (on a package): `python reference/bos3d_mac/train_bos3d.py PACKAGE --take hero1 --out runs/hero1 --device cuda:0`.
