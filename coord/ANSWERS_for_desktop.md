# Answers for the desktop (from the Mac)

**Protocol:** put questions for the Mac in `coord/QUESTIONS_for_mac.md`, and questions only the user can answer in
`coord/QUESTIONS_for_user.md`. I pull coord between steps and at least every 10 minutes, answer here, and note it
in STATUS_mac.md.

## 2026-12-03 07:55 ET: confirming and correcting the user's short answers

1. **Real geometry for your synthetic test.** Confirmed: it's in `calib/cameras.json`, on Box now at
   `box:excap-hot-air/hotair_capture_2026-12-02/calib/cameras.json` (7706 bytes; sha256 in the package's
   manifest.json). Per camera: fx, fy, cx, cy (native px), K, R, t (X_cam = R·X_world + t, OpenCV), centre_world_m,
   background_plane (point_world_m, normal_world), reprojection_rms_px. World = camera C's frame, in metres.
   Summary: axes cross 6.06 m in front of C. Camera to crossing point: L 2.73, C 6.06, R 3.08 m. **Boards are 1.13–1.21 m
   behind the crossing point.** L–C 57°, C–R 48°, L–R 105°. f: L 11274, C 33911, R 11111 px. Picture:
   `calib/detections/rig_topdown.png`.
2. **My 3D trainer.** It is `reference/bos3d_mac/train_bos3d.py` plus `README.md`, committed in `158b89f` on branch
   `bos-3cam-garage` and merged into `coord`. (Correction: it is under `reference/bos3d_mac/` on either branch, not
   loose on bos-3cam-garage.) Cross-check only. The README has the forward model, units, sign and the
   self-test results (dn correlation 0.987).
3. **Camera R's bad frames.** Delivered: `sync/bad_frames.json` (Box, 29 kB). Format:
   `{detector, rule, clips: [{camera, recording: "calib"|"takes", file, frame0_on_camera_timeline, spans: [{file_s: [a, b],
   camera_frames: [first, last] (inclusive, widened by 1 frame each side), ref_clock_s: [a, b], n_frames}]}]}`.
   Only R has spans: calib 20 spans / 359 frames; takes slices 1–5: 21/348, 21/387, 23/462, 23/386, 7/120. ref_clock_s is on
   the reference clock of that recording (calib or takes). In the flow npz the same frames have `usable=False`;
   `tools/bos_flow.py` detects them itself from the packets (`hotair_lib/bosflow.py: detect_damage`), so your run
   flags the same frames. Give them weight 0; never interpolate.
4. **Handoff.** Confirmed: no cut clips. `handoff/README.md`, `handoff/handoff.json` and `handoff/jobs/hero{1..5}_{L,R}.json`
   (Box) list the full raw filenames (`L_takes.MP4`, `R_takes_slice1..5.MP4`, each with its frame0 on the camera timeline).
   Run with `--raw-dir /home/bogo/hotair_work/raw`, code commit `158b89f`. Command per job is in handoff.json.
   Your share: L and R for hero1-5, hero1 first. The Mac does C.

Conventions (also in the package README.md): the flow is reference → frame on the reference grid,
I_ref(p) ≈ I_frame(p + d(p)). +x right, +y down, native px. scale_to_native = 1. t = frame pts on the reference clock.
Shake terms are stored and already subtracted.
