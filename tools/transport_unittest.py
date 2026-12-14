"""Can the transport residual recover a velocity field? Hold dT fixed at the fluid simulation's truth (breath + body
heat, 30 fps, 6 mm), fit only the velocity K-Planes field with bos_field.transport_residual, compare with the true
velocity (12 mm) at warm points.

  python tools/transport_unittest.py SYNTH_DIR [--steps 1500] [--src 0.05] [--r0 20] [--device cpu]
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hotair_lib import bos_field as B

ap = argparse.ArgumentParser()
ap.add_argument("synth"); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--src", type=float, default=0.05)
ap.add_argument("--r0", type=float, default=20.0); ap.add_argument("--kappa", type=float, default=2e-4)
ap.add_argument("--pts", type=int, default=16384); ap.add_argument("--device", default="cpu")
ap.add_argument("--div", type=float, default=1.0); ap.add_argument("--lr", type=float, default=2e-2)
a = ap.parse_args()
dev = a.device
tr = np.load(os.path.join(a.synth, "truth.npz"))
V = torch.from_numpy(tr["Tb"].astype(np.float32) + tr["Tk"].astype(np.float32))          # (F, X, Y, Z)
U = torch.from_numpy(tr["U"].astype(np.float32))                                           # (F, 3, X/2, Y/2, Z/2)
times = tr["times"]; F = len(times)
lo, hi = tr["lo"].astype(np.float32), tr["hi"].astype(np.float32)
print(f"truth: {F} frames {times[0]:.3f}..{times[-1]:.3f} s, grid {tuple(V.shape[1:])}, max {float(V.max()):.1f} K, "
      f"|u| max {float(U.norm(dim=1).max()):.2f} m/s", flush=True)


class Rig0:                                                     # the attributes transport_residual uses
    lo, hi = torch.tensor(lo), torch.tensor(hi)
    t0, t1 = float(times[0]), float(times[-1])


def sample_frames(Vol, xn, tn, comps=None):
    """Linear in time between frames, trilinear in space. Vol (F, X, Y, Z) or (F, C, X, Y, Z); xn in [-1, 1] over
    lo..hi (cell edges), tn in [-1, 1] over the frame times."""
    ft = ((tn + 1) / 2 * (F - 1)).clamp(0, F - 1 - 1e-4)
    i0 = ft.floor().long(); w1 = ft - i0
    g = xn[:, [2, 1, 0]]
    C = 1 if Vol.dim() == 4 else Vol.shape[1]
    out = torch.zeros(len(xn), C)
    for f in torch.unique(torch.cat([i0, i0 + 1])):
        for sel, w in ((i0 == f, 1 - w1), (i0 + 1 == f, w1)):
            if sel.any():
                vol = Vol[f][None, None] if C == 1 else Vol[f][None]
                v = Fn.grid_sample(vol, g[sel].view(1, -1, 1, 1, 3), align_corners=False, padding_mode="zeros")
                out[sel] += w[sel, None] * v.view(C, -1).T
    return out[:, 0] if C == 1 else out


class Truth(torch.nn.Module):
    def forward(s, xn, tn):
        return sample_frames(V, xn, tn)


s = B.settings(dict(transport_src=a.src, transport_r0=a.r0, transport_kappa=a.kappa, vel_div=a.div))
prep_like = dict(lo=lo, hi=hi, t0=float(times[0]), t1=float(times[-1]), cams={"X": dict(t=times)})
vspec = B.velocity_spec(prep_like, dict(s, time_fps=30.0))
vel = B.build_model(vspec).to(dev)
torch.nn.init.normal_(vel.mlp[-1].weight, std=float(s["vel_init_std"]))
opt = torch.optim.Adam(vel.parameters(), lr=a.lr)
gen = torch.Generator(device=dev); gen.manual_seed(0)
model = Truth()
rig = Rig0()


def score(n=20000):
    g2 = torch.Generator(); g2.manual_seed(123)
    xc = torch.rand(8 * n, 3, generator=g2) * 1.8 - 0.9; tc = torch.rand(8 * n, generator=g2) * 1.8 - 0.9
    T = model(xc, tc)
    m = T > 1.0
    x, t = xc[m][:n], tc[m][:n]
    with torch.no_grad():
        ue = vel(x, t)
    ut = sample_frames(U, x, t)
    err = (ue - ut).norm(dim=-1)
    cc = [float(np.corrcoef(ue[:, i].numpy(), ut[:, i].numpy())[0, 1]) for i in range(3)]
    return dict(n=int(len(x)), u_true_rms=float(ut.norm(dim=-1).pow(2).mean().sqrt()),
                u_est_rms=float(ue.norm(dim=-1).pow(2).mean().sqrt()), err_rms=float(err.pow(2).mean().sqrt()),
                corr_xyz=[round(c, 3) for c in cc])


t0 = time.time()
print("before:", score(), flush=True)
for step in range(a.steps):
    ltr, lvel, st = B.transport_residual(model, vel, rig, s, a.pts, gen, dev)
    loss = ltr + lvel
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 250 == 0 or step == a.steps - 1:
        print(f"step {step:5d} loss {float(ltr):.4f} r- {st['r_neg']:.4f} r+ {st['r_pos']:.4f} |u| warm {st['u_rms_warm']:.3f} "
              f"div {st['div_rms']:.2f}  {time.time() - t0:.0f}s", flush=True)
res = score()
print("after:", res, flush=True)
json.dump(dict(args=vars(a), result=res), open(os.path.join(a.synth, f"transport_unittest_src{a.src}_r0{a.r0}.json"), "w"), indent=1)
