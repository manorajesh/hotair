"""Web volumes from the desktop's v3 fields (bos_field.pt + hull.pt), evaluated on the Mac.
Out: public/hotair/breath/vol/<window>/NNN.gz, uint8 (nz, ny, nx), x fastest: 0 = < 3 steps, 1-250 = dT in 0.04 K steps,
255 = person (added later by silhouette.py). vol.json beside."""
import gzip, importlib.util, io, json, os, sys
import numpy as np, torch
W = sys.argv[1]; VOX = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
# RUN_DIR: the window's v3 results (bos_field.pt, hull.pt or hull.pt.gz, dT_volume.json); SITE: the website repo
D = os.environ.get("RUN_DIR", f"/Users/mano/code/hotair/local/garage/3d/{W}").replace("{W}", W)
OUT = os.path.join(os.path.expanduser(os.environ.get("SITE", "~/code/mano.raje.sh")), f"public/hotair/breath/vol/{W}")
os.makedirs(OUT, exist_ok=True)
# hotair_lib/bos_field.py of the desktop-bos3d branch (e.g. `git show origin/desktop-bos3d:hotair_lib/bos_field.py > /tmp/bos_field.py`)
spec_ = importlib.util.spec_from_file_location("bos_field", os.environ.get("BOS_FIELD", "/tmp/bos_field.py"))
bf = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(bf)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(f"{D}/bos_field.pt", map_location="cpu", weights_only=False)
base = bf.build_model(ck["spec"]); base.load_state_dict(ck["state"])
hp = f"{D}/hull.pt" if os.path.exists(f"{D}/hull.pt") else f"{D}/hull.pt.gz"
hull = torch.load(io.BytesIO(gzip.open(hp).read() if hp.endswith(".gz") else open(hp, "rb").read()), map_location="cpu", weights_only=False)["hull"].float()
model = bf.HullField(base, hull).to(dev).eval()
vj = json.load(open(f"{D}/dT_volume.json"))
ax = vj["axes_m"]; lo = np.array([a[0] for a in ax]); hi = np.array([a[-1] for a in ax])
times = np.array(vj["times_s"])
t0 = times[0]; t1 = t0 + (ck["spec"]["nT"] - 1) / (60000 / 1001)
tn = lambda t: (t - t0) / (t1 - t0) * 2 - 1
n = [int(round((hi[i] - lo[i]) * 1000 / VOX)) + 1 for i in range(3)]
g = [torch.linspace(-1, 1, n[i], device=dev) for i in range(3)]
# (z, y, x) order so the flat array has x fastest
Z, Y, X = torch.meshgrid(g[2], g[1], g[0], indexing="ij")
G = torch.stack([X, Y, Z], -1).view(-1, 3)
sel = times[::4]
SIL = None
SILF = os.environ.get("SIL_DIR", D) + "/sil.npy"
if os.path.exists(SILF):
    SIL = np.unpackbits(np.load(SILF), axis=1)[:, :n[0] * n[1] * n[2]].astype(bool)
KS = 0.04
peaks = []
with torch.no_grad():
    for i, t in enumerate(sel):
        out = []
        for s in range(0, len(G), 1 << 20):
            p = G[s:s + (1 << 20)]
            out.append(model(p, torch.full((len(p),), float(tn(t)), device=dev)))
        v = torch.cat(out).float().cpu().numpy()
        peaks.append(float(np.percentile(v, 99.9)))
        q = np.clip(np.round(v / KS), 0, 250).astype(np.uint8)
        q[q < 8] = 0                                   # below ~0.3 K: haze, dropped
        if SIL is not None:
            q[SIL[i]] = 255
        with gzip.open(f"{OUT}/{i:03d}.gz", "wb", compresslevel=6) as f:
            f.write(q.tobytes())
json.dump(dict(window=W, nx=n[0], ny=n[1], nz=n[2], frames=len(sel), fps=round(len(sel) / (sel[-1] - sel[0] + 4 / 59.94), 3), vox_mm=VOX,
               min=lo.round(4).tolist(), max=hi.round(4).tolist(), kelvin_per_step=KS, t=np.round(sel, 4).tolist(),
               p999_K=round(float(np.median(peaks)), 2)), open(f"{OUT}/vol.json", "w"))
tot = sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT))
print(W, n, len(sel), "frames", f"{tot / 1e6:.1f} MB", "p99.9", np.median(peaks))
