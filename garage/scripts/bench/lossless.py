import sys, glob, numpy as np, cv2
fs = sorted(glob.glob(sys.argv[1] + "/native_*.npz"))
for f in fs:
    z = np.load(f); v = z["valid"]
    for comp in ("dx", "dy"):
        a = z[comp].astype(np.float32)
        noise = 1.4826 * np.median(np.abs(a[v]))
        out = [f"{f[-9:-4]} {comp}: noise {noise:.4f} px"]
        for s in (2, 3, 4):
            H, W = a.shape
            d = a[:H//s*s, :W//s*s].reshape(H//s, s, W//s, s).mean((1, 3))
            dv = v[:H//s*s, :W//s*s].reshape(H//s, s, W//s, s).all((1, 3))
            up = cv2.resize(d, (W//s*s, H//s*s), interpolation=cv2.INTER_LINEAR)  # cell centres aligned by resize
            m = cv2.erode(dv.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            m = cv2.resize(m.astype(np.uint8), (W//s*s, H//s*s), interpolation=cv2.INTER_NEAREST) > 0
            diff = up - a[:H//s*s, :W//s*s]
            r = np.sqrt(np.mean(diff[m] ** 2))
            # also against float16 quantisation
            q = np.sqrt(np.mean((a[v].astype(np.float16).astype(np.float32) - a[v]) ** 2))
            out.append(f"s={s}: rms diff {r:.5f} px = {100*r/noise:.1f}% of noise")
        out.append(f"float16 quantisation {q:.6f} px = {100*q/noise:.2f}%")
        print("  " + " | ".join(out))
