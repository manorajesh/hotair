import sys, json, os, multiprocessing as mp
sys.path.insert(0, "/Users/mano/code/hotair")
from hotair_lib.bosrig import B
D = "/Users/mano/Downloads/clips-hot-air-v2/"
def job(f):
    fps = 30000/1001 if f.startswith("C") else 60000/1001
    return f, B.damaged_spans(D + f, fps)
if __name__ == "__main__":
    files = sorted(x for x in os.listdir(D) if x.endswith(".MP4"))
    res = {}
    with mp.Pool(6) as p:
        for f, sp in p.imap_unordered(job, files):
            res[f] = sp
            print(f, len(sp), "damaged spans", [(round(a, 2), round(b, 2)) for a, b in sp][:12], flush=True)
    json.dump(res, open("/Users/mano/code/hotair/local/garage/out/damage.json", "w"), indent=1)
