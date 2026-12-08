"""Acoustic-only speech events (PRIVACY: no speech recognition, no words, no audio saved).

The speaker says personal things, so this reads the audio only as a signal, in memory, and keeps nothing but event times
and a broad acoustic class:
  pause    - no speech energy for >= 0.25 s
  voiced   - periodic sound (vocal folds vibrating): vowels, m/n/l, voiced consonants
  hiss     - unvoiced noise strongest above 3 kHz (s, sh, f, h-like): the air jet is the sound source
  burst    - a short broadband attack right after a near-silence (plosive release p/t/k/b/d/g, or a click / laugh onset)
The class sequence is deliberately coarse (four classes, 10 ms resolution, merged runs) so words can't be recovered from
it. No audio, spectrogram or per-frame feature track is written; only the merged events and summary counts.

Audio: camera C's track (the reference clock; nearest the speaker of the three phones), read with ffmpeg into memory
across clip boundaries, 16 kHz mono.

usage: acoustic_events.py --pkg PKG --t0 S --t1 S --out events.json
"""
import argparse, json, os, subprocess
import numpy as np

SR = 16000; HOP = 160; WIN = 400                                   # 10 ms hop, 25 ms window


def read_audio(pkg, raw, cam, t0, t1):
    J = lambda p: json.load(open(os.path.join(pkg, p)))
    clips = J("raw_clips.json")["clips"]; off = J("sync/offsets.json")["takes"][cam]["offset_s"]
    cl = sorted([c for c in clips if c["camera"] == cam and c["recording"] == "takes"], key=lambda c: c["start_on_camera_timeline_s"])
    tc0, tc1 = t0 + off, t1 + off
    out = []
    for j, c in enumerate(cl):
        s0 = c["start_on_camera_timeline_s"]; s1 = cl[j + 1]["start_on_camera_timeline_s"] if j + 1 < len(cl) else 1e9
        a0, a1 = max(tc0, s0), min(tc1, s1)
        if a1 <= a0:
            continue
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{a0 - s0:.4f}", "-t", f"{a1 - a0:.4f}", "-i", os.path.join(raw, c["filename"]),
               "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
        out.append(np.frombuffer(subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL).stdout, np.float32))
    return np.concatenate(out)


def features(x):
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(WIN)[None]
    S = np.abs(np.fft.rfft(fr, 512, axis=1)) ** 2
    f = np.fft.rfftfreq(512, 1 / SR)
    tot = S[:, (f > 80)].sum(1) + 1e-12
    db = 10 * np.log10(tot)
    hi = S[:, f > 3000].sum(1) / tot
    flat = np.exp(np.mean(np.log(S[:, (f > 300) & (f < 7000)] + 1e-12), 1)) / (np.mean(S[:, (f > 300) & (f < 7000)], 1) + 1e-12)
    # voicing: normalised autocorrelation peak at 2.5-12.5 ms lag (80-400 Hz)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 1024, axis=1)) ** 2, axis=1)[:, :WIN]
    ac = ac / (ac[:, :1] + 1e-12)
    voic = ac[:, int(SR / 400):int(SR / 80)].max(1)
    return db, hi, flat, voic


def classify(db, hi, flat, voic):
    # thresholds relative to this recording (the phone's track has only ~15 dB between the room and speech peaks)
    floor = np.percentile(db, 10)
    sp = db > floor + 6                                             # speech energy present
    cls = np.full(len(db), "pause", object)
    cls[sp & (voic > 0.40)] = "voiced"
    cls[sp & (voic <= 0.40) & (hi > max(0.08, np.percentile(hi[sp], 85)))] = "hiss"
    cls[sp & (cls == "pause")] = "other"                            # unvoiced, not hissy: breathy / transitions
    # bursts: energy jumps >= 6 dB within 30 ms after >= 30 ms near-silence, broadband (flat)
    burst = np.zeros(len(db), bool)
    quiet = db < floor + 6
    for i in range(3, len(db) - 2):
        if quiet[i - 3:i].all() and db[i:i + 3].max() - db[i - 1] >= 6 and flat[i:i + 3].max() > 0.08:
            burst[i] = True
    return cls, burst, floor


def runs(cls, min_len):
    ev, s = [], 0
    for i in range(1, len(cls) + 1):
        if i == len(cls) or cls[i] != cls[s]:
            if i - s >= min_len.get(cls[s], 1):
                ev.append((s, i, cls[s]))
            s = i
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True); ap.add_argument("--raw", default="/home/bogo/hotair_work/raw")
    ap.add_argument("--cam", default="C"); ap.add_argument("--t0", type=float, required=True); ap.add_argument("--t1", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    x = read_audio(a.pkg, a.raw, a.cam, a.t0, a.t1)
    db, hi, flat, voic = features(x)
    del x                                                           # nothing of the waveform is kept
    cls, burst, floor = classify(db, hi, flat, voic)
    t = a.t0 + (np.arange(len(db)) * HOP + WIN / 2) / SR
    ev = runs(cls, {"pause": 25, "voiced": 4, "hiss": 4, "other": 4})   # pauses >= 0.25 s, sounds >= 40 ms
    events = [dict(t0=round(float(t[s]), 3), t1=round(float(t[e - 1]), 3), cls=c,
                   level_db=round(float(db[s:e].max() - floor), 1)) for s, e, c in ev if c != "other"]
    events += [dict(t0=round(float(t[i]), 3), t1=round(float(t[i]) + 0.02, 3), cls="burst",
                    level_db=round(float(db[i:i + 3].max() - floor), 1)) for i in np.nonzero(burst)[0]]
    events.sort(key=lambda e: e["t0"])
    summ = {c: dict(n=sum(e["cls"] == c for e in events), total_s=round(sum(e["t1"] - e["t0"] for e in events if e["cls"] == c), 2))
            for c in ("pause", "voiced", "hiss", "burst")}
    json.dump(dict(t0=a.t0, t1=a.t1, camera=a.cam, privacy="acoustic classes only; no ASR, no audio or features saved",
                   classes=__doc__.split("\n\n")[1], summary=summ, events=events), open(a.out, "w"), indent=0)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
