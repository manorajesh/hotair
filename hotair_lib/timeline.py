"""One camera's recording as a single timeline, even when the camera split it into several files.

Canon bodies split a long recording into ~4 GB files whose frames follow on exactly (the timecodes
chain). They are read here file by file, each from its own start, so a time on the camera timeline
maps to (file, frame) without ever concatenating the bitstreams (stream-copy concatenation corrupted
frames at the joins before).

Times are seconds on the camera timeline: frame i of the whole recording is at i / fps.
"""
import json
import subprocess
import sys
from fractions import Fraction

import numpy as np

HW = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []


def probe_file(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels"
                          ":stream_tags=timecode:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    tc = next((s.get("tags", {}).get("timecode") for s in j["streams"] if s.get("tags", {}).get("timecode")), None)
    return dict(path=path, width=v["width"], height=v["height"], codec=v["codec_name"],
                fps=Fraction(v["r_frame_rate"]), frames=int(v["nb_frames"]), duration=float(j["format"]["duration"]),
                audio=dict(codec=a["codec_name"], rate=int(a["sample_rate"]), channels=a["channels"]) if a else None,
                timecode=tc)


class Timeline:
    def __init__(self, paths, software=None):
        """software: paths to decode without VideoToolbox (it gives up on damaged packets and drops more).
        By default, files with damaged packets listed in $HOTAIR_DAMAGE_JSON ({basename: [[t0, t1], ...]},
        file-local seconds, from bos_single.damaged_spans) are decoded in software, and their damaged spans
        are reported by bad()."""
        import os
        self.files = [probe_file(p) for p in paths]
        dmg = {}
        if os.environ.get("HOTAIR_DAMAGE_JSON") and os.path.exists(os.environ["HOTAIR_DAMAGE_JSON"]):
            with open(os.environ["HOTAIR_DAMAGE_JSON"]) as fh:
                dmg = json.load(fh)
        self.software = set(software) if software is not None else \
            {f["path"] for f in self.files if dmg.get(os.path.basename(f["path"]))}
        self.filled = set()
        self.damaged = []                                # global frame index ranges [a, b]
        for k, f in enumerate(self.files):
            for a, b in dmg.get(os.path.basename(f["path"]), []):
                fps = float(f["fps"])
                self.damaged.append((int(self.first_of(k)) + int(np.floor(a * fps - 0.6)),
                                     int(self.first_of(k)) + int(np.ceil(b * fps + 0.6))))
        f0 = self.files[0]
        for f in self.files[1:]:
            if (f["width"], f["height"], f["fps"]) != (f0["width"], f0["height"], f0["fps"]):
                raise ValueError(f"{f['path']} does not match {f0['path']} (size or frame rate)")
        self.width, self.height, self.fps_frac = f0["width"], f0["height"], f0["fps"]
        self.fps = float(self.fps_frac)
        self.first = np.cumsum([0] + [f["frames"] for f in self.files])   # first global frame of each file
        self.frames = int(self.first[-1])
        self.duration = self.frames / self.fps

    def first_of(self, k):
        return sum(f["frames"] for f in self.files[:k])

    def bad(self, i):
        """True if global frame i was not delivered by the decoder or lies in a damaged span."""
        return i in self.filled or any(a <= i <= b for a, b in self.damaged)

    def file_of(self, i):
        k = int(np.searchsorted(self.first, i, side="right") - 1)
        return min(max(k, 0), len(self.files) - 1)

    def read_flagged(self, i0, n, width=None, color=False, hw=None, threads=0, gray16=False):
        """Yield (global_index, frame, filled) for n frames from global frame i0, crossing file joins.

        Every decoded frame is placed by its own timestamp (from ffmpeg's showinfo), never by counting:
        a damaged packet can make the decoder drop frames, and counting would then shift every later frame.
        A frame the decoder did not deliver is filled with the nearest earlier frame and flagged filled=True.
        hw=None: VideoToolbox for clean files, software decoding for files listed in self.software.
        """
        import queue
        import re
        import threading
        W = width or self.width
        H = int(round(self.height * W / self.width / 2) * 2)
        ch = 3 if color else 1
        bpp = 2 if gray16 else 1
        i, end = max(int(i0), 0), min(int(i0) + int(n), self.frames)
        pat = re.compile(r"pts_time:\s*([-0-9.]+)")
        while i < end:
            k = self.file_of(i)
            li = i - int(self.first[k])
            cnt = min(end - i, int(self.first[k + 1]) - i)
            path = self.files[k]["path"]
            use_hw = (path not in self.software) if hw is None else hw
            pre = HW if use_hw else ["-threads", str(threads)]
            vf = "showinfo" + ("" if W == self.width else f",scale={W}:{H}:flags=area")
            pix = "bgr24" if color else ("gray16le" if gray16 else "gray")
            cmd = (["ffmpeg", "-hide_banner", "-loglevel", "info"] + pre +
                   ["-copyts", "-ss", f"{(li - 0.25) / self.fps:.6f}" if li > 0 else "0", "-i", path,
                    "-frames:v", str(cnt + 240), "-vf", vf, "-fps_mode", "passthrough",
                    "-pix_fmt", pix, "-f", "rawvideo", "-"])
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            q = queue.Queue()

            def pump(stream=p.stderr, q=q):
                for line in iter(stream.readline, b""):
                    if b"Parsed_showinfo" in line:
                        m = pat.search(line.decode("utf-8", "replace"))
                        if m:
                            q.put(float(m.group(1)))
                q.put(None)
            th = threading.Thread(target=pump, daemon=True)
            th.start()
            sz = W * H * ch * bpp
            nxt, last = li, None                       # next local index to deliver
            try:
                while nxt < li + cnt:
                    b = p.stdout.read(sz)
                    if len(b) < sz:
                        break
                    pts = q.get(timeout=120)
                    if pts is None:
                        break
                    j = int(round(pts * self.fps))
                    a = np.frombuffer(b, np.uint16 if gray16 else np.uint8)
                    a = a.reshape(H, W, 3) if color else a.reshape(H, W)
                    if j < nxt:
                        continue
                    while nxt < min(j, li + cnt):         # frames the decoder never delivered
                        if last is None:
                            last = a
                        self.filled.add(int(self.first[k]) + nxt)
                        yield int(self.first[k]) + nxt, last, True
                        nxt += 1
                    if nxt < li + cnt and j == nxt:
                        yield int(self.first[k]) + nxt, a, False
                        nxt += 1
                    last = a
            finally:
                p.stdout.close()
                p.kill()
                p.wait()
            while nxt < li + cnt and last is not None:  # the file ended or the decoder stopped early
                self.filled.add(int(self.first[k]) + nxt)
                yield int(self.first[k]) + nxt, last, True
                nxt += 1
            if nxt < li + cnt:
                print(f"  warning: {path} gave nothing from frame {li}", file=sys.stderr)
            i += cnt

    def read(self, i0, n, width=None, color=False, hw=None, threads=0, gray16=False):
        """Yield the frames only (see read_flagged; filled frames are recorded in self.filled)."""
        for _, f, _ in self.read_flagged(i0, n, width, color, hw, threads, gray16):
            yield f

    def read_times(self, t0, t1, width=None, color=False, hw=None):
        """Frames whose timeline time lies in [t0, t1). Yields (time, frame)."""
        i0 = int(np.ceil(t0 * self.fps - 1e-6))
        i1 = int(np.ceil(t1 * self.fps - 1e-6))
        for j, f in enumerate(self.read(i0, i1 - i0, width, color, hw)):
            yield (i0 + j) / self.fps, f

    def frame_at(self, t, width=None, color=False, hw=None):
        """The frame nearest to time t."""
        return next(self.read(int(round(t * self.fps)), 1, width, color, hw))

    def audio(self, sr=16000):
        """Mono audio of the whole recording. Each file's audio is placed at its first frame's time and cut or
        padded to its video length, so a few ms of encoder padding can't accumulate across the joins."""
        out = np.zeros(int(round(self.duration * sr)) + sr, np.float32)
        for k, f in enumerate(self.files):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f["path"], "-vn", "-ac", "1", "-ar", str(sr),
                                  "-f", "s16le", "-"], capture_output=True, check=True).stdout
            a = np.frombuffer(raw, np.int16).astype(np.float32)
            s0 = int(round(self.first[k] / self.fps * sr))
            n = min(len(a), int(round(f["frames"] / self.fps * sr)), len(out) - s0)
            out[s0:s0 + n] = a[:n]
        return out[:int(round(self.duration * sr))]
