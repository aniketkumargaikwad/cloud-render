# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python-headless==4.11.0.86", "pillow==13.0.0", "faster-whisper==1.2.1"]
# ///
"""Check watch.py against small made-up videos where every answer is known.

Runs on GitHub's machines: the "selftest" workflow starts it after every change, one machine per case.

  selftest.py [onbeat] [offbeat] [uneven] [nosound] [nobeat] [tone]      (no name = all)
"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import pitch
import sheets
import sound
import watch

SR, W, H, FPS = 44100, 180, 320, 30
rng = np.random.default_rng(7)
bad = 0


def check(what, ok, got=""):
    global bad
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({got})" if got != "" else ""), flush=True)


def drums(times, dur):
    y, t = np.zeros(int(dur * SR)), np.arange(int(.2 * SR)) / SR
    for k, at in enumerate(times):
        s = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 16) if k % 4 == 0 else rng.normal(size=len(t)) * np.exp(-t * 30) * .4
        i = int(round(at * SR))
        y[i:i + len(s)] += s[:max(0, len(y) - i)]
    return y * .6


def make(path, n, cuts, y=None, times=None, late=0.0):
    """Every frame carries its own number as black and white blocks, so a wrong picture cannot hide."""
    pics = []
    look = lambda: np.kron(rng.integers(40, 216, (8, 5, 3), np.uint8), np.ones((40, 36, 1), np.uint8))
    base = look()
    for i in range(n):
        if i in cuts:
            base = look()
        f = base.copy()
        x = (i * 2) % (W - 30)
        f[200:230, x:x + 30] = 230                               # something that moves
        for b in range(12):
            f[4:18, 4 + b * 14:4 + b * 14 + 14] = 255 if i >> b & 1 else 0
        pics.append(f)
    d = path.parent
    (d / "v.raw").write_bytes(np.stack(pics).tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(d / "v.raw")]
    if y is not None:
        (d / "a.raw").write_bytes(y.astype(np.float32).tobytes())
        cmd += ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(d / "a.raw"), "-af", f"asetpts=PTS+{late}/TB", "-c:a", "aac"]
    if times is not None:                                        # uneven frame times, like an iPhone
        cmd += ["-vf", f"settb=1/1000,setpts='{times}'", "-fps_mode", "passthrough", "-enc_time_base", "1/1000"]
    subprocess.run([*cmd, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)], check=True)


def run(src, out, **k):
    o = dict(video=str(src), out=str(out), frames=None, start=None, end=None, lang=None, model=None, no_words=True, no_feel=True) | k
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    watch.analyze(argparse.Namespace(**o))
    check("the video itself is untouched", hashlib.sha256(src.read_bytes()).hexdigest() == before)
    return watch.reopen(out), (out / "SUMMARY.md").read_text(encoding="utf-8")


def number(pic):
    h, w = pic.shape[:2]
    return sum(1 << b for b in range(12) if pic[int(11 / H * h), int((11 + b * 14) / W * w)].mean() > 128)


def right_pictures(A, wanted):
    got = sheets.grab(A["proxy"], wanted)
    wrong = [i for i in wanted if number(got[i]) != i]
    check("each drawn picture is the frame it says", not wrong, f"{len(wanted)} checked")


def onbeat(d):
    beats = 0.25 + np.arange(0, 48) * 0.5                        # 120 BPM, with silence from 12 to 15 s
    beats = beats[(beats < 12) | (beats > 15)]
    cuts = [int(round((0.25 + k) * FPS)) for k in range(1, 23) if not 12 <= k < 15]
    make(d / "v.mp4", 24 * FPS, cuts, drums(beats, 24))
    A, text = run(d / "v.mp4", d / "out")
    check("every frame measured", len(A["times"]) == 720, len(A["times"]))
    check("frame times exact", np.abs(A["times"] - np.arange(720) / FPS).max() < .002)
    check("every cut on its exact frame, none invented", A["cuts"] == cuts, f"{len(A['cuts'])} of {len(cuts)}")
    sure = np.array([b["t"] for b in A["beats"] if b["sure"]])
    off = np.array([sure[np.argmin(abs(sure - b))] - b for b in beats if b > 1]) * 1000
    check("beats within 20 ms", np.abs(off).max() < 20, f"average {off.mean():+.1f} ms, worst {np.abs(off).max():.0f} ms")
    check("tempo 120 BPM", "120." in text.split("steady, ")[1][:5] or "119.9" in text, text.split("steady, ")[1][:9])
    edges = [s["start"] for s in A["sections"]]
    check("silence found at 12 and 15 s", all(min(abs(e - t) for e in edges) < .5 for t in (12, 15.25)), [round(e, 1) for e in edges])
    check("says the cuts follow the beat", "Verdict: yes" in text)
    right_pictures(A, list(range(0, 720, 7)) + A["cuts"])
    rows = list(csv.DictReader(open(d / "out/frames.csv", encoding="utf-8-sig")))
    check("frames.csv has one row per frame", len(rows) == 720)
    check("frames.csv marks the cuts", [int(r["frame"]) for r in rows if r["cut"] == "1"] == cuts)
    watch.look(argparse.Namespace(folder=str(d / "out"), at=["5-6"], step=1, size=None, max_sheets=6))
    check("look draws every frame of a second", len(list((d / "out").glob("look_*.jpg"))) == 2)
    B, _ = run(d / "v.mp4", d / "part", start=5.0, end=11.0)
    check("a part keeps the video's own clock", abs(B["times"][0] - 5) < .002 and len(B["times"]) == 180, f"{B['times'][0]:.3f}, {len(B['times'])}")
    check("cuts of the part match", [round(B["times"][c] * FPS) for c in B["cuts"]] == [c for c in cuts if 150 < c < 330])
    for out in (d, d.parent):
        try:
            watch.analyze(argparse.Namespace(video=str(d / "v.mp4"), out=str(out), start=None, end=None))
            check("refuses to write beside the original", False)
        except SystemExit as e:
            check("refuses to write beside the original", "Refusing" in str(e))


def offbeat(d):
    beats = np.arange(0.2, 24, 60 / 95)
    cuts = sorted({int(x) for x in np.cumsum(rng.uniform(18, 45, 40)) if x < 700})
    make(d / "v.mp4", 24 * FPS, cuts, drums(beats, 24))
    A, text = run(d / "v.mp4", d / "out")
    check("every cut on its exact frame", A["cuts"] == cuts, f"{len(A['cuts'])} of {len(cuts)}")
    bpm = float(text.split("steady, ")[1].split()[0])
    check("tempo 95 BPM", abs(bpm - 95) < 1, bpm)
    check("does not claim random cuts follow the beat", "Verdict: yes" not in text, text.split("Verdict: ")[1][:30])


def uneven(d):
    N = np.arange(300)
    times = (N * 33 + N % 3 * 9 + N // 40 * 50) / 1000
    dur = times[-1] + .033
    make(d / "v.mp4", 300, [90, 200], drums([1.0, 2.7, 5.1], dur), "N*33+mod(N,3)*9+floor(N/40)*50", late=0.5)
    begin = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=start_time", "-of",
                            "csv=p=0", str(d / "v.mp4")], capture_output=True, text=True).stdout
    assert float(begin) > .4, "the test clip itself has no late sound"
    A, text = run(d / "v.mp4", d / "out")
    check("uneven frame times kept", len(A["times"]) == 300 and np.abs(A["times"] - times).max() < .003,
          f"{len(A['times'])} frames, worst {np.abs(A['times'][:300] - times[:len(A['times'])]).max() * 1000:.1f} ms")
    check("cuts on their exact frames", A["cuts"] == [90, 200], A["cuts"])
    hits = [t for t, _ in A["hits"]]
    check("late sound stays late", all(min(abs(h - t) for h in hits) < .03 for t in (1.5, 3.2, 5.6)), [round(h, 2) for h in hits])
    check("says frame times are uneven", "uneven" in text)
    right_pictures(A, list(range(0, 300, 9)))


def nosound(d):
    make(d / "v.mp4", 120, [60])
    A, text = run(d / "v.mp4", d / "out")
    check("works without sound", "No sound track." in text and A["cuts"] == [60])


def nobeat(d):
    t, at = 6.0, []                                              # six silent seconds, then random sounds
    while t < 19:
        at.append(t)
        t += rng.uniform(.12, .9)
    make(d / "v.mp4", 600, [100, 300], drums(at, 20) + rng.normal(size=20 * SR) * .02 * (np.arange(20 * SR) > 6 * SR))
    A, text = run(d / "v.mp4", d / "out")
    check("random sounds are not called a beat", "no steady beat" in text and not A["beats"])
    edges = [round(s["start"], 1) for s in A["sections"]]
    check("no sound change invented inside the silence", abs(edges[1] - 6) < .3, edges)


def tone(d):
    r, t = pitch.RATE, np.arange(2 * pitch.RATE) / pitch.RATE
    voice = lambda f: sum(np.sin(2 * np.pi * np.cumsum(f * h) / r) / h ** 1.2 for h in range(1, 15)) * 0.1
    for name, f in (("low, steady", np.full(len(t), 95.0)), ("rising", np.geomspace(110, 170, len(t))), ("falling", np.geomspace(260, 180, len(t))),
                    ("high", 330 * 2 ** (np.sin(2 * np.pi * 1.5 * t) / 6))):
        hz, _ = pitch.track(voice(f) + rng.normal(size=len(t)) * .002)
        off = abs(1200 * np.log2(np.maximum(hz, 1) / f[::pitch.STEP][:len(hz)]))[5:-5]
        check(f"pitch of a {name} voice", np.percentile(off, 95) < 20, f"{np.median(off):.1f} hundredths of a semitone off")
        end = pitch.tone(hz, 0, 2)["end_tone"]
        if name in ("rising", "falling", "low, steady"):
            check(f"{name}: how it ends", {"rising": end > 2, "falling": end < -2}.get(name, abs(end) < .3), f"{end:+.1f} semitones")
    hz, _ = pitch.track(rng.normal(size=len(t)) * .05)
    check("noise is not a voice", (hz > 0).mean() < .05, f"{(hz > 0).mean():.0%}")
    check("silence is not a voice", not pitch.track(np.zeros(len(t)))[0].any())
    w = lambda *x: [dict(t=a, end=b, text=c) for a, b, c in x]
    said = watch.sentences(w((0, .3, "Hello"), (.35, .8, "there,"), (.9, 1.6, "friend."), (1.8, 2.4, "How"), (2.4, 3, "are"), (4.2, 5.5, "you?")))
    check("words become sentences at stops and pauses", [s["text"] for s in said] == ["Hello there, friend.", "How are", "you?"], [s["text"] for s in said])
    said = watch.sentences(w((0, 1.2, "\u0928\u092e\u0938\u094d\u0924\u0947\u0964"), (1.3, 2.5, "\u0906\u092a")))
    check("a Hindi full stop ends a sentence", len(said) == 2)


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Stopped: this makes videos, so it runs on GitHub's machines, never on the laptop.")
    for case in sys.argv[1:] or ["onbeat", "offbeat", "uneven", "nosound", "nobeat", "tone"]:
        print(case)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp) / "x"
            folder.mkdir()
            try:
                globals()[case](folder)
            except (Exception, SystemExit) as e:                 # an early stop is a failure, not a shorter list
                check(f"{case} ran to the end", False, f"{type(e).__name__}: {e}")
    print("ALL PASSED" if not bad else f"{bad} FAILED")
    sys.exit(bool(bad))
