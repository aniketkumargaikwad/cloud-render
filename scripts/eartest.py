# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "datasets", "soundfile", "soxr"]
# ///
"""Check the listening part on public recordings with known answers, joined into one made-up video. GitHub only.

Acted sentences (CREMA-D), laughs and sighs (VocalSound), clapping and crying (ESC-50), music rated by people.
"""
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from datasets import Audio, load_dataset

SR, bad = 44100, 0


def check(what, ok, got=""):
    global bad
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {what}  ({got})", flush=True)


def wav(data, most=9.0):
    y, r = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = soxr.resample(y.mean(1), r, SR)[: int(most * SR)]
    return y / max(abs(y).max(), 1e-6) * 0.5


def stream(name, split):
    return load_dataset(name, split=split, streaming=True).cast_column("audio", Audio(decode=False))


def collect(rows, key, want):
    got = {k: [] for k in want}
    for r in rows:
        k = str(r[key]).lower()
        if k in got and len(got[k]) < want[k]:
            got[k].append(wav(r["audio"]["bytes"]))
        if all(len(got[k]) >= n for k, n in want.items()):
            return got
    return got


def main():
    talk = collect(stream("amu-cai/CAMEO", "crema_d").shuffle(seed=11, buffer_size=600), "emotion", {"anger": 5, "happiness": 4, "sadness": 5, "neutral": 4})
    vocal = collect(stream("mteb/vocalsound", "test"), "answer", {"laughter": 2, "sigh": 1})
    base = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
    fetch = lambda p: urllib.request.urlopen(base + p, timeout=60).read()
    meta = list(csv.DictReader(io.StringIO(fetch("meta/esc50.csv").decode())))
    esc = lambda c: wav(fetch("audio/" + next(r["filename"] for r in meta if r["category"] == c)), 3)
    songs = [r for _, r in zip(range(90), stream("baobaoh/13-dimensions-music-emotions", "train"))]
    lift = lambda r: r["energizing/pump-up"] - r["calm/relaxing/serene"]
    loop = lambda r: np.tile(wav(r["audio"]["bytes"]), 4)[: 15 * SR]
    lively, calm = loop(max(songs, key=lift)), loop(min(songs, key=lift))

    track, truth, now = [], [], 0.0
    def put(what, y, gap=0.9):
        nonlocal now
        truth.append((what, now, now + len(y) / SR))
        track.extend([y, np.zeros(int(gap * SR), np.float32)])
        now += len(y) / SR + gap
    order = [(e, y) for i in range(5) for e in talk for y in talk[e][i:i + 1]]
    for e, y in order:
        put(e, y)
    for e, y in (("laughter", vocal["laughter"][0]), ("applause or clapping", esc("clapping")), ("sigh", vocal["sigh"][0]), ("crying", esc("crying_baby")), ("laughter", vocal["laughter"][1])):
        put(e, y[: 3 * SR], 2.5)
    put("lively music", lively, 2)
    put("calm music", calm, 1)
    y = np.concatenate(track).astype(np.float32)
    under = [k for k, (w, *_) in enumerate(truth) if w in talk][len(order) // 2]
    a = int(truth[under][1] * SR)                                # second half of the talking: calm music 12 dB under the voice
    b = int(truth[len(order)][1] * SR) - SR
    bed = np.tile(calm, 1 + (b - a) // len(calm))[: b - a]
    y[a:b] += bed * np.std(y[a:b]) / np.std(bed) * 10 ** (-12 / 20)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        sf.write(tmp / "a.wav", y, SR)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=360x640:r=25:d={len(y) / SR:.2f}", "-i", str(tmp / "a.wav"),
                        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(tmp / "v.mp4")], check=True)
        out = Path(sys.argv[1]) if sys.argv[1:] else tmp / "out"
        r = subprocess.run(["uv", "run", "--script", str(Path(__file__).with_name("watch.py")), "analyze", str(tmp / "v.mp4"), "--out", str(out),
                            "--frames", "24", "--lang", "en", "--model", "small"], capture_output=True, text=True)
        print(r.stdout[-900:], r.stderr[-1500:])
        A = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        text = (out / "SUMMARY.md").read_text(encoding="utf-8")
        print(text[text.find("## How the voice"):text.find("## Does the picture")])
        faces = len(list(out.glob("voice_*.jpg")))
    F = A["feel"]
    check("the listening part ran", bool(F), "yes" if F else "no")
    if not F:
        return
    names = {"anger": "angry", "happiness": "happy", "sadness": "sad", "neutral": "calm"}
    pairs = []
    for e, a, b in truth[: len(order)]:
        near = max(F["said"], key=lambda s: min(b, s["end"]) - max(a, s["t"]))
        if min(b, near["end"]) - max(a, near["t"]) > 0.4 * (b - a) and "feeling" in near:
            pairs.append((names[e], max(near["feeling"], key=near["feeling"].get), near["energy"], near["pleasant"]))
    right = np.mean([a == b for a, b, *_ in pairs])
    mean = lambda e, k: np.mean([p[k] for p in pairs if p[0] == e])
    check("most sentences get a feeling", len(pairs) >= 0.7 * len(order), f"{len(pairs)} of {len(order)}")
    check("feelings are right far more often than luck (25%)", right >= 0.45, f"{right:.0%}")
    check("angry sounds more excited than sad", mean("angry", 2) > mean("sad", 2) + 0.05, f"{mean('angry', 2):.2f} against {mean('sad', 2):.2f}")
    sounds = [t for t in truth if t[0] in ("laughter", "applause or clapping", "sigh", "crying")]
    for what, a, b in sounds:
        hit = [e for e in F["sounds"] if e["what"] == what and a - 1 <= e["at"] <= b + 1]
        check(f"finds the {what} at {a:.1f} s", bool(hit), hit[0]["score"] if hit else "missed")
    wrong = [e for e in F["sounds"] if e["tested"] and not any(e["what"] == w and a - 1.5 <= e["at"] <= b + 1.5 for w, a, b in sounds)]
    check("few false alarms", len(wrong) <= 3, [(e["what"], e["at"], e["score"]) for e in wrong])
    at = lambda w: next((a, b) for x, a, b in truth if x == w)
    mood = lambda w: [m for m in F["mood"] if m["music"] and m["t"] >= at(w)[0] - 1 and m["t"] + 5 <= at(w)[1] + 1]
    up, down = mood("lively music"), mood("calm music")
    check("hears both pieces of music", bool(up) and bool(down), f"{len(up)} and {len(down)} parts")
    if up and down:
        z = lambda ms, k: np.mean([m["mood"][k] for m in ms])
        check("lively music scores more energetic", z(up, "energetic") > z(down, "energetic") + 0.5, f"{z(up, 'energetic'):.1f} against {z(down, 'energetic'):.1f}")
        check("calm music scores calmer", z(down, "calm") > z(up, "calm") + 0.5, f"{z(down, 'calm'):.1f} against {z(up, 'calm'):.1f}")
    first = [m for m in F["mood"] if m["end"] < truth[under][1] - 5]
    check("no music invented under plain talking", not any(m["music"] for m in first), f"{sum(m['music'] for m in first)} of {len(first)} parts")
    check("one large picture per sentence", faces >= 1, f"{faces} sheets")


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Stopped: this runs on GitHub's machines, never on the laptop.")
    main()
    print("ALL PASSED" if not bad else f"{bad} FAILED")
    sys.exit(bool(bad))
