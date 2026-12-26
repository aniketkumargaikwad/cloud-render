# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "opencv-python-headless==4.11.0.86", "pillow==13.0.0", "faster-whisper==1.2.1"]
# ///
"""Turn a video into something Claude can read: pictures with the sound that belongs to them.

Runs on GitHub's machines only. cloud.py sends it the video and brings the results back.

  watch.py analyze clip.mp4 --out DIR [--frames N] [--start S --end S] [--lang hi] [--model NAME] [--no-words]
  watch.py look DIR --at 12.3-13.1 [--at 20-21] [--step 1] [--size 372]
"""
import argparse
import csv
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import sheets
import sound
from sheets import BEAT, CUT, HIT, TONE, clock

THUMB = 48
sys.stdout.reconfigure(encoding="utf-8")


def probe(src):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(src)],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"ffprobe cannot read {src}: {r.stderr.strip()[-300:]}")
    info = json.loads(r.stdout)
    video = [s for s in info["streams"] if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")]
    if not video:
        raise SystemExit("No video track in this file.")
    v = video[0]
    turn = next((abs(int(s["rotation"])) for s in v.get("side_data_list", []) if "rotation" in s), 0)
    w, h = (v["height"], v["width"]) if turn in (90, 270) else (v["width"], v["height"])
    rate = v.get("avg_frame_rate", "0/0")
    if rate in ("0/0", "0"):
        rate = v["r_frame_rate"]
    a, b = map(float, rate.split("/"))
    return dict(w=w, h=h, index=v["index"], fps=a / b if b else 30.0,
                hdr=v.get("color_transfer") in ("arib-std-b67", "smpte2084"),
                audio=any(s["codec_type"] == "audio" for s in info["streams"]),
                dur=float(info["format"].get("duration") or v.get("duration") or 0))


def read_video(src, info, proxy, start, dur):
    """One decode: a small copy for the sheets, plus a thumbnail and the true time of every frame."""
    k = 640 / max(info["w"], info["h"])
    w, h = (max(2, round(x * min(k, 1) / 2) * 2) for x in (info["w"], info["h"]))
    # Phone HDR to normal colours. Average error against a known-good SDR copy: libplacebo 6, mobius 16, hable 36 to 61.
    # libplacebo needs a working Vulkan driver, so mobius is the fallback.
    tones = ["libplacebo=tonemapping=bt.2390:gamut_mode=relative:colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv,",
             "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv,"
             ] if info["hdr"] else [""]
    cut = (["-ss", str(start)] if start else []) + (["-t", str(dur)] if dur else [])
    for tone in tones:
        graph = (f"[0:{info['index']}]scale={w}:{h}:flags=area,{tone}format=yuv420p,split[a][b];"
                 f"[b]scale={THUMB}:{THUMB}:flags=area,showinfo=checksum=0,format=rgb24[t]")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-y", *cut, "-i", str(src),
               "-filter_complex", graph, "-map", "[a]", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset",
               "ultrafast", "-crf", "20", "-an", str(proxy), "-map", "[t]", "-fps_mode", "passthrough", "-f",
               "rawvideo", "pipe:1"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        log = []
        reader = threading.Thread(target=lambda: log.extend(p.stderr.read().decode(errors="replace").splitlines()))
        reader.start()
        raw = p.stdout.read()
        reader.join()
        p.wait()
        times = [float(m[1]) for m in (re.search(r"showinfo.*? pts_time:\s*(-?[\d.]+)", l) for l in log) if m]
        thumbs = np.frombuffer(raw, np.uint8)
        thumbs = thumbs[:len(thumbs) // (THUMB * THUMB * 3) * THUMB * THUMB * 3].reshape(-1, THUMB, THUMB, 3)
        if p.returncode == 0 and len(thumbs) and len(thumbs) == len(times):
            return np.array(times), thumbs
    raise SystemExit("ffmpeg could not decode the video:\n" + "\n".join(log[-8:]))


def picture_changes(thumbs, fps):
    """-> change per frame (0-255), shot changes [(frame, how)], and other sudden moments [(frame, what)]."""
    n = len(thumbs)
    gap = lambda a, b: float(np.abs(thumbs[a].astype(np.int16) - thumbs[b]).mean())
    change = np.array([0.0] + [gap(i, i - 1) for i in range(1, n)])
    r = max(4, int(fps * 0.4))
    shots, moments = [], []
    for i in range(1, n):
        near = np.r_[change[max(1, i - r):i], change[i + 1:i + 1 + r]]
        base = np.median(near) if len(near) else 0
        if change[i] < 4 or change[i] < 2.5 * base + 2 or change[i] < change[max(1, i - 2):i + 3].max():
            continue
        # a cut stays different from the picture before it; a flash goes back to it
        later = [gap(j, i - 1) for j in range(i + 1, min(n, i + 6))]
        stays = not later or min(later) > 0.55 * change[i]
        area = (np.abs(thumbs[i].astype(np.int16) - thumbs[i - 1]).max(2) > 10).mean()
        side = change[[i - 1, min(i + 1, n - 1)]] / change[i]
        if not stays:
            moments.append((i, "flash" if change[i] > 12 and area > 0.5 else "blink of movement"))
        elif change[i] < 7 or change[i] < 4 * base + 3:
            moments.append((i, "sudden movement"))
        elif area < 0.35:                                        # the rest of the picture carries on: not a new shot
            moments.append((i, f"part of the picture changes ({area:.0%})"))
        elif side.max() > 0.6 or side.min() > 0.35:              # neighbours change as much: slide, zoom, wipe, whip pan
            a = b = i
            while a > 1 and change[a - 1] > max(4, 3 * base):
                a -= 1
            while b < n - 1 and change[b + 1] > max(4, 3 * base):
                b += 1
            shots.append((i, f"transition ({b - a + 1} frames, f{a}-f{b})"))
        else:
            shots.append((i, "cut"))
    # one transition can peak twice: keep its strongest frame
    keep = []
    for i, how in shots:
        if keep and "transition" in how and how == keep[-1][1]:
            if change[i] > change[keep[-1][0]]:
                keep[-1] = (i, how)
        else:
            keep.append((i, how))
    return change, keep, moments


def choose(T, cuts, events, beats, budget):
    """Which frames to draw: both sides of every cut, strong moments, then fill the biggest holes on the beat."""
    n = len(T)
    pick = {0, *cuts}
    budget = min(n, max(budget, len(pick)))
    for i in [c - 1 for c in cuts] + [n - 1]:
        if len(pick) < budget:
            pick.add(i)
    for i in events:
        if len(pick) >= budget * 0.8:
            break
        if min(abs(T[i] - T[j]) for j in pick) > 0.08:
            pick.add(i)
    on = np.array(sorted({int(np.argmin(abs(T - b))) for b in beats}), int)
    order = sorted(pick)
    while len(order) < budget:
        k = int(np.argmax([T[b] - T[a] if b - a > 1 else -1 for a, b in zip(order, order[1:])])) if len(order) > 1 else -1
        if k < 0 or order[k + 1] - order[k] < 2:
            break
        a, b = order[k], order[k + 1]
        mid = int(np.clip(np.searchsorted(T, (T[a] + T[b]) / 2), a + 1, b - 1))
        near = on[(on > a) & (on < b)]
        if len(near):
            q = int(near[np.argmin(abs(T[near] - T[mid]))])
            if abs(T[q] - T[mid]) < 0.25 * (T[b] - T[a]):
                mid = q
        order.insert(k + 1, mid)
    return order


def chance(k, n, p):
    """Probability of k or more out of n landing on the beat by luck."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def save(folder, A):
    np.savez_compressed(folder / "data.npz", times=A["times"], peaks=A["peaks"], change=A["change"], pitch=A["pitch"])
    keep = ("voice_hz", "pitch_step", "name", "source", "fps", "aspect", "offset", "end", "top", "beats", "hits", "words", "cuts", "how", "sections")
    data = {k: A[k] for k in keep} | {"feel": A["feel"]} | {"tags": {str(k): v for k, v in A["tags"].items()}}
    (folder / "analysis.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def reopen(folder):
    if not (folder / "analysis.json").exists():
        raise SystemExit(f"{folder} has no analysis yet: run analyze first.")
    A = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
    A["tags"] = {int(k): [(w, tuple(c)) for w, c in v] for k, v in A["tags"].items()}
    return A | dict(np.load(folder / "data.npz")) | {"proxy": folder / "proxy.mp4"}


def analyze(o):
    src, t0 = Path(o.video).resolve(), time.time()
    if not src.is_file():
        raise SystemExit(f"No such file: {src}")
    info = probe(src)
    start = o.start or 0.0
    dur = (o.end - start) if o.end else None
    if (dur or info["dur"] - start) <= 0:
        raise SystemExit("--end must be after --start, and --start inside the video.")
    out = Path(o.out).resolve() if o.out else Path.cwd() / "work" / "watch" / re.sub(r"[^\w-]+", "-", src.stem).strip("-")
    if out == src.parent or src.is_relative_to(out):
        raise SystemExit("Refusing to write into the folder that holds the video. Pass another --out.")
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("*\n")                       # keep these files out of any project's git

    y = sound.load(src, start, dur) if info["audio"] else np.zeros(0, np.float32)
    said = [[], "no sound track" if not info["audio"] else "words skipped (--no-words)"]
    ears = Ears(src, start, dur) if info["audio"] and not o.no_feel else None

    def hear():                                                  # words, pictures and feelings all at the same time
        if not o.no_words:
            said[:] = sound.find_words(y, o.lang, o.model)
        if ears:
            ears.tell(sentences(said[0]))

    job = threading.Thread(target=hear)
    if info["audio"]:
        job.start()
    T, thumbs = read_video(src, info, out / "proxy.mp4", start, dur)
    frame = float(np.median(np.diff(T))) if len(T) > 1 else 1 / info["fps"]
    fps, length = 1 / frame, max(float(T[-1]) + frame, 0.1)
    change, shots, moments = picture_changes(thumbs, fps)
    cuts, how = [i for i, _ in shots], [h for _, h in shots]
    if len(y):
        S = sound.analyse(y, length)
    else:
        S = dict(bands=np.zeros((4, 1)), env=np.zeros(1), peaks=np.zeros(0), beats=[], bpm=None, bar=False, steady=0,
                 hits=[], sections=[])
    if job.ident:
        job.join()
    words, note = said
    F, missing = ears.answer() if ears else (None, "")

    # every time below is on the video's own clock
    T = T + start
    end = length + start
    for b in S["beats"]:
        b["t"] += start
    for s in S["sections"]:
        s["start"] += start
        s["end"] += start
    for w in words:
        w["t"] += start
        w["end"] += start
    hits = [(t + start, s) for t, s in S["hits"]]
    for group in (F["said"], F["sounds"], F["mood"]) if F else ():
        for e in group:
            e |= {k: e[k] + start for k in ("t", "end", "at") if k in e}
    beats = [b for b in S["beats"] if b["sure"]]
    beat_t = np.array([b["t"] for b in beats])
    showing = lambda t: int(np.clip(np.searchsorted(T, t + 1e-4, "right") - 1, 0, len(T) - 1))   # frame on screen at t

    tags = {}
    for b in beats:
        tags.setdefault(showing(b["t"]), []).append((f"beat {b['n']}" if "n" in b else "beat", BEAT))
    for t, s in hits:
        tags.setdefault(showing(t), []).append(("HIT", HIT))
    for i, what in moments:
        if what[:4] in ("flas", "part"):
            tags.setdefault(i, []).append(("flash" if what == "flash" else "part swap", CUT))
    for s in S["sections"][1:]:
        tags.setdefault(showing(s["start"]), []).append(("sound changes", sheets.INK))
    for e in F["sounds"] if F else ():
        tags.setdefault(showing(e["at"]), []).append((e["what"].split()[0] + ("" if e["score"] >= 0.25 else "?"), TONE))
    sung = np.array(F["pitch"], float) if F else np.zeros(0)
    A = dict(feel={k: F[k] for k in ("said", "sounds", "around", "mood")} if F else None, pitch=sung, pitch_step=F["step"] if F else 0.01, voice_hz=float(np.median(sung[sung > 0])) if (sung > 0).sum() > 50 else 0.0,
             name=src.name, source=str(src), fps=fps, aspect=info["w"] / info["h"], offset=start, end=end, times=T,
             change=change, cuts=cuts, how=how, tags=tags, beats=S["beats"], hits=hits, words=words, sections=S["sections"],
             peaks=S["peaks"], top=float(np.percentile(S["peaks"], 99.9)) if len(S["peaks"]) else 1.0,
             band_db=sound.db(S["bands"]) if len(y) else np.zeros((4, 0)), proxy=out / "proxy.mp4")

    budget = o.frames or int(np.clip(2 * length, 48, 240))
    strong = [showing(s["start"]) for s in S["sections"][1:]]
    sounds, sights = [showing(t) for t, _ in sorted(hits, key=lambda h: -h[1])], sorted([i for i, _ in moments], key=lambda i: -change[i])
    strong += [x for pair in itertools.zip_longest(sounds, sights) for x in pair if x is not None]
    picks = choose(T, cuts, strong, beat_t, budget)
    files = sheets.draw_sheets(A, picks, end, out, "sheet")
    size = sheets.draw_overview(A, end, out / "overview.jpg")
    faces = sheets.draw_voices(A, expressive(A, F, S, start), out) if F and F["said"] else []
    close = closeups(A, moments)
    near = [f for name, frames in close for f in sheets.draw_sheets(A, frames, after(T, frames[-1], 1, end), out, name)]
    save(out, A)
    write_csv(out / "frames.csv", A, S, start, beat_t, showing)
    write_summary(out / "SUMMARY.md", A, S, info, note, picks, files, near + faces, moments, beat_t, start, F, missing)
    tokens = sum(w * h for _, (w, h) in files + near + faces) / 750 + size[0] * size[1] / 750
    print(f"Done in {time.time() - t0:.0f} s: {len(T)} frames measured, {len(picks)} drawn on {len(files)} sheets "
          f"(about {tokens / 1000:.0f}k tokens to view).\n{note}\n{missing or 'Voice, sounds and music mood: ' + ('done' if F else 'skipped')}\nRead in this order:\n  {out / 'SUMMARY.md'}\n"
          f"  {out / 'overview.jpg'}")
    for f, _ in files + near + faces:
        print(f"  {f}")


class Ears:
    """feel.py in its own process: it needs other, bigger packages, and must never stop the rest from finishing."""

    def __init__(self, src, start, dur):
        self.dir = Path(tempfile.mkdtemp())
        cut = (["-ss", str(start)] if start else []) + (["-t", str(dur)] if dur else [])
        subprocess.run(["ffmpeg", "-v", "error", "-y", *cut, "-i", str(src), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100", "-af",
                        "aresample=async=1:first_pts=0", "-c:a", "pcm_s16le", str(self.dir / "sound.wav")], check=True)
        self.log = open(self.dir / "log.txt", "w", encoding="utf-8")
        self.p = subprocess.Popen(["uv", "run", "--script", str(Path(__file__).with_name("feel.py")), str(self.dir / "sound.wav"),
                                   str(self.dir / "sentences.json"), str(self.dir / "feel.json")], stdout=self.log, stderr=subprocess.STDOUT,
                                  env=os.environ | {"HF_HOME": str(Path.home() / ".cache" / "feel")})     # 2.6 GB: quicker to fetch than to unpack from the job cache

    def tell(self, said):
        part = self.dir / "part.json"
        part.write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")
        part.rename(self.dir / "sentences.json")

    def answer(self):
        code = self.p.wait()
        self.log.close()
        log = (self.dir / "log.txt").read_text(encoding="utf-8", errors="replace")
        print("\n".join(l for l in log.splitlines() if l.startswith("feel:")))
        if code or not (self.dir / "feel.json").exists():
            return None, "NO VOICE TONE, FEELINGS OR MUSIC MOOD, that part failed: " + (log.strip().splitlines() or ["no message"])[-1][:200]
        return json.loads((self.dir / "feel.json").read_text(encoding="utf-8")), ""


def sentences(words):
    """Words to sentences: at a full stop, a pause, or after 7 seconds."""
    out = []
    for i, w in enumerate(words):
        gap = w["t"] - words[i - 1]["end"] if i else 9
        if not out or gap > 0.6 or out[-1]["text"].rstrip()[-1:] in ".?!\u0964\u2026" or w["end"] - out[-1]["t"] > 7:
            if out and gap < 0.4 and out[-1]["end"] - out[-1]["t"] < 1:      # "No." alone is too short to judge
                out[-1] |= dict(end=w["end"], text=out[-1]["text"] + " " + w["text"])
                continue
            out.append(dict(t=w["t"], end=w["end"], text=w["text"]))
        else:
            out[-1] |= dict(end=w["end"], text=out[-1]["text"] + " " + w["text"])
    return [s for s in out if s["end"] - s["t"] > 0.15]


def usual(said, key):
    v = [s[key] for s in said if s.get(key) is not None]
    return float(np.median(v)) if len(v) >= 3 else None


def tone_words(s, said, A):
    """The measured voice in plain words, against how this same voice usually sounds in this video."""
    out = []
    if s.get("hz") and A["voice_hz"]:
        up = 12 * np.log2(s["hz"] / A["voice_hz"])
        if abs(up) > 1.5:
            out.append(f"{'higher' if up > 0 else 'lower'} than usual ({up:+.1f})")
        out.append(f"ends {'going up' if s['end_move'] > 1.5 else 'going down' if s['end_move'] < -1.5 else 'level'} ({s['end_move']:+.1f})")
        out += ["lively"] if s["range"] > 8 else ["flat"] if s["range"] < 3 else []
    speed, loud = usual(said, "speed"), usual(said, "loud")
    if s.get("speed") and speed:
        out += ["fast"] if s["speed"] > 1.25 * speed else ["slow"] if s["speed"] < 0.75 * speed else []
    if loud is not None and s.get("loud") is not None and abs(s["loud"] - loud) > 3:
        out.append(f"{'louder' if s['loud'] > loud else 'softer'} ({s['loud'] - loud:+.0f} dB)")
    return ", ".join(out) or "too short or too quiet to measure"


def feeling_words(s, said):
    if "feeling" not in s:
        return "not judged"
    order = sorted(s["feeling"].items(), key=lambda kv: -kv[1])
    e, p = usual(said, "energy"), usual(said, "pleasant")
    word = f"{order[0][0]} {order[0][1]:.0%}" if order[0][1] >= 0.55 else f"unclear ({order[0][0]} {order[0][1]:.0%}, {order[1][0]} {order[1][1]:.0%})"
    if e is not None:
        word += ", more excited than usual" if s["energy"] - e > 0.06 else ", less excited than usual" if s["energy"] - e < -0.06 else ""
        word += ", more positive" if s["pleasant"] - p > 0.06 else ", more negative" if s["pleasant"] - p < -0.06 else ""
    return word


def expressive(A, F, S, start, most=24):
    """The sentences to look at closely, each with its picture at the loudest moment."""
    said, T = F["said"], A["times"]
    for s in said:
        s["end_move"] = s.pop("end_tone", 0.0)
    e, h = usual(said, "energy"), A["voice_hz"]
    if len(said) > most:                                         # keep the ones that differ most from the usual
        odd = lambda s: abs(s.get("energy", e or 0) - (e or 0)) * 10 + (abs(12 * np.log2(s["hz"] / h)) / 3 if s.get("hz") and h else 0) + abs(s["end_move"]) / 4
        said_few = sorted(sorted(said, key=odd, reverse=True)[:most], key=lambda s: s["t"])
    else:
        said_few = said
    rows = []
    for s in said_few:
        i, j = (int((s[k] - start) * sound.FPS) for k in ("t", "end"))
        part = np.convolve(S["bands"][0][i:max(j, i + 1)], np.ones(12), "same")
        at = s["t"] + int(np.argmax(part)) / sound.FPS
        rows.append((int(np.clip(np.searchsorted(T, at, "right") - 1, 0, len(T) - 1)), s, [tone_words(s, said, A), feeling_words(s, said)]))
    return rows


def write_feel(A, F):
    """The voice, sounds and mood part of SUMMARY.md."""
    said, h = F["said"], A["voice_hz"]
    L = ["## How the voice sounds", ""]
    if not said:
        L += ["Nobody speaks.", ""]
    else:
        ranges = [s["range"] for s in said if "range" in s]
        if h and ranges:
            r = float(np.median(ranges))
            L += [f"Usual pitch {h:.0f} Hz. Within a sentence it moves over {r:.1f} semitones: {'flat, deadpan' if r < 3 else 'lively' if r > 8 else 'normal movement'}. "
                  "Below, only what differs from this voice's own usual is named.", ""]
            mids = [12 * np.log2(s["hz"] / h) for s in said if s.get("hz")]
            if len(mids) > 3 and np.percentile(mids, 90) - np.percentile(mids, 10) > 8:
                L += ["**Probably more than one speaker:** the pitch differs a lot between sentences. Then higher, lower and calmer say who speaks, "
                      "not how they feel.", ""]
        L += ["`Tone` is measured (numbers are semitones, 12 = one octave). `Feeling` is a model's guess from the voice alone: in tests it was "
              "right 5 to 7 times in 10 (luck: 2 to 3), in English and Bengali. Hindi could not be tested. It only knows angry, happy, sad and calm. "
              "Check it against the face and the words.", "",
              "| From | To | Said | Pause before | Tone | Feeling (guess) |", "|---|---|---|---|---|---|"]
        for k, s in enumerate(said[:200]):
            wait = s["t"] - (said[k - 1]["end"] if k else A["times"][0])
            L += [f"| {clock(s['t'])} | {clock(s['end'])} | {(s['text'] or '(no words)').replace('|', '/')} | {f'{wait:.1f} s' if wait > 0.5 else ''} | "
                  f"{tone_words(s, said, A)} | {feeling_words(s, said)} |"]
        L += [""]
    L += ["## Laughter, sighs and other sounds", ""]
    if F["sounds"]:
        L += ["| Around | Sound | How sure |", "|---|---|---|"]
        L += [f"| {clock(e['at'])} | {e['what']} | {'clear' if e['score'] >= 0.25 else 'maybe'} ({e['score']:.2f})"
              f"{'' if e['tested'] else ', this kind was never tested'} |" for e in F["sounds"][:60]]
    else:
        L += ["None found (laughter, crying, sighs, gasps, screams, shouting, whispering, singing, coughs, applause, cheering)."]
    F["around"] = [a for a in F["around"] if len(a["times"]) > 1 and a["score"] > 0.4 or a["score"] > 0.7]
    if F["around"]:
        L += ["", "Also heard: " + "; ".join(f"{a['what']} ({', '.join(f'{int(t // 60)}:{int(t % 60):02d}' for t in a['times'][:4])}{', ...' if len(a['times']) > 4 else ''})"
                                            for a in F["around"]) + "."]
    L += ["", "## Mood of the music", ""]
    if not any(m["music"] for m in F["mood"]):
        return L + ["No music found.", ""]
    L += ["Compared with 260 pieces that people rated. An estimate: the first mood named is people's own first choice about half the time.", "", "| From | To | Mood |", "|---|---|---|"]
    rows = []
    for m in F["mood"]:
        if not m["music"]:
            word = "no music"
        else:
            top = sorted(m["mood"].items(), key=lambda kv: -kv[1])
            strong = [k for k, v in top if v > 1][:2]
            word = ("clearly " + " and ".join(strong)) if strong else f"a little {top[0][0]}" if top[0][1] > 0.4 else "neutral, no clear mood"
        word += ", faint (over 20 dB under everything else)" if m["music"] and m["under"] > 20 else ""
        if rows and rows[-1][2] == word:
            rows[-1][1] = m["end"]
        else:
            rows.append([m["t"], m["end"], word])
    return L + [f"| {clock(a)} | {clock(b)} | {w} |" for a, b, w in rows] + [""]


def after(T, i, step, end):
    return T[i + step] if i + step < len(T) else end


def closeups(A, moments):
    """Every frame of the moments nearly everyone asks about, so the first trip already answers them."""
    T, change = A["times"], A["change"]
    out = [("closeup_opening", [int(i) for i in np.flatnonzero(T < T[0] + 1)][::2])]
    spans = []
    for i, how in zip(A["cuts"], A["how"]):
        m = re.search(r"f(\d+)-f(\d+)", how)
        if m:
            spans.append((change[i], int(m[1]) - 2, int(m[2]) + 2))
    spans += [(change[i] / 2, i - 4, i + 6) for i, _ in moments]
    taken = []
    for _, a, b in sorted(spans, reverse=True):
        a, b = max(0, a), min(len(T) - 1, b)
        if len(taken) < 3 and b - a < 28 and all(b < x or a > y for x, y in taken) and T[a] > T[0] + 1:
            taken.append((a, b))
    return out + [(f"closeup_{T[a]:06.2f}s", list(range(a, b + 1))) for a, b in sorted(taken)]


def nearest(t, beat_t):
    """ms from the nearest beat, or None where the music has no clear beat."""
    if not len(beat_t):
        return None
    off = t - beat_t[np.argmin(abs(beat_t - t))]
    return off * 1000 if abs(off) < 0.6 * np.median(np.diff(beat_t)) else None


def sound_between(bands, a, b):
    i, j = int(a * sound.FPS), max(int(a * sound.FPS) + 1, int(b * sound.FPS))
    part = bands[:, i:j]
    return sound.db(part.mean(1)) if part.size else np.full(4, sound.FLOOR)


def loud_line(bands):
    v = sound.db(np.convolve(bands[0], np.ones(20) / 20, "same"))
    lo, hi = np.percentile(v, [10, 95])
    return (f"{hi:.0f} dB at the loud end, {lo:.0f} dB at the quiet end"
            + (": very even, no builds or drops to speak of." if hi - lo < 9 else "."))


def write_csv(path, A, S, start, beat_t, showing):
    T, cuts = A["times"], np.array(A["cuts"], int)
    on_beat = {showing(b["t"]): b.get("n", "yes") for b in A["beats"] if b["sure"]}
    on_hit = {showing(t): round(s, 2) for t, s in A["hits"]}
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow("frame time_s shot cut picture_change loud_db bass_db mid_db high_db beat hit ms_from_beat section word".split())
        k = 0
        for i, t in enumerate(T):
            stop = T[i + 1] if i + 1 < len(T) else A["end"]
            lv = sound_between(S["bands"], t - start, stop - start)
            sec = sum(s["start"] <= t for s in A["sections"])
            while k < len(A["words"]) and A["words"][k]["end"] <= t:
                k += 1
            word = (A["words"][k]["text"] or "(voice)") if k < len(A["words"]) and A["words"][k]["t"] < stop else ""
            off = nearest(t, beat_t)
            w.writerow([i, f"{t:.3f}", int(np.searchsorted(cuts, i, "right")) + 1, int(i in A["cuts"]),
                        f"{A['change'][i]:.1f}", *(f"{x:.0f}" for x in lv), on_beat.get(i, ""), on_hit.get(i, ""),
                        "" if off is None else f"{off:.0f}", sec or "", word])


def write_summary(path, A, S, info, note, picks, files, near, moments, beat_t, start, F=None, missing=""):
    T, cuts, bands = A["times"], A["cuts"], S["bands"]
    frame = 1 / A["fps"]
    has_sound = len(A["peaks"]) > 0 and sound.db(bands[0]).max() > -60
    gaps = np.diff(T)
    L = [f"# {A['name']}", "",
         f"{clock(T[0])} to {clock(A['end'])} · {info['w']}x{info['h']} · {A['fps']:.2f} fps"
         + (" (uneven frame times)" if len(gaps) and gaps.max() > 1.5 * gaps.min() else "")
         + f" · {len(T)} frames · {len(cuts) + 1} shots" + (" · HDR source, pictures tone-mapped" if info["hdr"] else ""), "",
         "Nobody has listened to this. Numbers are measured; feelings and moods are estimates by models.", ""]

    L += ["## Sound", ""]
    if not has_sound:
        L += ["No sound track." if not info["audio"] else "The sound track is silent.", ""]
    else:
        if S["bpm"]:
            share = len(beat_t) / max(len(S["beats"]), 1)
            L += [f"- **Beat:** steady, {S['bpm']:.1f} BPM (one beat every {60000 / S['bpm']:.0f} ms), clear for {share:.0%} "
                  f"of the video. Half or double that tempo can be just as right."
                  + (" Beat 1 of each bar is a guess (strongest beat, assuming 4 beats per bar)." if S["bar"] else "")]
        else:
            L += ["- **Beat:** no steady beat found. This can be speech, ambience, or music without a clear pulse."]
        if A["words"]:
            talk = np.zeros(bands.shape[1], bool)
            for w in A["words"]:
                talk[int((w["t"] - start - .1) * sound.FPS):int((w["end"] - start + .1) * sound.FPS)] = True
            loud = sound.db(bands[0])
            if (~talk).sum() > sound.FPS and talk.any():
                v, u = np.median(loud[talk]), np.median(loud[~talk])
                L += [f"- **Voice:** heard in {talk.mean():.0%} of the video at about {v:.0f} dB. Between the words the sound "
                      f"stays at {u:.0f} dB" + (", so something (music or ambience) plays under or around it."
                                                if u > -50 else ", so there is little or nothing under it.")]
        L += ["- **Loudness:** " + loud_line(bands), f"- **Words:** {note}.", "", "| # | From | To | Level | Shape | What changed |", "|---|---|---|---|---|---|"]
        L += [f"| {k + 1} | {clock(s['start'])} | {clock(s['end'])} | {s['level']} ({s['db']:.0f} dB) | {s['shape']} | {s['change']} |"
              for k, s in enumerate(A["sections"])]
        L += [""]

    if F:
        L += write_feel(A, F)
    elif missing:
        L += ["## Voice, sounds and mood", "", missing, ""]
    L += ["## Does the picture follow the beat?", ""]
    tol = max(0.05, frame)
    if not cuts:
        L += ["No cuts or transitions found.", ""]
    elif not len(beat_t):
        L += [f"{len(cuts)} shot changes, but no steady beat to compare them with.", ""]
    for name, group in (("shot changes", cuts), ("changes inside a shot", [i for i, w in moments if w.startswith("part")])):
        near = [c for c in group if len(beat_t) and nearest(T[c], beat_t) is not None]
        hit = sum(abs(nearest(T[c], beat_t)) <= tol * 1000 for c in near)
        p = min(1.0, 2 * tol * S["bpm"] / 60) if S["bpm"] else 1
        if near:
            odds = chance(hit, len(near), p)
            verdict = ("yes, far more than luck" if odds < 0.01 else "probably, more than luck would give" if odds < 0.05
                       else "too few cuts to tell" if len(near) < 6 else "no, about what luck would give")
            L += [f"{hit} of {len(near)} {name} land within {tol * 1000:.0f} ms of a beat ({hit / len(near):.0%}). Random timing "
                  f"would manage about {p:.0%}. **Verdict: {verdict}.**", ""]

    L += ["## Shots and their sound", "", "`Beat` = how far the change is from the nearest beat (minus = it comes early). "
          "`Sound at cut` = loudness change from the 0.3 s before to the 0.3 s after.", "",
          "| Shot | Starts with | From | Length | Frames | Beat | Sound at cut | Loudness | Words said |", "|---|---|---|---|---|---|---|---|---|"]
    edge = [0, *cuts, len(T)]
    for k, (a, b) in enumerate(zip(edge, edge[1:])):
        if k == 150:
            L += ["", f"({len(cuts) + 1 - 150} more shots: see frames.csv)"]
            break
        t0, t1 = T[a], T[b] if b < len(T) else A["end"]
        off = nearest(t0, beat_t) if a else None
        jump = sound_between(bands, t0 - start, t0 - start + .3)[0] - sound_between(bands, max(0, t0 - start - .3), t0 - start)[0] \
            if a and has_sound else None
        loud = f"{sound_between(bands, t0 - start, t1 - start)[0]:.0f} dB" if has_sound else ""
        said = " ".join(w["text"] for w in A["words"] if t0 <= w["t"] < t1).strip().replace("|", "/")
        L += [f"| {k + 1} | {A['how'][k - 1] if k else ''} | {clock(t0)} | {t1 - t0:.2f} s | {a}-{b - 1} | " + ("" if off is None else f"{off:+.0f} ms") + " | "
              + ("" if jump is None else f"{jump:+.0f} dB") + f" | {loud} | {said} |"]

    if A["hits"]:
        L += ["", "## Strongest sounds, and what the picture does", "", "| Time | Strength | On the beat | Picture within 70 ms |",
              "|---|---|---|---|"]
        moves = [(T[i], f"{h.split()[0]} to shot {k + 2}") for k, (i, h) in enumerate(zip(cuts, A["how"]))] + \
                [(T[i], what) for i, what in moments]
        for t, s in sorted(sorted(A["hits"], key=lambda h: -h[1])[:20]):
            off = nearest(t, beat_t)
            see = min(((abs(m - t), w) for m, w in moves), default=(9, ""))
            voice = any(w["t"] - .03 <= t < w["end"] for w in A["words"])
            L += [f"| {clock(t)} | {s:.0%}{' (during a word: may be the voice)' if voice else ''} | "
                  + ("" if off is None else "yes" if abs(off) <= 50 else "no") + f" | {see[1] if see[0] <= .07 else 'nothing sudden'} |"]
    quiet = [i for i, _ in moments if not any(abs(T[i] - t) <= .07 for t, _ in A["hits"])]
    if quiet:
        quiet = sorted(sorted(quiet, key=lambda i: -A["change"][i])[:12])
        L += ["", "Sudden picture changes with no strong sound: " + ", ".join(clock(T[i]) for i in quiet) + "."]
    widest = max((T[b] - T[a] for a, b in zip(picks, picks[1:])), default=0)
    L += ["", "## Files", "", f"- `overview.jpg`: the whole video on one page.",
          f"- `sheet_001.jpg` to `sheet_{len(files):03d}.jpg`: {len(picks)} of {len(T)} frames, never more than {widest:.2f} s apart. "
          "Both sides of cuts first, then strong sounds and sudden pictures, then evenly, on the beat where there is one.",
          "- `frames.csv`: every frame with its loudness, bass, mids, highs, beat, hit and word.",
          "- " + ", ".join(f"`{Path(f).name}`" for f, _ in near) + ": `closeup` is the opening second (every 2nd frame) and "
          "the biggest transitions, every single frame. `voice` is one large picture per sentence with its tone.",
          "- For every single frame of any other moment, use `cloud.py look` on this folder."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def look(o):
    folder = Path(o.folder).resolve()
    A = reopen(folder)
    T = A["times"]
    _, _, _, cols, rows = sheets.sheet_plan(A["aspect"], o.size)
    wanted, pages = [], 0
    for span in o.at:
        a, b = map(float, span.split("-"))
        picks = [int(i) for i in np.flatnonzero((T >= a - 1e-3) & (T < b))][::o.step]
        if not picks:
            raise SystemExit(f"No frames between {a} and {b}. The analysed part runs {T[0]:.2f} to {A['end']:.2f} s.")
        wanted.append((f"look_{a:.2f}-{b:.2f}s", picks))
        pages += -(-len(picks) // (cols * rows))
    if pages > o.max_sheets:
        raise SystemExit(f"This would need {pages} sheets (about {pages * 3}k tokens). Ask for shorter moments, skip frames "
                         f"with --step, or allow it with --max-sheets {pages}.")
    for name, picks in wanted:
        files = sheets.draw_sheets(A, picks, after(T, picks[-1], o.step, A["end"]), folder, name, o.size)
        print(f"{len(picks)} frames, {'every frame' if o.step == 1 else f'every {o.step}th frame'}:")
        for f, _ in files:
            print(f"  {f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("analyze", help="measure the whole video and draw the sheets")
    a.add_argument("video")
    a.add_argument("--out", help="folder for the results (default: work/watch/<video name> in the current folder)")
    a.add_argument("--frames", type=int, help="how many frames to draw (default: 2 per second, 48 to 240)")
    a.add_argument("--start", type=float, help="seconds")
    a.add_argument("--end", type=float, help="seconds")
    a.add_argument("--lang", help="language of the voice, e.g. hi, en, mr (default: detect)")
    a.add_argument("--model", help="Whisper size (default: large-v3-turbo; small is quicker)")
    a.add_argument("--no-feel", action="store_true", help="skip tone, feelings, laughter-type sounds and music mood (faster)")
    a.add_argument("--no-words", action="store_true", help="skip the transcript (faster)")
    a.set_defaults(run=analyze)
    l = sub.add_parser("look", help="draw every single frame of a moment")
    l.add_argument("folder")
    l.add_argument("--at", action="append", required=True, help="from-to in seconds, e.g. 12.3-13.1; repeat for more moments")
    l.add_argument("--step", type=int, default=1)
    l.add_argument("--size", type=int, help="picture width in pixels, to read small text")
    l.add_argument("--max-sheets", type=int, default=6)
    l.set_defaults(run=look)
    o = p.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Stopped: this runs on GitHub's machines, never on the laptop. Use cloud.py instead.")
    o.run(o)


if __name__ == "__main__":
    main()
