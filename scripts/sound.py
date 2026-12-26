"""Measure the sound of a video: loudness, bands, hits, beats, sections, words. numpy only."""
import subprocess

import numpy as np

SR, HOP, WIN = 22050, 256, 1024          # one measurement every 11.6 ms
FPS = SR / HOP
PEAK_STEP = 64                           # drawing envelope: one value every 2.9 ms
ONSET_LAG = 0.008                        # a hit shows up this much early in the measurement (selftest.py checks it)
FLOOR = -70.0
# How well the pulse repeats (0 to 1). Measured on known sounds: drums under a loud voice 0.36+, plucked melody 0.97,
# speech, noise and random hits 0.08 or less over a whole clip and up to 0.23 within 8 seconds.
STEADY, STEADY_NEAR = 0.18, 0.28


def load(src, start=0.0, dur=None):
    """Mono samples where sample 0 is video time 0 (late or early audio tracks stay in place)."""
    cut = (["-ss", str(start)] if start else []) + (["-t", str(dur)] if dur else [])
    raw = subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", str(src), "-map", "0:a:0", "-vn", "-ac", "1",
                          "-ar", str(SR), "-af", "aresample=async=1:first_pts=0", "-f", "f32le", "-"],
                         capture_output=True)
    if raw.returncode:
        raise SystemExit("ffmpeg could not read the sound: " + raw.stderr.decode(errors="replace")[-400:])
    return np.frombuffer(raw.stdout, np.float32)


def db(power):
    return np.maximum(10 * np.log10(np.maximum(power, 1e-12)), FLOOR)


def spectra(y):
    """Power per hop for total/bass/mid/high, and the onset curve (how suddenly new sound appears)."""
    n = len(y) // HOP + 1
    pad = np.pad(y, (WIN // 2, WIN // 2 + HOP))
    win = np.hanning(WIN).astype(np.float32)
    freq = np.fft.rfftfreq(WIN, 1 / SR)
    edges = np.geomspace(40, 10000, 42)
    bank = np.array([np.clip(np.minimum((freq - a) / (b - a), (c - freq) / (c - b)), 0, None)
                     for a, b, c in zip(edges[:-2], edges[1:-1], edges[2:])], np.float32)
    for row, centre in zip(bank, edges[1:-1]):
        if not row.any():
            row[np.argmin(abs(freq - centre))] = 1
    masks = [(freq >= 20), (freq >= 20) & (freq < 150), (freq >= 150) & (freq < 2000), (freq >= 2000)]
    scale = 2 / (win ** 2).sum() / WIN
    bands, mel = np.zeros((4, n), np.float32), np.zeros((40, n), np.float32)
    for a in range(0, n, 4096):          # in pieces, so an hour of sound does not fill the memory
        at = np.arange(a, min(a + 4096, n))
        seg = np.stack([pad[i * HOP:i * HOP + WIN] for i in at])
        p = (abs(np.fft.rfft(seg * win, axis=1)) ** 2 * scale).astype(np.float32)
        for k, m in enumerate(masks):
            bands[k, at] = p[:, m].sum(1)
        mel[:, at] = bank @ p.T
    logm = 10 * np.log10(np.maximum(mel, 1e-10))
    logm = np.maximum(logm, logm.max() - 70)
    flux = np.concatenate([[0], np.maximum(np.diff(logm, axis=1), 0).mean(0)])
    k = int(0.4 * FPS)
    local = np.convolve(np.pad(flux, k // 2, mode="edge"), np.ones(k) / k, "same")[k // 2:k // 2 + n]
    env = np.maximum(flux - local, 0)
    return bands, (env / env.std() if env.std() > 1e-6 else env * 0)


def autocorr(x):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(abs(f) ** 2)[:len(x)]
    # divide by the overlap so long lags are not marked down on short clips
    return ac / (ac[0] + 1e-9) * len(x) / np.maximum(len(x) - np.arange(len(x)), len(x) / 4)


def find_beats(env):
    """Tempo by autocorrelation, beats by dynamic programming (Ellis 2007). -> times, bpm, steadiness per beat."""
    lo, hi = int(FPS * 60 / 200), int(FPS * 60 / 55)
    if len(env) < hi * 4 or not env.any():
        return np.array([]), None, np.array([])
    smooth = np.convolve(env, np.hanning(7) / np.hanning(7).sum(), "same")
    ac = autocorr(smooth)
    lags = np.arange(lo, hi + 1)
    comb = ac[lags] + 0.5 * np.interp(2 * lags, np.arange(len(ac)), ac)
    prior = np.exp(-0.5 * (np.log2(60 * FPS / lags / 120) / 0.9) ** 2)
    i = int(np.argmax(comb * prior))
    period = float(lags[i])
    if 0 < i < len(lags) - 1:
        a, b, c = (comb * prior)[i - 1:i + 2]
        period += 0.5 * (a - c) / (a - 2 * b + c + 1e-12)

    n, score, back = len(smooth), smooth.copy(), np.full(len(smooth), -1)
    step = np.arange(int(round(period / 2)), int(round(period * 2)) + 1)
    cost = -100 * np.log(step / period) ** 2
    for t in range(step[0], n):
        s = step[step <= t]
        prev = score[t - s] + cost[:len(s)]
        j = int(np.argmax(prev))
        if prev[j] > 0:
            score[t] += prev[j]
            back[t] = t - s[j]
    t = n - int(period) + int(np.argmax(score[-int(period):]))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    beats = np.array(beats[::-1])

    # Steadiness around each beat: does the onset curve repeat one beat (or two) later, within 8 s?
    half, steady = int(4 * FPS), []
    for b in beats:
        part = smooth[max(0, b - half):b + half]
        a = autocorr(part)
        near = [a[int(m * period) - 2:int(m * period) + 4].max() for m in (1, 2, 4) if m * period + 4 < len(part) * .75]
        steady.append(max(near) if part.any() and near else 0)
    steady = np.array(steady)
    times = beats / FPS + ONSET_LAG
    whole = max(ac[int(m * period) - 2:int(m * period) + 4].max() for m in (1, 2, 4) if m * period + 4 < len(ac))
    good = steady >= STEADY_NEAR
    edge = np.flatnonzero(np.diff(np.r_[0, good, 0]))    # music may fill only part of the video: ask for 12 in a row
    run = max((b - a for a, b in zip(edge[::2], edge[1::2])), default=0)
    if whole < STEADY and run < 12:
        return times, None, steady * 0
    bpm = None
    if good.sum() >= 8:
        gaps = np.diff(times)[good[1:] & good[:-1]]
        gaps = gaps[abs(gaps - np.median(gaps)) < 0.15 * np.median(gaps)]
        bpm = 60 / gaps.mean() if len(gaps) else None
    return times, bpm, steady


def find_hits(env, limit):
    """The strongest sudden sounds: drum hits, whooshes landing, pops, hard consonants."""
    if not env.any():
        return []
    peak = np.flatnonzero((env[1:-1] >= env[:-2]) & (env[1:-1] > env[2:])) + 1
    top = np.sort(env[peak])[-3:].mean() if len(peak) else 0
    kept = []
    for i in peak[np.argsort(-env[peak])]:
        if env[i] < 0.45 * top or len(kept) >= limit:
            break
        if all(abs(i - j) > 0.12 * FPS for j, _ in kept):
            kept.append((i, float(min(env[i] / top, 1))))
    return sorted((i / FPS + ONSET_LAG, s) for i, s in kept)


def find_sections(bands, dur):
    """Places where the sound clearly changes: 3 s before against 3 s after, 5 dB or more in some band."""
    names = ("overall", "bass", "mids", "highs")
    mean = lambda a, b: db(bands[:, int(a * FPS):max(int(a * FPS) + 1, int(b * FPS))].mean(1))
    def jump(before, after):             # ignore a band nobody hears: 15 dB under the whole mix, or near silence
        heard = np.maximum(before, after) > max(max(before[0], after[0]) - 15, -55)
        return (after - before) * heard

    grid = np.arange(1, dur - 1, 0.1)
    change = np.array([abs(jump(mean(max(0, t - 3), t), mean(t, min(dur, t + 3)))).max() for t in grid])
    marks = []
    for i in np.argsort(-change):
        if change[i] < 5:
            break
        # only true peaks: the slope beside a big change is not a second change
        if change[i] >= change[max(0, i - 10):i + 11].max() and all(abs(grid[i] - m) >= 2.5 for m in marks):
            marks.append(float(grid[i]))
    edges = [0.0, *sorted(marks), dur]
    levels = [mean(a, b) for a, b in zip(edges, edges[1:])]
    loudest = max(l[0] for l in levels)
    out = []
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        gap = loudest - levels[k][0]
        name = "silent" if levels[k][0] < -55 else "loud" if gap < 3 else "medium" if gap < 9 else "quiet"
        third = (b - a) / 3
        slope = float((mean(b - third, b) - mean(a, a + third))[0]) if b - a > 3 else 0
        shape = "rising" if slope > 3 else "falling" if slope < -3 else "level"
        if k:
            d = jump(levels[k - 1], levels[k])
            what = ", ".join(f"{names[j]} {d[j]:+.0f} dB" for j in np.argsort(-abs(d))[:2] if abs(d[j]) >= 2) or "small change"
        else:
            what = "start"
        out.append(dict(start=a, end=b, level=name, shape=shape, db=round(float(levels[k][0]), 1), change=what))
    return out


def find_words(y, lang=None, size=None):
    """Spoken or sung words with times. Whisper runs on this machine: the sound is not sent anywhere."""
    from faster_whisper import WhisperModel
    size = size or "large-v3-turbo"
    try:
        words, note = transcribe(WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=4), y, lang)
        return words, f"{note}, Whisper {size}" if words else note
    except Exception as e:
        return [], f"NO TRANSCRIPT, it failed ({type(e).__name__}: {str(e)[:120]}). Speech may still be there"


def transcribe(model, y, lang):
    n = int(len(y) * 16000 / SR)
    y16 = np.interp(np.arange(n) * SR / 16000, np.arange(len(y)), y).astype(np.float32)
    segs, info = model.transcribe(y16, language=lang, word_timestamps=True, vad_filter=True, beam_size=1,
                                  condition_on_previous_text=False)
    words = [dict(t=w.start, end=w.end, text=w.word.strip(), p=round(w.probability, 2))
             for s in segs if s.no_speech_prob < 0.7 for w in s.words]
    if not words:
        return [], "no speech or sung words found"
    return words, f"{len(words)} words, language {info.language} ({info.language_probability:.0%} sure), machine transcript"


def analyse(y, dur):
    y = np.pad(y, (0, max(0, int(dur * SR) - len(y))))[:max(1, int(dur * SR))]
    bands, env = spectra(y)
    times, bpm, steady = find_beats(env)
    beats = [dict(t=float(t), sure=bool(s >= STEADY_NEAR)) for t, s in zip(times, steady)]
    bar = None
    if bpm:                              # guess where "1" falls: the beat of four that carries most bass
        low = np.maximum(np.diff(db(bands[1]), prepend=FLOOR), 0) + 2 * env
        at = np.clip((times * FPS).astype(int), 2, len(low) - 3)
        punch = np.array([low[a - 2:a + 3].max() for a in at])
        four = [np.mean(punch[p::4]) for p in range(4)]
        first, rest = int(np.argmax(four)), sorted(four)[-2]
        if four[first] > 1.15 * rest:
            bar = first
            for k, b in enumerate(beats):
                b["n"] = (k - first) % 4 + 1
    m = len(y) // PEAK_STEP
    return dict(bands=bands, env=env, peaks=abs(y[:m * PEAK_STEP]).reshape(m, PEAK_STEP).max(1),
                beats=beats if bpm else [], bpm=bpm, bar=bar is not None,
                steady=float(np.median(steady)) if len(steady) else 0.0,
                hits=find_hits(env, limit=max(8, int(dur * 1.5))), sections=find_sections(bands, dur))
