"""Draw contact sheets: each picture with the sound that plays from it until the next picture."""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from sound import PEAK_STEP, SR

BG, PANEL, INK, DIM = (18, 18, 20), (32, 33, 37), (240, 240, 240), (150, 152, 158)
WAVE, BEAT, HIT, CUT, TALK = (70, 190, 170), (255, 214, 64), (255, 132, 50), (255, 70, 80), (110, 160, 255)
TONE = (255, 140, 225)


def font(size):
    for f in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def words_font(text, size):
    """Hindi and Marathi need their own letters and a shaping engine; without them, say where the words are."""
    if not any(0x900 <= ord(c) < 0x980 for c in text):
        return (None, "(words: see SUMMARY.md)") if any(ord(c) > 0x24F and not 0x2000 <= ord(c) < 0x2070 for c in text) else (font(size), text)
    if features.check("raqm"):
        for f in ("Lohit-Devanagari.ttf", "NotoSansDevanagari-Regular.ttf"):
            try:
                return ImageFont.truetype(f, size + 1), text
            except OSError:
                pass
    return None, "(words: see SUMMARY.md)"


def clock(t):
    return f"{int(t // 60)}:{t % 60:06.3f}"


def grab(proxy, wanted):
    """Pictures by frame number, read in order (exact, unlike seeking)."""
    cap, out, last = cv2.VideoCapture(str(proxy)), {}, max(wanted)
    wanted = set(wanted)
    for i in range(last + 1):
        if not cap.grab():
            break
        if i in wanted:
            out[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
    cap.release()
    return out


def level(peaks, top):
    return np.sqrt(np.clip(peaks / max(top, 1e-6), 0, 1))


def lane(d, box, a, b, A):
    """Sound between times a and b, stretched over the width of the box."""
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=PANEL)
    w, mid, h, off = x1 - x0, (y0 + y1) / 2, (y1 - y0) / 2 - 2, A["offset"]
    px = lambda t: x0 + (t - a) / max(b - a, 1e-6) * w
    pk = A["peaks"]
    if len(pk):
        edge = np.linspace((a - off) * SR / PEAK_STEP, (b - off) * SR / PEAK_STEP, w + 1).astype(int).clip(0, len(pk) - 1)
        for i in range(w):
            v = level(pk[edge[i]:max(edge[i] + 1, edge[i + 1])].max(), A["top"]) * h
            if v > 0.5:
                d.line((x0 + i, mid - v, x0 + i, mid + v), fill=WAVE)
    for s in A["words"]:
        if s["end"] > a and s["t"] < b:
            d.rectangle((max(x0, px(s["t"])), y1 - 3, min(x1, px(s["end"])), y1), fill=TALK)
    tone, mid = A.get("pitch"), A.get("voice_hz")
    if tone is not None and len(tone) and mid:                   # one octave up or down from this voice's middle
        last = None
        for i in range(w):
            j = int((a + (i + 0.5) / w * (b - a) - off) / A["pitch_step"])
            hz = tone[j] if 0 <= j < len(tone) else 0
            spot = (x0 + i, (y0 + y1) / 2 - max(-1, min(1, np.log2(hz / mid))) * ((y1 - y0) / 2 - 4)) if hz > 0 else None
            if spot and last and abs(spot[1] - last[1]) < 14:
                d.line((*last, *spot), fill=TONE, width=2)
            last = spot
    for k in A["beats"]:
        if a <= k["t"] < b and k["sure"]:
            x = px(k["t"])
            d.line((x, y0, x, y1), fill=BEAT, width=3 if k.get("n") == 1 else 1)
    for t, s in A["hits"]:
        if a <= t < b:
            x, r = px(t), 3 + 4 * s
            d.polygon((x - r, y0, x + r, y0, x, y0 + 2 * r), fill=HIT)


def sheet_plan(aspect, size=None):
    cw = size or (188 if aspect < 0.8 else 250 if aspect < 1.2 else 372)
    ih = int(round(cw / aspect))
    ch = ih + 20 + 48 + 18 + 8
    cols = max(1, 1544 // (cw + 6))
    return cw, ih, ch, cols, max(1, 1510 // ch)


def draw_sheets(A, picks, end, out, prefix, size=None):
    """picks: frame numbers in order. Returns the files written."""
    T, tags = A["times"], A["tags"]
    cuts = {c: h.upper() if h == "cut" else h.split()[0] for c, h in zip(A["cuts"], A["how"])}
    cw, ih, ch, cols, rows = sheet_plan(A["aspect"], size)
    per, f, small = cols * rows, font(13), font(12)
    pics, files = grab(A["proxy"], picks), []
    pages = [picks[i:i + per] for i in range(0, len(picks), per)]
    for p, page in enumerate(pages):
        used = -(-len(page) // cols)
        im = Image.new("RGB", (cols * (cw + 6) + 6, used * ch + 30), BG)
        d = ImageDraw.Draw(im)
        after = pages[p + 1][0] if p + 1 < len(pages) else None
        stop = T[after] if after is not None else end
        d.text((8, 6), f"{prefix} {p + 1}/{len(pages)}   {clock(T[page[0]])} to {clock(stop)}", font=f, fill=INK)
        x = 300
        for word, col in (("strip = sound from this picture until the next one", DIM), ("beat (thick = 1 of bar)", BEAT),
                          ("hit", HIT), ("cut / transition", CUT), ("voice", TALK), ("tone of voice", TONE)):
            d.text((x, 6), word, font=f, fill=col)
            x += d.textlength(word, font=f) + 22
        for k, i in enumerate(page):
            x, y = 6 + (k % cols) * (cw + 6), 30 + (k // cols) * ch
            a = T[i]
            b = T[page[k + 1]] if k + 1 < len(page) else stop
            if i in pics:
                im.paste(Image.fromarray(cv2.resize(pics[i], (cw, ih), interpolation=cv2.INTER_AREA)), (x, y + 20))
            if i in cuts:
                d.rectangle((x - 3, y, x - 1, y + ch - 6), fill=CUT)
            d.text((x, y + 2), f"{clock(a)} f{i}", font=small, fill=INK)
            rx = x + cw
            for tag in filter(None, [(cuts[i], CUT) if i in cuts else None, *tags.get(i, [])]):
                word, col = tag
                rx -= d.textlength(word, font=small) + 4
                if rx < x + 86:
                    break
                d.text((rx, y + 2), word, font=small, fill=col)
            lane(d, (x, y + 20 + ih + 2, x + cw, y + 20 + ih + 48), a, b, A)
            said = " ".join(s["text"] for s in A["words"] if a <= s["t"] < b).strip()
            wf, said = words_font(said, 12)
            wf = wf or small
            gap = f"+{b - a:.2f}s"
            room = cw - d.textlength(gap, font=small) - 8
            while said and d.textlength(said, font=wf) > room:
                said = said[:-2].rstrip(" .") + "." if len(said) > 3 else ""
            d.text((x, y + 20 + ih + 50), said, font=wf, fill=TALK)
            d.text((x + cw - d.textlength(gap, font=small), y + 20 + ih + 50), gap, font=small, fill=DIM)
        path = os.path.join(out, f"{prefix}_{p + 1:03d}.jpg")
        im.save(path, quality=88)
        files.append((path, im.size))
    return files


def wrap(d, text, f, width, lines):
    out, line = [], ""
    for word in text.split():
        if line and d.textlength(f"{line} {word}", font=f) > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    out.append(line)
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][:-3] + "..."
    return out


def draw_voices(A, rows, out):
    """One large picture per sentence, so the face can be read together with the tone. rows: [(frame, sentence, lines)]"""
    wide = A["aspect"] >= 1
    cw = 500 if wide else 372
    ih, strip = int(round(cw / A["aspect"])), 84
    ch, cols = ih + 20 + strip + 118, max(1, 1544 // (cw + 8))
    per = cols * max(1, 1560 // ch)
    pics, files, f, small = grab(A["proxy"], [r[0] for r in rows]), [], font(15), font(13)
    for p in range(0, len(rows), per):
        page = rows[p:p + per]
        im = Image.new("RGB", (cols * (cw + 8) + 8, -(-len(page) // cols) * ch + 26), BG)
        d = ImageDraw.Draw(im)
        x = 8
        for word, col in (("one picture per sentence, at its strongest moment; the strip is the whole sentence", DIM), ("tone of voice (middle = this voice's usual)", TONE),
                          ("loudness", WAVE), ("hit", HIT), ("beat", BEAT)):
            d.text((x, 4), word, font=small, fill=col)
            x += d.textlength(word, font=small) + 20
        for k, (i, s, lines) in enumerate(page):
            x, y = 8 + (k % cols) * (cw + 8), 26 + (k // cols) * ch
            d.text((x, y + 1), f"{clock(s['t'])} to {clock(s['end'])}   picture {clock(A['times'][i])} f{i}", font=small, fill=INK)
            if i in pics:
                im.paste(Image.fromarray(cv2.resize(pics[i], (cw, ih), interpolation=cv2.INTER_AREA)), (x, y + 20))
            y += 22 + ih
            lane(d, (x, y, x + cw, y + strip), s["t"], s["end"], A)
            px = x + (A["times"][i] - s["t"]) / max(s["end"] - s["t"], 1e-6) * cw
            d.line((px, y, px, y + strip), fill=INK, width=1)
            wf, text = words_font(s["text"], 14)
            y += strip + 4
            for line in wrap(d, text, wf or f, cw, 2):
                d.text((x, y), line, font=wf or f, fill=TALK)
                y += 19
            for line in [part for l in lines for part in wrap(d, l, small, cw - 6, 2)]:
                d.text((x, y), line, font=small, fill=TONE)
                y += 17
        path = os.path.join(out, f"voice_{p // per + 1:03d}.jpg")
        im.save(path, quality=88)
        files.append((path, im.size))
    return files


def draw_overview(A, end, path):
    """The whole video on one page: filmstrip, picture change, sound, bands, beats."""
    W, L, f = 1540, 70, font(13)
    start = A["times"][0]
    n = max(6, int((W - L) / (64 if A["aspect"] < 0.8 else 130)))
    T = np.array(A["times"])
    at = [int(np.argmin(abs(T - (start + (k + 0.5) / n * (end - start))))) for k in range(n)]
    tw = (W - L) // n
    th = int(tw / A["aspect"])
    H = 26 + th + 70 + 110 + 3 * 26 + 44
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    px = lambda t: L + (t - start) / (end - start) * (W - L - 4)
    pics = grab(A["proxy"], at)
    for k, i in enumerate(at):
        if i in pics:
            im.paste(Image.fromarray(cv2.resize(pics[i], (tw - 2, th), interpolation=cv2.INTER_AREA)), (L + k * tw, 22))
    y = 26 + th
    d.text((6, y + 20), "picture\nchange", font=f, fill=DIM)
    ch = np.array(A["change"])
    top = max(np.percentile(ch, 99), 1)
    for t, v in zip(T, ch):
        d.line((px(t), y + 62, px(t), y + 62 - min(v / top, 1) * 54), fill=DIM)
    for c in A["cuts"]:
        d.line((px(T[c]), y, px(T[c]), y + 62), fill=CUT, width=2)
    y += 70
    d.text((6, y + 40), "sound", font=f, fill=DIM)
    lane(d, (L, y, W - 4, y + 104), start, end, dict(A, beats=A["beats"] if end - start < 100 else []))
    for s in A["sections"][1:]:
        d.line((px(s["start"]), y - 4, px(s["start"]), y + 108), fill=INK, width=2)
    for s in A["sections"]:
        d.text((px(s["start"]) + 4, y + 1), s["level"], font=f, fill=INK)
    y += 110
    for k, name in ((3, "highs"), (2, "mids"), (1, "bass")):
        d.text((6, y + 4), name, font=f, fill=DIM)
        row = A["band_db"][k]
        if len(row):
            lo, hi = max(row.max() - 36, -70), row.max()
            idx = np.linspace(0, len(row) - 1, W - L - 4 + 1).astype(int)
            for i in range(W - L - 4):
                v = np.clip((row[idx[i]:max(idx[i] + 1, idx[i + 1])].max() - lo) / max(hi - lo, 1), 0, 1)
                d.line((L + i, y, L + i, y + 22), fill=tuple(int(c * v + p * (1 - v)) for c, p in zip(WAVE, PANEL)))
        y += 26
    step = next(s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600) if (end - start) / s <= 16)
    for t in np.arange(np.ceil(start / step) * step, end, step):
        d.line((px(t), y, px(t), y + 6), fill=INK)
        d.text((px(t) + 3, y + 4), f"{int(t // 60)}:{int(t % 60):02d}", font=f, fill=INK)
    d.text((8, 3), "whole video: red = cut, white = the sound changes, yellow = beat, orange = strong hit, blue = voice, pink = tone of voice", font=f, fill=DIM)
    im.save(path, quality=90)
    return im.size
