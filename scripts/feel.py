# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "torch==2.16.0", "torchaudio", "transformers==5.27.1", "demucs==4.0.1", "safetensors",
#                 "huggingface-hub", "onnxruntime"]
# [tool.uv.sources]
# torch = { index = "cpu" }
# torchaudio = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""How it sounds, not only what it says: tone of voice, feeling, laughter-type sounds, mood of the music.

  feel.py SOUND.wav SENTENCES.json OUT.json

Starts at once and splits the voice from everything else. SENTENCES.json may appear later: watch.py writes it when the
words are ready. The models were chosen by test, on public recordings with known answers (branch "bench"):
  voice split   htdemucs (MIT). With loud music the pitch of a sentence is right 70% of the time with it, 24% without.
  feeling       SER-Odyssey, WavLM (MIT). Angry/happy/sad/calm right 62% (English) and 66% (Bengali), luck is 25%.
  sounds, mood  CED-base (Apache 2.0). Finds 88% of laughs, 100% of coughs, crying and clapping, 76% of sighs.
                Its mood guess is people's first choice 48% of the time (luck 17%) and in their first two 77%.
"""
import json
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

import pitch

SR = pitch.RATE                                                  # 16 kHz, what all the listening models want
ODYSSEY = {"kind": ("3loi/SER-Odyssey-Baseline-WavLM-Categorical", "50632bbc8b89cbaa45077f1404601d9776cfe387"),
           "scale": ("3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes", "00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9")}
WAVLM = ("microsoft/wavlm-large", "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c")
CED = ("mispeech/ced-base", "db3e14a8db4c21b56b165261c39649741a900e7f")
FEELINGS = {"angry": "angry", "happy": "happy", "sad": "sad", "neutral": "calm"}      # the four that were tested

# Names as this model spells them. "voice" ones are searched in the split-off voice too, where music cannot hide them.
SOUNDS = {
    "laughter": ("voice", ["laughter", "baby laughter", "giggle", "snicker", "belly laugh", "chuckle"]),
    "crying": ("voice", ["crying", "baby cry", "whimper", "wail"]),
    "sigh": ("voice", ["sigh"]), "cough": ("voice", ["cough"]), "sneeze": ("voice", ["sneeze"]),
    "throat clearing": ("voice", ["throat clearing"]),
    "applause or clapping": ("all", ["applause", "clapping"]),
    "gasp": ("voice", ["gasp"]), "scream": ("voice", ["screaming"]), "shouting": ("voice", ["shout", "yell", "children shouting"]),
    "whispering": ("voice", ["whispering"]), "singing": ("voice", ["singing", "male singing", "female singing", "child singing"]), "cheering": ("all", ["cheering"]),
}
TESTED = ("laughter", "crying", "sigh", "cough", "sneeze", "throat clearing", "applause or clapping")
HEARD, CLEARLY = 0.05, 0.25
SPEECHLIKE = ("speech", "conversation", "narration", "music", "song", "singing", "vocal", "silence", "inside", "outside", "speak", "monologue",
              "sound effect", "television", "radio", "video game")
# How strongly each mood tag usually fires on music (centre and spread, from 260 clips rated by people)
MOODS = {"happy": ("happy music", -9.52, 3.29), "sad": ("sad music", -7.21, 3.51), "calm": ("tender music", -7.34, 3.49),
         "energetic": ("exciting music", -8.64, 4.07), "tense": ("scary music", -7.33, 3.72), "angry": ("angry music", -10.51, 2.98)}


def read_wav(path):
    with wave.open(str(path)) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        y = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return y.reshape(-1, ch).T, rate


def down(y, rate):
    import torchaudio.functional as F
    return F.resample(torch.from_numpy(np.ascontiguousarray(y)), rate, SR).numpy()


def split(y, rate):
    """-> voice and everything else, mono at 16 kHz."""
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    model = get_model("htdemucs").eval()
    x = torch.from_numpy(y if len(y) == 2 else np.repeat(y, 2, 0))
    size = x.std() + 1e-6
    with torch.inference_mode():
        parts = apply_model(model, (x / size)[None], shifts=0, overlap=0.1, num_workers=0)[0] * size
    k = model.sources.index("vocals")
    voice = parts[k].mean(0).numpy()
    return down(voice, rate), down((parts.sum(0) - parts[k]).mean(0).numpy(), rate)


class Odyssey(torch.nn.Module):
    """The published model rebuilt here, so that no downloaded code runs: WavLM, attentive pooling, two layers."""

    def __init__(self, repo, version):
        super().__init__()
        from safetensors.torch import load_file
        from transformers import WavLMConfig, WavLMModel
        cfg = json.loads(Path(hf_hub_download(repo, "config.json", revision=version)).read_text())
        self.labels = [cfg["id2label"][str(i)].lower() for i in range(cfg["num_classes"])]
        self.mean, self.std, L = cfg["mean"], cfg["std"], torch.nn
        self.ssl_model = WavLMModel(WavLMConfig.from_pretrained(WAVLM[0], revision=WAVLM[1]))
        self.pool_model = L.Module()
        self.pool_model.sap_linear, self.pool_model.attention = L.Linear(1024, 1024), L.Parameter(torch.zeros(1024, 1))
        self.ser_model = L.Module()
        self.ser_model.fc = L.ModuleList([L.Sequential(L.Linear(2048, 1024), L.LayerNorm(1024), L.ReLU(), L.Dropout(0.5))])
        self.ser_model.out = L.Sequential(L.Linear(1024, cfg["num_classes"]))
        self.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors", revision=version)))
        self.eval()

    @torch.inference_mode()
    def forward(self, y):
        x = self.ssl_model(torch.tensor((y - self.mean) / (self.std + 1e-6), dtype=torch.float32)[None]).last_hidden_state
        w = torch.softmax(torch.tanh(self.pool_model.sap_linear(x)) @ self.pool_model.attention, 1)
        mu = (x * w).sum(1)
        sd = ((x ** 2 * w).sum(1) - mu ** 2).clamp(min=1e-5).sqrt()
        return dict(zip(self.labels, self.ser_model.out(self.ser_model.fc[0](torch.cat([mu, sd], 1)))[0].tolist()))


class Tagger:
    def __init__(self):
        import onnxruntime as ort
        cfg = json.loads(Path(hf_hub_download(CED[0], "config.json", revision=CED[1])).read_text())
        self.names = [cfg["id2label"][str(i)].lower() for i in range(527)]
        o = ort.SessionOptions()
        o.log_severity_level = 3
        self.run = ort.InferenceSession(hf_hub_download(CED[0], "model.onnx", revision=CED[1]), o)

    def __call__(self, y):
        return self.run.run(None, {"waveform": y[None].astype(np.float32)})[0][0]

    def at(self, *names):
        missing = [n for n in names if n not in self.names]
        if missing:
            raise SystemExit(f"unknown sound names: {missing}")
        return [self.names.index(n) for n in names]


def level(y):
    return float(10 * np.log10(np.mean(y ** 2) + 1e-12)) if len(y) else -120.0


def stretches(voice, dur):
    """Where somebody speaks, when there is no transcript: loud parts of the split-off voice, cut at pauses."""
    hop = SR // 20
    v = np.array([level(voice[i:i + hop]) for i in range(0, len(voice) - hop, hop)])
    if not len(v) or v.max() < -45:
        return []
    on = v > max(v.max() - 25, -48)
    out, a, gap = [], None, 0
    for i, o in enumerate(np.r_[on, np.zeros(9, bool)]):
        if o:
            a, gap = (i if a is None else a), 0
            if i - a > 160:
                out.append((a, i))
                a = None
        elif a is not None:
            gap += 1
            if gap > 8:
                out.append((a, i - gap + 1))
                a = None
    return [dict(t=a / 20, end=b / 20, text="") for a, b in out if b - a >= 12]


def words_of(sentence):
    if not sentence["text"]:
        return None
    # letters per second: works for Hindi and English alike, where counting words would not
    return round(len([c for c in sentence["text"] if c.isalpha()]) / max(sentence["end"] - sentence["t"], 0.3), 1)


def find_sounds(tag, mix, voice):
    size, hop, found = 2 * SR, SR, []
    groups = {k: (place, tag.at(*names)) for k, (place, names) in SOUNDS.items()}
    other = [i for i, n in enumerate(tag.names) if not any(w in n for w in SPEECHLIKE) and
             not any(i in ix for _, ix in groups.values())]
    around = {}
    for a in range(0, max(1, len(mix) - SR // 2), hop):
        m, v = mix[a:a + size], voice[a:a + size]
        if level(m) < -60:
            continue
        s = tag(np.pad(m, (0, size - len(m))))
        sv = tag(np.pad(v, (0, size - len(v)))) if level(v) > -50 else s * 0
        for name, (place, ix) in groups.items():
            score = float(max(s[ix].max(), sv[ix].max() if place == "voice" else 0))
            if score >= (HEARD if name in TESTED else CLEARLY):
                w = mix if s[ix].max() >= sv[ix].max() else voice
                found.append((name, a / SR, score, w))
        for i in other:
            if s[i] > 0.3:
                around.setdefault(tag.names[i], []).append((a / SR, float(s[i])))
    merged = []
    for name, t, score, w in sorted(found, key=lambda f: (f[0], f[1])):
        last = merged[-1] if merged else None
        if last and last["what"] == name and t - last["end"] < 0.5:
            last["end"], last["score"] = t + 2, max(last["score"], score)
        else:
            merged.append(dict(what=name, t=t, end=t + 2.0, score=score, tested=name in TESTED))
    for e in merged:                                             # the loudest half second is where it most likely sits
        part = mix[int(e["t"] * SR):int(e["end"] * SR)]
        box = np.convolve(part ** 2, np.ones(SR // 2), "same")
        e["at"] = round(e["t"] + float(np.argmax(box)) / SR, 1)
        e["score"] = round(e["score"], 2)
    return sorted(merged, key=lambda e: e["t"]), [dict(what=k, times=[t for t, _ in v][:12], score=round(max(s for _, s in v), 2))
                                                  for k, v in sorted(around.items(), key=lambda kv: -len(kv[1]))[:8]]


def music_mood(tag, rest, mix):
    """Mood of the music every 5 s, against how music usually scores."""
    size, out = 10 * SR, []
    ix = {k: tag.at(n)[0] for k, (n, _, _) in MOODS.items()}
    music = tag.at("music")[0]
    for a in range(0, max(1, len(rest) - 2 * SR), 5 * SR):
        y, m = rest[a:a + size], mix[a:a + size]
        there = level(y) > -50 and level(y) > level(m) - 30
        s = tag(np.pad(y, (0, size - len(y)))) if there else None
        if not there or s[music] < 0.25:
            out.append(dict(t=a / SR, end=min((a + 5 * SR), len(rest)) / SR, music=False))
            continue
        z = {k: float((np.log(np.clip(s[i], 1e-6, 1 - 1e-6) / (1 - np.clip(s[i], 1e-6, 1 - 1e-6))) - MOODS[k][1]) / MOODS[k][2]) for k, i in ix.items()}
        out.append(dict(t=a / SR, end=min((a + 5 * SR), len(rest)) / SR, music=True, sure=round(float(s[music]), 2),
                        under=round(level(m) - level(y), 1), mood={k: round(v, 2) for k, v in z.items()}))
    return out


def main():
    src, sentences, out = map(Path, sys.argv[1:4])
    t0 = time.time()
    lap = lambda s: print(f"feel: {s} {time.time() - t0:.0f} s", flush=True)
    models = {}
    get = threading.Thread(target=lambda: models.update({k: Odyssey(*v) for k, v in ODYSSEY.items()} | {"tag": Tagger()}))
    get.start()                                                  # download while the voice is being split off
    y, rate = read_wav(src)
    dur = y.shape[1] / rate
    mix = down(y.mean(0), rate)
    voice, rest = split(y, rate)
    lap("split")
    p, clear = pitch.track(voice) if level(voice) > -55 else (np.zeros(max(1, len(voice) // pitch.STEP)), None)
    get.join()
    lap("models ready")
    sounds, around = find_sounds(models["tag"], mix, voice)
    mood = music_mood(models["tag"], rest, mix)
    lap("sounds and mood")
    while not sentences.exists() and time.time() - t0 < 3000:
        time.sleep(0.2)
    said = json.loads(sentences.read_text(encoding="utf-8")) or stretches(voice, dur)
    for s in said:
        part = voice[int(s["t"] * SR):int(s["end"] * SR)][:15 * SR]
        s |= pitch.tone(p, s["t"], s["end"]) | dict(speed=words_of(s), loud=round(level(part), 1))
        if len(part) < 0.6 * SR or level(part) < -50:
            continue
        kind, scale = models["kind"](part), models["scale"](part)
        four = np.array([kind[k] for k in FEELINGS])
        share = np.exp(four - four.max())
        share /= share.sum()
        s |= dict(energy=round(scale["arousal"], 3), pleasant=round(scale["valence"], 3),
                  feeling={n: round(float(x), 2) for n, x in zip(FEELINGS.values(), share)})
    lap("feelings")
    out.write_text(json.dumps(dict(said=said, sounds=sounds, around=around, mood=mood, pitch=[round(float(x)) for x in p],
                                   step=pitch.STEP / SR, voice_level=round(level(voice), 1)), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
