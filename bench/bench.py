# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "torchaudio", "transformers", "datasets", "soundfile", "librosa", "scikit-learn", "scipy", "numpy", "demucs", "safetensors", "onnxruntime"]
# [tool.uv.sources]
# torch = { index = "cpu" }
# torchaudio = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Which models hear best? Public labelled recordings only."""
import io
import sys
import time
import warnings

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
SR = 16000
say = lambda *a: print("RESULT", *a, flush=True)


def wav(item, sr=SR, most=None):
    y, r = sf.read(io.BytesIO(item["bytes"]), dtype="float32", always_2d=True)
    y = y.mean(1)[: int(most * r) if most else None]
    return librosa.resample(y, orig_sr=r, target_sr=sr) if r != sr else y


def pick(name, split, key, want, each, audio="audio", scan=6000, buffer=1500):
    d = load_dataset(name, split=split, streaming=True).cast_column(audio, Audio(decode=False)).shuffle(seed=3, buffer_size=buffer)
    got = {w: [] for w in want}
    for n, row in enumerate(d):
        k = str(row[key]).lower()
        if k in got and len(got[k]) < each:
            got[k].append(wav(row[audio], most=10))
        if n > scan or all(len(v) >= each for v in got.values()):
            break
    print({k: len(v) for k, v in got.items()}, flush=True)
    return got


def beds(n):
    d = load_dataset("baobaoh/13-dimensions-music-emotions", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    return [np.tile(wav(r["audio"]), 4) for _, r in zip(range(n), d)]


def mix(y, bed, voice_over_db):
    b = bed[: len(y)]
    b = np.pad(b, (0, len(y) - len(b)))
    return y + b * (y.std() / max(b.std(), 1e-6)) * 10 ** (-voice_over_db / 20)


class Odyssey(torch.nn.Module):
    """3loi/SER-Odyssey (MIT), rebuilt here so no downloaded code runs. WavLM, attentive pooling, two layers."""
    def __init__(self, repo):
        super().__init__()
        import json
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import WavLMConfig, WavLMModel
        cfg = json.load(open(hf_hub_download(repo, "config.json")))
        self.labels, self.mean, self.std = [cfg["id2label"][str(i)].lower() for i in range(cfg["num_classes"])], cfg["mean"], cfg["std"]
        self.ssl_model = WavLMModel(WavLMConfig.from_pretrained("microsoft/wavlm-large"))
        self.pool_model = torch.nn.Module()
        self.pool_model.sap_linear = torch.nn.Linear(1024, 1024)
        self.pool_model.attention = torch.nn.Parameter(torch.zeros(1024, 1))
        self.ser_model = torch.nn.Module()
        L = torch.nn
        self.ser_model.fc = L.ModuleList([L.Sequential(L.Linear(2048, 1024), L.LayerNorm(1024), L.ReLU(), L.Dropout(0.5))])
        self.ser_model.out = L.Sequential(L.Linear(1024, cfg["num_classes"]))
        miss = self.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")), strict=False)
        print(repo, "missing", miss.missing_keys[:4], "unexpected", miss.unexpected_keys[:4], flush=True)
        self.eval()

    @torch.inference_mode()
    def __call__(self, y):
        x = self.ssl_model(torch.tensor((y - self.mean) / (self.std + 1e-6), dtype=torch.float32)[None]).last_hidden_state
        w = torch.softmax(torch.tanh(self.pool_model.sap_linear(x)) @ self.pool_model.attention, 1)
        mu = (x * w).sum(1)
        sd = ((x ** 2 * w).sum(1) - mu ** 2).clamp(min=1e-5).sqrt()
        h = self.ser_model.fc[0](torch.cat([mu, sd], 1))
        return dict(zip(self.labels, self.ser_model.out(h)[0].tolist()))


def softmax(d):
    v = np.array(list(d.values()))
    e = np.exp(v - v.max())
    return dict(zip(d, e / e.sum()))


NAMES = {"ang": "anger", "angry": "anger", "hap": "happiness", "happy": "happiness", "sad": "sadness", "neu": "neutral", "fear": "fear",
         "fearful": "fear", "disgust": "disgust", "surprise": "surprise", "surprised": "surprise", "neutral": "neutral", "contempt": "contempt"}


def voice(which):
    if which == "odyssey":
        cat, dim = Odyssey("3loi/SER-Odyssey-Baseline-WavLM-Categorical"), Odyssey("3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes")
        run = lambda y: (softmax(cat(y)), dim(y))
    else:
        from transformers import pipeline
        repo = {"hubert": "superb/hubert-large-superb-er", "whisper": "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"}[which]
        p = pipeline("audio-classification", model=repo)
        run = lambda y: ({r["label"].lower(): r["score"] for r in p({"raw": y, "sampling_rate": SR}, top_k=None)}, None)
    bed = beds(12)
    each = 8 if which == "whisper" else 22
    for lang, split in (("English", "crema_d"), ("Bengali", "subesco")):
        want = ["anger", "happiness", "sadness", "neutral", "fear", "disgust"] + (["surprise"] if split == "subesco" else [])
        got = pick("amu-cai/CAMEO", split, "emotion", want, each)
        for cond in ("clean", "music 10 dB under"):
            t, rows = time.time(), []
            for lab, ys in got.items():
                for k, y in enumerate(ys):
                    c, d = run(y if cond == "clean" else mix(y, bed[k % 12], 10))
                    rows.append((lab, {NAMES.get(a, a): b for a, b in c.items()}, d))
            four = ["anger", "happiness", "sadness", "neutral"]
            r4 = [(l, max(four, key=lambda e: c.get(e, 0)), max(c.get(e, 0) for e in four) / sum(c.get(e, 0) for e in four)) for l, c, _ in rows if l in four]
            acc = np.mean([l == g for l, g, _ in r4])
            sure = sorted(r4, key=lambda r: -r[2])[: len(r4) // 2]
            say(which, lang, cond, f"4-way right {acc:.0%} (luck 25%), when surest half {np.mean([l == g for l, g, _ in sure]):.0%}",
                " ".join(f"{e[:3]} {np.mean([l == g for l, g, _ in r4 if l == e]):.0%}" for e in four), f"{(time.time() - t) / len(rows):.2f} s/clip")
            if d:
                hot = [l in ("anger", "happiness", "fear") for l, _, _ in rows]
                val = [(l == "happiness", d["valence"]) for l, _, d in rows if l not in ("neutral", "surprise")]
                say(which, lang, cond, f"energy AUC (excited against sad/neutral/disgust) {roc_auc_score(hot, [d['arousal'] for _, _, d in rows]):.2f},",
                    f"pleasant AUC (happy against bad feelings) {roc_auc_score([a for a, _ in val], [b for _, b in val]):.2f}")


EVENTS = {"laughter": ["laugh", "giggle", "chuckle", "snicker"], "sigh": ["sigh"], "cough": ["cough"], "sneeze": ["sneeze"],
          "throat clearing": ["throat clearing"], "sniff": ["sniff"], "crying": ["crying", "whimper", "wail"], "clapping": ["clapping", "applause"]}
MOODS = ["happy music", "sad music", "tender music", "exciting music", "angry music", "scary music"]


def tagger(which):
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fx, m = ASTFeatureExtractor.from_pretrained(repo), ASTForAudioClassification.from_pretrained(repo).eval()
    names = [m.config.id2label[i].lower() for i in range(527)]
    if which == "ast":
        @torch.inference_mode()
        def run(y):
            return torch.sigmoid(m(**fx(y, sampling_rate=SR, return_tensors="pt")).logits[0]).numpy()
        return names, run
    import json
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort
    cfg = json.load(open(hf_hub_download("mispeech/ced-base", "config.json")))
    names = [cfg["id2label"][str(i)].lower() for i in range(527)]
    s = ort.InferenceSession(hf_hub_download("mispeech/ced-base", "model.onnx"))
    print([(i.name, i.shape) for i in s.get_inputs()], flush=True)
    return names, lambda y: s.run(None, {"waveform": y[None].astype(np.float32)})[0][0]


def events(which):
    names, run = tagger(which)
    group = {e: [i for i, n in enumerate(names) if any(k in n for k in ks) and "synth" not in n] for e, ks in EVENTS.items()}
    print({e: [names[i] for i in ix] for e, ix in group.items()}, flush=True)
    vs = pick("mteb/vocalsound", "test", "answer", ["laughter", "sigh", "cough", "sneeze", "throat clearing", "sniff"], 25)
    import csv, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    base = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
    fetch = lambda p: urllib.request.urlopen(base + p, timeout=60).read()
    meta = list(csv.DictReader(io.StringIO(fetch("meta/esc50.csv").decode())))
    with ThreadPoolExecutor(8) as pool:
        for e, c in (("crying", "crying_baby"), ("clapping", "clapping")):
            vs[e] = [wav({"bytes": b}) for b in pool.map(fetch, ["audio/" + r["filename"] for r in meta if r["category"] == c][:25])]
    talk = [y for v in pick("amu-cai/CAMEO", "crema_d", "emotion", ["anger", "happiness", "sadness", "neutral"], 25).values() for y in v]
    music = beds(60)
    cut = lambda y, s: y[: int(s * SR)]
    loudest = lambda y, s: y[max(0, int(np.argmax(np.convolve(y ** 2, np.ones(1600), "same"))) - int(s * SR / 2)):][: int(s * SR)]
    for size in (2, 4):
        t = time.time()
        neg = [("speech", run(cut(y, size))) for y in talk] + [("music", run(cut(y, size))) for y in music]
        for cond in ("clean", "under music"):
            out = []
            for e, ys in vs.items():
                s = [run(loudest(y, size) if cond == "clean" else mix(loudest(y, size), music[k % 60], 0)) for k, y in enumerate(ys)]
                p, n = [v[group[e]].max() for v in s], [v[group[e]].max() for _, v in neg]
                th = max(np.percentile(n, 99), 0.05)
                out.append(f"{e}: AUC {roc_auc_score([1] * len(p) + [0] * len(n), p + n):.2f}, found {np.mean(np.array(p) > th):.0%} at {th:.2f}")
            say(which, f"{size} s window", cond, "| found at 1% false alarms |", "; ".join(out), f"[{(time.time() - t):.0f} s]")


def load_dataset_split(name):
    from datasets import get_dataset_split_names
    return get_dataset_split_names(name)[0]


def mood(which):
    d = load_dataset("baobaoh/13-dimensions-music-emotions", split="train", streaming=True).cast_column("audio", Audio(decode=False)).shuffle(seed=5, buffer_size=400)
    rows = [r for _, r in zip(range(260), d)]
    ys = [wav(r["audio"]) for r in rows]
    print("clip length", np.percentile([len(y) / SR for y in ys], [10, 50, 90]), flush=True)
    col = lambda *k: np.array([sum(r[c] for c in r if any(x in c for x in k)) for r in rows])
    truth = {"happy": col("joyful", "euphoric", "amusing"), "sad": col("sad/", "bittersweet"), "calm": col("calm", "dreamy", "tender"),
             "energetic": col("energizing", "exciting"), "tense or scary": col("anxious", "scary", "eerie"), "angry": col("angry", "indignant"),
             "romantic": col("romantic"), "epic": col("triumphant", "proud", "awe")}
    names, run = tagger(which)
    s = np.array([run(np.tile(y, 3)[: 10 * SR]) for y in ys])
    g = lambda n: s[:, names.index(n)]
    from scipy.stats import spearmanr
    def score(name, guess):
        out = []
        for k, v in truth.items():
            if k in guess:
                top = v >= np.percentile(v, 75)
                out.append(f"{k} AUC {roc_auc_score(top, guess[k]):.2f} rho {spearmanr(v, guess[k])[0]:.2f}")
        say(name, "; ".join(out))
    score(which + " mood tags", {"happy": g("happy music"), "sad": g("sad music"), "calm": g("tender music"), "energetic": g("exciting music"), "tense or scary": g("scary music"), "angry": g("angry music")})
    keys = {"happy": "happy music", "sad": "sad music", "calm": "tender music", "energetic": "exciting music", "tense": "scary music", "angry": "angry music"}
    L = np.stack([np.log(np.clip(g(n), 1e-6, 1 - 1e-6) / (1 - np.clip(g(n), 1e-6, 1 - 1e-6))) for n in keys.values()], 1)
    say("logit centre and spread", {k: (round(float(L[:, i].mean()), 2), round(float(L[:, i].std()), 2)) for i, k in enumerate(keys)}, "music tag p5/p50", np.percentile(g("music"), [5, 50]).round(2))
    z = (L - L.mean(0)) / L.std(0)
    T = np.stack([(truth[k if k != "tense" else "tense or scary"]) for k in keys], 1)
    T = (T - T.mean(0)) / T.std(0)
    rank = (-T).argsort(1)
    for th in (-9, 0.5, 1.0, 1.5):
        on = z.max(1) > th
        say(f"mood said when z > {th}: {on.mean():.0%} of clips, first guess is people's first {np.mean(z.argmax(1)[on] == rank[on, 0]):.0%}, in their first two {np.mean([a in r[:2] for a, r in zip(z.argmax(1)[on], rank[on])]):.0%} (luck 17%, 33%)")
    y22 = [librosa.resample(y, orig_sr=SR, target_sr=22050) for y in ys]
    on = np.array([librosa.onset.onset_strength(y=y, sr=22050).mean() for y in y22])
    cent = np.array([librosa.feature.spectral_centroid(y=y, sr=22050).mean() for y in y22])
    score("just busy and bright", {"happy": on, "sad": -on, "calm": -on, "energetic": on, "tense or scary": -cent, "angry": cent})
    return
    from transformers import ClapModel, ClapProcessor
    prompts = {"happy": "happy, joyful, cheerful music", "sad": "sad, melancholic music", "calm": "calm, relaxing, peaceful music", "energetic": "energetic, exciting, upbeat music",
               "tense or scary": "tense, scary, suspenseful music", "angry": "angry, aggressive music", "romantic": "romantic, loving music", "epic": "epic, triumphant, heroic music"}
    for repo in ("laion/larger_clap_music", "laion/larger_clap_music_and_speech", "laion/clap-htsat-unfused"):
        m, p = ClapModel.from_pretrained(repo).eval(), ClapProcessor.from_pretrained(repo)
        y48 = [librosa.resample(np.tile(y, 3)[: 10 * SR], orig_sr=SR, target_sr=48000) for y in ys]
        t = time.time()
        with torch.inference_mode():
            a = torch.cat([unit(m.get_audio_features(**{k: v for k, v in p.feature_extractor(y48[i:i + 8], sampling_rate=48000, return_tensors="pt").items() if k == "input_features"})) for i in range(0, len(ys), 8)])
            tx = unit(m.get_text_features(**p.tokenizer(list(prompts.values()), padding=True, return_tensors="pt")))
        sim = (a @ tx.T).numpy()
        z = (sim - sim.mean(0)) / sim.std(0)
        score(repo, {k: sim[:, i] for i, k in enumerate(prompts)})
        best = np.array(list(prompts))[z.argmax(1)]
        T = np.stack([(truth[k] - truth[k].mean()) / truth[k].std() for k in prompts], 1)
        rank = (-T).argsort(1)
        say(repo, f"top guess is people's first choice {np.mean([list(prompts).index(b) == r[0] for b, r in zip(best, rank)]):.0%}, in their first three {np.mean([list(prompts).index(b) in r[:3] for b, r in zip(best, rank)]):.0%} (luck 12%, 38%)", f"{(time.time() - t) / len(ys):.2f} s/clip")


def unit(x):
    x = getattr(x, "pooler_output", x) if not torch.is_tensor(x) else x
    return x / x.norm(dim=-1, keepdim=True)


def separate():
    sys.path.insert(0, "bench")
    import pitch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    got = pick("amu-cai/CAMEO", "crema_d", "emotion", ["anger", "sadness", "neutral", "happiness"], 8)
    ys, bed = [y for v in got.values() for y in v], beds(32)
    t = np.arange(3 * SR) / SR                                    # made-up voices with a known melody
    err = []
    T0 = time.time()
    for f0, f1 in ((110, 160), (220, 150), (180, 320), (130, 90), (300, 240)):
        f = np.geomspace(f0, f1, len(t))
        y = sum(np.sin(2 * np.pi * np.cumsum(f * h) / SR) / h ** 1.2 for h in range(1, 15)) * 0.1
        p, _ = pitch.track(y)
        true = f[::160][: len(p)]
        err.append(np.median(abs(1200 * np.log2(np.maximum(p, 1) / true))[5:-5]))
    say("pitch, made-up voices: median error in cents", np.round(err, 1))
    m = get_model("htdemucs").eval()

    def voice_only(y):
        z = torch.tensor(librosa.resample(y, orig_sr=SR, target_sr=44100), dtype=torch.float32)
        ref = z.std() + 1e-6
        with torch.inference_mode():
            out = apply_model(m, (z / ref).expand(2, -1)[None], shifts=0, overlap=0.1, num_workers=0)[0] * ref
        return librosa.resample(out[m.sources.index("vocals")].mean(0).numpy(), orig_sr=44100, target_sr=SR)

    minute = np.concatenate([mix(y, b, 6) for y, b in zip(ys, bed)])[: 60 * SR]
    s = time.time()
    voice_only(minute)
    say(f"separating {len(minute) / SR:.0f} s of sound takes {time.time() - s:.0f} s")

    def truth(y):
        p, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, hop_length=160)
        return np.where(v, p, 0)
    ys, bed = ys[:24], bed[:24]
    T = [truth(y) for y in ys]
    conds = {"clean": ys}
    for db in (6, 0):
        conds[f"music {db} dB under"] = [mix(y, b, db) for y, b in zip(ys, bed)]
        conds[f"music {db} dB under, separated"] = [voice_only(z) for z in conds[f"music {db} dB under"]]
    def shape(p):                                                 # how a sentence ends, in semitones against its own middle
        v = p[p > 0]
        if len(v) < 25:
            return None
        s = 12 * np.log2(v)
        return np.median(s), np.median(s[-12:]) - np.median(s), np.percentile(s, 90) - np.percentile(s, 10)
    for novoice, floor in ((0.45, 40), (0.6, 40), (0.6, 30), (0.75, 30)):
        for name, zs in conds.items():
            ok, seen, false, mid, end = [], [], [], [], []
            for z, r in zip(zs, T):
                p, _ = pitch.track(z, novoice, floor)
                n = min(len(p), len(r))
                p, r = p[:n], r[:n]
                both = (p > 0) & (r > 0)
                ok += list(abs(1200 * np.log2(p[both] / r[both])) < 50)
                seen.append(both.sum() / max((r > 0).sum(), 1))
                false.append(((p > 0) & (r == 0)).sum() / max((r == 0).sum(), 1))
                a, b = shape(p), shape(r)
                if a and b:
                    mid.append(abs(a[0] - b[0]) < 1)
                    if abs(b[1]) > 1.5:
                        end.append(np.sign(a[1]) == np.sign(b[1]))
            say(f"novoice {novoice} floor {floor} | {name}: frame right {np.mean(ok):.0%} covers {np.mean(seen):.0%} false {np.mean(false):.0%} | "
                f"sentence: middle pitch right {np.mean(mid):.0%} of {len(mid)}, end up/down right {np.mean(end):.0%} of {len(end)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    t0 = time.time()
    {"voice": lambda: voice(a[1]), "events": lambda: events(a[1]), "mood": lambda: mood(a[1]), "separate": separate}[a[0]]()
    import transformers
    print("versions", torch.__version__, transformers.__version__, np.__version__, f"total {time.time() - t0:.0f} s")
