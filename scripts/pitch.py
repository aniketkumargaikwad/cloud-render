"""Pitch of a voice, numpy only: normalised autocorrelation (McLeod 2005), then the smoothest path through the candidates."""
import numpy as np

RATE, STEP, WINDOW, LOW, HIGH = 16000, 160, 1024, 70, 500


def track(y, novoice=0.45, floor=40):
    """y at 16 kHz -> pitch in Hz every 10 ms (0 = no voice there), and how clear it is (0 to 1)."""
    n = max(1, len(y) // STEP)
    pad = np.pad(y.astype(np.float64), (WINDOW // 2, WINDOW))
    f = np.stack([pad[i * STEP:i * STEP + WINDOW] for i in range(n)])
    f = f - f.mean(1, keepdims=True)
    spec = np.fft.rfft(f, 2 * WINDOW, axis=1)
    ac = np.fft.irfft(abs(spec) ** 2, axis=1)[:, :WINDOW]
    sq = np.cumsum(f ** 2, axis=1)
    tot, lag = sq[:, -1:], np.arange(WINDOW)
    head = sq[:, WINDOW - 1 - lag]                               # energy of the part that overlaps
    tail = tot - np.concatenate([np.zeros((n, 1)), sq[:, :-1]], 1)
    m = head + tail
    nsdf = 2 * ac / np.maximum(m, 1e-9)
    lo, hi = RATE // HIGH, RATE // LOW
    k = 6
    hz, clear = np.zeros((n, k)), np.zeros((n, k))
    seg = nsdf[:, lo - 1:hi + 2]
    peak = (seg[:, 1:-1] > seg[:, :-2]) & (seg[:, 1:-1] >= seg[:, 2:]) & (seg[:, 1:-1] > 0.3)
    for t in range(n):
        at = np.flatnonzero(peak[t]) + 1
        if len(at):
            at = at[np.argsort(-seg[t, at])[:k]]
            a, b, c = seg[t, at - 1], seg[t, at], seg[t, at + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c - 1e-12)
            hz[t, :len(at)] = RATE / (at + lo - 1 + shift)
            clear[t, :len(at)] = np.minimum(b, 1)
    loud = 10 * np.log10(tot[:, 0] / WINDOW + 1e-12)
    quiet = loud < max(loud.max() - floor, -65)
    # path: prefer clear and high candidates (a low one is often an octave error), small jumps, and allow "no voice"
    cost = np.where(hz > 0, 1 - clear + 0.03 * np.log2(HIGH / np.maximum(hz, 1)), 9.0)
    cost = np.concatenate([cost, np.full((n, 1), novoice)], 1)      # last column: no voice
    cost[quiet, :-1] = 9
    oct_ = np.log2(np.maximum(hz, 1))
    best, back = cost[0].copy(), np.zeros((n, k + 1), int)
    for t in range(1, n):
        jump = np.full((k + 1, k + 1), 0.14)
        jump[:k, :k] = 0.35 * abs(oct_[t][:, None] - oct_[t - 1][None])
        jump[k, k] = 0
        total = best[None] + jump
        back[t] = total.argmin(1)
        best = total.min(1) + cost[t]
    path = np.zeros(n, int)
    path[-1] = best.argmin()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    voiced = path < k
    i = np.arange(n)
    p = np.minimum(path, k - 1)
    return np.where(voiced, hz[i, p], 0), np.where(voiced, clear[i, p], 0)


def tone(p, a, b):
    """Shape of the pitch in one sentence, in semitones."""
    i, j = int(a * RATE / STEP), int(b * RATE / STEP)
    v = p[i:j][p[i:j] > 0]
    if len(v) < 25:
        return {}
    s = 12 * np.log2(v)
    mid, last = np.median(s), np.median(s[-12:])
    return dict(hz=round(float(2 ** (mid / 12))), end_tone=round(float(last - mid), 1), range=round(float(np.percentile(s, 90) - np.percentile(s, 10)), 1))
