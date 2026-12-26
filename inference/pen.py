# PenGPT Local resolves weights offline and validates handwriting input.
import argparse
import json
import os
import sys
import time
import unicodedata

import numpy as np

DIRECTIONS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
DOWN, UP, N_BASE = 8, 9, 10
EPS = np.finfo(np.float32).eps
FORMAT = 2
LOOKUP = np.full((3, 3), -1)
LOOKUP[DIRECTIONS[:, 0] + 1, DIRECTIONS[:, 1] + 1] = np.arange(8)


def to_points(strokes):
    return np.concatenate([np.r_[np.c_[s, np.ones(len(s))], [[*s[-1], 0]]] for s in map(np.asarray, strokes) if len(s)]).astype(float)


def encode(points, grid, merges=()):
    """One word's pen points (x, y, down) as tokens: pengpt.ScribeTokenizer's grid walk, then its merges in order."""
    points = np.asarray(points, float).reshape(-1, 3)
    down = points[:, 2] == 1
    if not down.any():
        return np.zeros(0, int)
    hop = (down & np.r_[True, ~down[:-1]])[down]
    cell = np.rint(points[down, :2] / grid).astype(int)
    d = cell - np.r_[[[0, 0]], cell[:-1]]
    last = np.r_[hop[1:], True]
    n = np.abs(d).max(1)
    size = n + hop + last
    off = np.cumsum(size) - size
    out = np.empty(size.sum(), dtype=int)
    seg = np.repeat(np.arange(len(d)), n)
    i = np.arange(len(seg)) - (np.cumsum(n) - n)[seg]
    long, short = n[seg], np.abs(d).min(1)[seg]
    minor = lambda k: -((long - 2 * k * short) // (2 * long))
    along = np.abs(d[seg]) == long[:, None]
    unit = np.sign(d[seg]) * np.where(along, 1, (minor(i + 1) - minor(i))[:, None])
    out[off[seg] + i] = LOOKUP[tuple((unit + 1).T)]
    out[off[hop] + n[hop]] = DOWN
    out[off[last] + n[last] + hop[last]] = UP
    for a, b, merged in merges:
        matches = np.flatnonzero((out[:-1] == a) & (out[1:] == b))
        if not matches.size:
            continue
        if matches.size > 1 and (np.diff(matches) == 1).any():
            starts = np.r_[True, np.diff(matches) != 1]
            run_start = np.flatnonzero(starts)[np.cumsum(starts) - 1]
            matches = matches[(np.arange(matches.size) - run_start) % 2 == 0]
        out[matches] = merged
        out = np.delete(out, matches + 1)
    return out


def gguf_arrays(path):
    """A GGUF written by tools/formats.py, as the arrays a packed .npz holds."""
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(path)
    text = lambda f: bytes(f.parts[f.data[0]]).decode()
    out = {"meta": text(r.fields["pengpt.meta"]), "writers": np.array([bytes(f.parts[i]).decode() for f in [r.fields["pengpt.writers"]] for i in f.data]),
           "merges": np.array([int(f.parts[i][0]) for f in [r.fields["pengpt.merges"]] for i in f.data], np.int16).reshape(-1, 3)}
    for t in r.tensors:
        out[t.name] = dequantize(t.data, t.tensor_type).reshape(tuple(reversed(t.shape.tolist()))).astype(np.float32)
    return out


TYPED = str.maketrans("‘’‚“”„–—", "'''\"\"\"--")  # a hand makes no difference between these


def rms(x):
    return x / np.sqrt(np.einsum("...i,...i->...", x, x)[..., None] / x.shape[-1] + EPS)


def rows(matrix, vectors):
    return np.stack([matrix @ v for v in vectors])


def strokes(points):
    edges = np.diff(np.concatenate([[0], points[:, 2], [0]]))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def corners(s, tol):
    keep, todo = {0, len(s) - 1}, [(0, len(s) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        d, p = s[j] - s[i], s[i + 1:j] - s[i]
        L2 = d[0] * d[0] + d[1] * d[1]
        t = np.clip((p[:, 0] * d[0] + p[:, 1] * d[1]) / L2, 0, 1) if L2 else np.zeros(len(p))
        ex, ey = p[:, 0] - t * d[0], p[:, 1] - t * d[1]
        far = np.sqrt(ex * ex + ey * ey)
        k = int(far.argmax())
        if far[k] > tol:
            keep.add(i + 1 + k)
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return sorted(keep)


def chaikin(c, closed=False, times=4):
    for _ in range(times):
        if len(c) < 3:
            break
        a, b = (c, np.roll(c, -1, 0)) if closed else (c[:-1], c[1:])
        cut = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2)
        if not closed:
            cut[0], cut[-1] = c[0], c[-1]
        c = cut
    return np.concatenate([c, c[:1]]) if closed else c


def lengths(c):
    d = np.diff(c, axis=0)
    return np.concatenate([[0], np.cumsum(np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]))])


def resample(c, n):
    L = lengths(c)
    t = L[-1] * np.arange(n + 1) / n
    i = np.minimum(np.searchsorted(L[1:], t), len(c) - 2)
    span = L[i + 1] - L[i]
    f = np.where(span > 0, np.minimum(1, (t - L[i]) / np.where(span > 0, span, 1)), 0)
    return c[i] + f[:, None] * (c[i + 1] - c[i])


def curve(s, grid):
    u = s[np.concatenate([[True], (np.diff(s, axis=0) != 0).any(1)])]
    if not grid or len(u) < 3:
        return s
    c = u[corners(u, grid / 2)]
    m = len(c)
    a, b = c[1:-1] - c[:-2], c[2:] - c[1:-1]
    sharp = lambda a, b: a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] <= -0.5 * np.sqrt((a[..., 0] * a[..., 0] + a[..., 1] * a[..., 1]) * (b[..., 0] * b[..., 0] + b[..., 1] * b[..., 1]))
    cuts = [0, *(1 + np.flatnonzero(sharp(a, b))), m - 1]
    gap = c[-1] - c[0]
    if m > 4 and len(cuts) == 2 and np.sqrt(gap[0] * gap[0] + gap[1] * gap[1]) < grid and not sharp(c[0] - c[-2], c[1] - c[0]):
        pieces = [chaikin(c[:-1], True)]
    else:
        pieces = [chaikin(c[i:j + 1]) for i, j in zip(cuts[:-1], cuts[1:])]
    ends = np.cumsum([lengths(q)[-1] for q in pieces])
    if not ends[-1]:
        return s
    n = np.maximum(np.diff(np.concatenate([[0], np.floor(ends / ends[-1] * (len(s) - 1) + 0.5)])).astype(int), 1)
    while n.sum() > len(s) - 1:
        n[n.argmax()] -= 1
    return np.concatenate([resample(q, k)[1 if i else 0:] for i, (q, k) in enumerate(zip(pieces, n))])


def curves(points, grid):
    out = np.array(points, float).reshape(-1, 3)
    edges = np.diff(np.r_[0, out[:, 2] == 1, 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        out[a:b, :2] = curve(out[a:b, :2], grid)
    return out


def packed(checkpoint, bits=8):
    """A checkpoint's weights as pen.py reads them: meta, merges, writers and arrays, 2-D matrices at `bits` a weight (None keeps floats)."""
    import torch
    c = torch.load(checkpoint, map_location="cpu", weights_only=True)
    m, d = c["model_config"], c["data_config"]
    assert DIRECTIONS.tolist() == c["model"]["pen_deltas"][:8].tolist()
    assert not m.get("pen_pos_word") and not m.get("vision") and m.get("context_slots", 0) <= 1 and (m.get("context_slots") or not m.get("context_dim"))
    arrays = {}
    for name, w in c["model"].items():
        b = bits.get(name, 8) if isinstance(bits, dict) else bits
        name, w = name.replace("source_emb.", "writer_emb."), w.numpy()
        if b and w.ndim == 2 and w.dtype == np.float32:
            scale = np.maximum(np.abs(w).max(1, keepdims=True), 1e-12) / (2 ** (b - 1) - 1)
            arrays[name], arrays[name + ".scale"] = np.rint(w / scale).astype(np.int8), scale.astype(np.float32)
        elif name != "pen_deltas":
            arrays[name] = w
    meta = dict(format=2 if m.get("context_slots") else 1, vector=m.get("context_width", 0), vectors=d.get("vectors", ""), n_layer=m["n_layer"], n_head=m["n_head"], bands=m["pen_pos_bands"], block_size=m["block_size"],
                pen_rotary=bool(m.get("pen_rotary", False)),
                grid=d["grid"], max_text_length=d["max_text_length"], text_end=bool(d.get("text_end", False)),
                max_seq_length=d["max_seq_length"], max_words=d.get("max_words", 4), step=c["step"], label_drop=float(d.get("label_drop", 0)), hint=float(d.get("hint", 0)))
    return meta, np.array(c["merges"], dtype=np.int16).reshape(-1, 3), np.array(c.get("sources", c.get("writers"))), arrays


def export(checkpoint, out, bits=8):
    meta, merges, writers, arrays = packed(checkpoint, bits)
    np.savez_compressed(out, meta=json.dumps(meta), merges=merges, writers=writers, **arrays)


def folder_arrays(path):
    """config.json beside tokenizer.json and model.safetensors (written by tools/formats.py), as the arrays a packed .npz holds."""
    from safetensors.numpy import load_file
    here, cfg = os.path.dirname(os.path.abspath(path)), json.load(open(path, encoding="utf-8"))
    tok = json.load(open(os.path.join(here, "tokenizer.json"), encoding="utf-8"))
    return {**load_file(os.path.join(here, "model.safetensors")), "meta": json.dumps(cfg["pengpt"]), "writers": np.array(tok["writers"]),
            "merges": np.array(tok["merges"], np.int16).reshape(-1, 3)}


def fetch(path):
    """Resolve standard asset names locally. Never send missing filenames to a server."""
    if path in ("clone.npz", "print.npz", "hand.npz", "sketch.npz", "siglip-text.npz", "words.npz"):
        path = os.path.join(os.environ.get("PENGPT_HOME", ""), path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing local model {path}. See README for setup or specify a local path.")
    return path


class Pen:

    def __init__(self, path):
        path = fetch(path)
        z = gguf_arrays(path) if str(path).endswith(".gguf") else folder_arrays(path) if str(path).endswith(".json") else np.load(path)
        self.pen_rotary, self.label_drop, self.hint, self.format, self.vector, self.encoder, self.max_words = False, 0.0, 0.0, 1, 0, None, 4
        self.__dict__.update(json.loads(str(z["meta"])))
        if self.format > FORMAT:
            raise SystemExit(f"{path} is in format {self.format} and this file reads up to format {FORMAT}; use the pen.py that came with the model")
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        names = list(z.keys()) if isinstance(z, dict) else z.files
        self.w = {k: z[k].astype(np.float32) * z[k + ".scale"] if k + ".scale" in names else z[k].astype(np.float32)
                  for k in names if k not in ("meta", "merges", "writers") and not k.endswith(".scale")}
        self.writers, self.merges = [str(x) for x in z["writers"]], z["merges"].tolist()
        n = N_BASE + len(z["merges"])
        self.PAD, self.END, self.WORD, self.BOS = n, n + 1, n + 2, n + 3
        self.paths = [DIRECTIONS[i:i + 1] for i in range(8)] + [np.zeros((0, 2), int)] * (n + 4 - 8)
        for a, b, merged in z["merges"]:
            self.paths[merged] = np.concatenate([self.paths[a], self.paths[b]])
        self.deltas = np.array([p.sum(0) for p in self.paths])
        self.paths = [p.cumsum(0) for p in self.paths]
        self.hd = self.w["tok_emb.weight"].shape[1] // self.n_head
        angles = np.outer(np.arange(self.block_size), 10_000 ** -(np.arange(0, self.hd, 2) / self.hd)).astype(np.float32)
        self.cos, self.sin = np.cos(angles), np.sin(angles)
        self.freq = (np.pi / 2 ** (np.arange(self.bands) + 1)).astype(np.float32)
        n = self.hd // 4
        m = (self.hd // 2 - n) // 2
        self.seq_freq = (10_000 ** -(np.arange(n) / n)).astype(np.float32)
        self.pen_freq = (2 * np.pi / (4.0 * 128.0 ** (np.arange(m) / max(m - 1, 1)))).astype(np.float32)
        self.layers = [{k: self.w[f"blocks.{i}.{k}.weight"] for k in
                        ("attn.q", "attn.kv", "attn.proj", "attn.q_norm", "attn.k_norm", "cross_attn.q", "cross_attn.kv",
                         "cross_attn.proj", "cross_attn.q_norm", "cross_attn.k_norm", "fc", "fc_out")} for i in range(self.n_layer)]

    def heads(self, x):
        return x.reshape(-1, self.n_head, self.hd).swapaxes(0, 1)

    def attend(self, q, k, v):
        a = (k @ q[..., None])[..., 0] * self.hd ** -0.5
        a = np.exp(a - a.max(-1, keepdims=True))
        return ((a / a.sum(-1, keepdims=True))[..., None, :] @ v).reshape(*q.shape[:-2], -1)

    def told(self, text):
        if not isinstance(text, str):
            return np.asarray(text, np.float32)
        if not text:
            return np.zeros(self.vector, np.float32)
        if self.encoder is None:
            from words import Words
            self.encoder = Words()
        return self.encoder(text)

    def rotary(self, t, pen):
        if not self.pen_rotary:
            return self.cos[t], self.sin[t]
        angles = np.concatenate([t * self.seq_freq, (pen[:, None].astype(np.float32) * self.pen_freq).ravel()])
        return np.cos(angles), np.sin(angles)

    def tokens(self, text, writer="", prefix=(), temperature=0.0, top_k=None, rng=None, mix=None):
        new, done = self.raw(text, writer, prefix, temperature, top_k, rng, mix=mix)
        words = [u[u != self.WORD] for u in np.split(new[:-1] if done else new, np.flatnonzero((new[:-1] if done else new) == self.WORD))]
        return [u for u in words if len(u)][:None if done else -1]

    def style(self, writer):
        return self.w["writer_emb.weight"][self.writers.index(writer)] if isinstance(writer, str) else np.asarray(writer, np.float32)

    def context(self, text, v, hints):
        w, C = self.w, self.w["tok_emb.weight"].shape[1]
        if self.vector:
            told, flags = self.told(text), np.zeros(40, np.float32)
            flags[[i - 258 for _, i in hints]] = 1
            c = np.concatenate([rms(v)[None], *[rms((w["ctx_proj.weight"] @ told + w["ctx_slot.weight"][0]).reshape(4, -1))] * bool(told.any()),
                                *[rms(w["hint_proj.weight"] @ flags)[None]] * bool(flags.any())])
        else:
            ids = [b + 1 for b in text.encode()][:self.max_text_length - 4 * bool(self.hint)] + [257] * self.text_end
            at, ids = [*range(len(ids)), *(p for p, _ in hints)], ids + [i for _, i in hints]
            c = np.concatenate([rms(v)[None], rms(w["ctx_emb.weight"][ids] + w["ctx_pos_emb.weight"][at])])
        return [(rms(self.heads(kv[:, :C])) * L["cross_attn.k_norm"], self.heads(kv[:, C:])) for L in self.layers for kv in [c @ L["cross_attn.kv"].T]]

    def stream(self, text, v, prefix, hints):
        """One reading of the page: its own text, hand, words already written and cache."""
        n, shape = min(self.max_seq_length, self.block_size), (self.n_layer, self.n_head, min(self.max_seq_length, self.block_size), self.hd)
        return dict(seq=[self.BOS] + [int(t) for word in prefix for t in [*word, self.WORD, self.WORD]], cross=self.context(text, v, hints),
                    K=np.zeros(shape, np.float32), V=np.zeros(shape, np.float32), pen=np.zeros(2, int), t=0, n=n)

    def advance(self, s):
        """Read the stream's next token; return the log-probabilities of the token after it."""
        w, C, H, hd, t = self.w, self.w["tok_emb.weight"].shape[1], self.n_head, self.hd, s["t"]
        s["pen"] = pen = s["pen"] + self.deltas[s["seq"][t]]
        angles = pen[:, None].astype(np.float32) * self.freq
        x0 = rms(w["tok_emb.weight"][s["seq"][t]] + (w["pen_pos_proj.weight"] @ np.concatenate([np.sin(angles), np.cos(angles)], 1).ravel()
                                                     if self.bands else 0))
        cos, sin = self.rotary(t, pen)
        x = x0
        for i, L in enumerate(self.layers):
            x = w["resid_scale"][i] * x + w["x0_scale"][i] * x0
            a = rms(x)
            kv = L["attn.kv"] @ a
            q, k = rms((L["attn.q"] @ a).reshape(H, hd)) * L["attn.q_norm"], rms(kv[:C].reshape(H, hd)) * L["attn.k_norm"]
            q, k = (np.concatenate([u[..., :hd // 2] * cos + u[..., hd // 2:] * sin, u[..., hd // 2:] * cos - u[..., :hd // 2] * sin], -1) for u in (q, k))
            s["K"][i, :, t], s["V"][i, :, t] = k, kv[C:].reshape(H, hd)
            x = x + L["attn.proj"] @ self.attend(q, s["K"][i, :, :t + 1], s["V"][i, :, :t + 1])
            q = rms((L["cross_attn.q"] @ rms(x)).reshape(H, hd)) * L["cross_attn.q_norm"]
            x = x + L["cross_attn.proj"] @ self.attend(q, *s["cross"][i])
            x = x + L["fc_out"] @ np.maximum(L["fc"] @ rms(x), 0) ** 2
        s["t"] = t + 1
        logits = 15 * np.tanh(w["head.weight"] @ rms(x) / 15)
        logits = logits - logits.max()
        return logits - np.log(np.exp(logits).sum())

    def raw(self, text, writer="", prefix=(), temperature=0.0, top_k=None, rng=None, guidance=None, ink=None, strokes=None, mix=None):
        """New tokens and whether the pen finished. mix = (text, writer, prefix, amount) blends in a second hand's log-probabilities."""
        guidance = (2.0 if self.label_drop else 1.0) if guidance is None else guidance
        if guidance != 1 and not self.label_drop:
            raise ValueError("guidance needs a model trained with --label_drop; this one was not")
        asked = [None if n is None else int(np.clip(n, 0, 99)) for n in (None if ink is None else round(2 * ink), strokes)] if self.hint else []
        hints = [(self.max_text_length + self.text_end - 4 + k, 258 + 10 * k + d) for k, d in
                 enumerate(d for n in asked for d in ((None, None) if n is None else divmod(n, 10))) if d is not None]
        hands = [h for h in ([(text, writer, prefix, 1.0)] if mix is None else [(text, writer, prefix, 1.0 - mix[3]), tuple(mix)]) if h[3]]
        streams = [[self.stream(u, self.style(wr), p, hints) for u in ([t] if guidance == 1 else [t, ""])] for t, wr, p, _ in hands]
        every = [s for h in streams for s in h]
        for s in every:
            while s["t"] < len(s["seq"]) - 1:
                self.advance(s)
        new = []
        while all(s["t"] < s["n"] - 1 for s in every):
            parts = [l[0] if len(l) == 1 else l[1] + guidance * (l[0] - l[1]) for l in [[self.advance(s) for s in h] for h in streams]]
            mixed = parts[0] if len(parts) == 1 else sum(h[3] * p for h, p in zip(hands, parts))
            if temperature > 0:
                mixed = mixed / temperature
                if top_k:
                    mixed[mixed < np.sort(mixed)[-top_k]] = -np.inf
                p = np.exp(mixed - mixed.max())
                new.append(int((rng or np.random.default_rng()).choice(len(p), p=p / p.sum())))
            else:
                new.append(int(mixed.argmax()))
            for s in every:
                s["seq"].append(new[-1])
            if new[-1] == self.END:
                break
        return np.array(new, dtype=int), bool(new) and new[-1] == self.END

    def decode(self, tokens):
        points, xy, down = [], np.zeros(2, int), False
        for t in tokens:
            if t == DOWN:
                down = True
                points.append([*xy, 1])
            elif t == UP:
                points += [[*xy, 0]] * down
                down = False
            elif len(self.paths[t]):
                points += [[*p, 1] for p in xy + self.paths[t]] * down
                xy = xy + self.paths[t][-1]
        out = np.array(points, dtype=float).reshape(-1, 3)
        out[:, :2] *= self.grid
        for a, b in strokes(out):
            if b - a >= 3:
                out[a + 1:b - 1, :2] = (out[a:b - 2, :2] + out[a + 1:b - 1, :2] + out[a + 2:b, :2]) / 3
        return curves(out, self.grid)

    def draw(self, text, source="", temperature=0.6, top_k=None, rng=None, guidance=None, ink=None, strokes=None):
        new, _ = self.raw(text, source, (), temperature, top_k, rng, guidance, ink, strokes)
        return self.decode(new[new < self.PAD])

    def like(self, words):
        """Words in a hand to copy, from a hand .json path or its list of {text, strokes} in model units, as (text, tokens) pairs."""
        if isinstance(words, str):
            words = json.load(open(words, encoding="utf-8"))["words"]
        return [(unicodedata.normalize("NFC", w["text"]), encode(to_points(w["strokes"]), self.grid, self.merges))
                for w in words if w["text"].strip() and any(len(s) for s in w["strokes"])]

    def primed(self, like, words, tokens):
        """The words of `like` that fit before `words`, whose ink so far is `tokens`: the prompt keeps its byte limit, the copied
        ink stays under 60% of the context so there is room left to write, and a page holds no more words than in training."""
        room_text = self.max_text_length - len(" ".join(words).encode())
        room_tokens = int(0.6 * min(self.max_seq_length, self.block_size)) - sum(len(t) + 2 for t in tokens)
        texts, kept = [], []
        for text, tok in like:
            if len(texts) + len(words) >= self.max_words:
                break
            if len(text.encode()) + 1 <= room_text and len(tok) + 2 <= room_tokens:
                texts.append(text)
                kept.append(tok)
                room_text, room_tokens = room_text - len(text.encode()) - 1, room_tokens - len(tok) - 2
        return texts, kept

    def write(self, text, writer="", temperature=0.0, top_k=None, seed=0, n_at_a_time=2, like=(), mix=None):
        """like: (text, tokens) words in the hand to copy, from Pen.like. mix: (writer, like, amount) blends in a second hand."""
        texts = unicodedata.normalize("NFC", text).translate(TYPED).split()
        if any(len(word.encode()) > self.max_text_length for word in texts):
            raise ValueError(f"Each word must fit in {self.max_text_length} UTF-8 bytes")
        rng, words, prior, prior_tokens = np.random.default_rng(seed), [], [], []

        def call(chunk, prior, prior_tokens, k):
            turn = lambda words: list(words[k % len(words):]) + list(words[:k % len(words)]) if len(words) else []
            given, ink = self.primed(turn(like), prior + chunk, prior_tokens)
            other = None
            if mix:
                theirs, their_ink = self.primed(turn(mix[1]), prior + chunk, prior_tokens)
                other = (" ".join(theirs + prior + chunk), mix[0], their_ink + prior_tokens, mix[2])
            return self.tokens(" ".join(given + prior + chunk), writer, ink + prior_tokens, temperature, top_k, rng, other)

        # copying: one word after up to max_words - 1 of the hand's words, as the gates measured; the words read take turns
        copying = bool(like) or bool(mix and len(mix[1]))
        n_at_a_time = 1 if copying else n_at_a_time
        for i in range(0, len(texts), n_at_a_time):
            chunk = texts[i:i + n_at_a_time]
            if copying or len(" ".join(prior + chunk).encode()) > self.max_text_length:
                prior, prior_tokens = [], []
            tokens = call(chunk, prior, prior_tokens, i)
            for word in chunk[len(tokens):]:
                tokens += call([word], [], [], i)[:1] or [np.zeros(0, int)]
            words += [self.decode(t) for t in tokens[:len(chunk)]]
            prior, prior_tokens = (chunk[-1:], tokens[:len(chunk)][-1:]) if all(len(t) for t in tokens[:len(chunk)]) else ([], [])
        return words


def layout(words, line_width=8.0, line_height=0.55, space=0.16, wobble=0.0, seed=0):
    """Words in lines. wobble > 0 lifts each word a little off the line and tilts each line, as a hand on ruled paper does."""
    rng, placed, x, y, tilt = np.random.default_rng(seed), [], 0.0, 0.0, 0.0
    for p in words:
        if not len(p):
            continue
        p = p - [p[:, 0].min(), 0, 0]
        if x > 0 and x + p[:, 0].max() > line_width:
            x, y, tilt = 0.0, y + line_height, wobble * rng.normal(0, 0.004)
        placed.append(p + [x, y + tilt * x + wobble * rng.normal(0, 0.012), 0])
        x += p[:, 0].max() + space
    return placed


def sheet(drawings, cols, gap=0.3):
    placed = []
    for k, p in enumerate(drawings):
        if len(p):
            centre = (p[:, :2].min(0) + p[:, :2].max(0)) / 2
            placed.append(p - [*centre, 0] + [(k % cols) * (1 + gap), (k // cols) * (1 + gap), 0])
    return placed


def ribbon(s, width):
    """The outline of a stroke as a pen leaves it: wider going down and where the hand slows in a bend, thinner going up and at both ends.
    The model writes no speed, so the bend stands in for it."""
    s = s[np.r_[True, np.hypot(*np.diff(s, axis=0).T) > 1e-9]]
    if len(s) < 2:
        turn = np.arange(12) * np.pi / 6
        return s[:1] + 0.6 * width * np.c_[np.cos(turn), np.sin(turn)]
    d = np.diff(s, axis=0)
    size = np.hypot(*d.T)
    d = d / size[:, None]
    a, b = np.concatenate([d[:1], d]), np.concatenate([d, d[-1:]])
    t = a + b
    n = np.hypot(*t.T)
    t = np.where(n[:, None] > 1e-6, t / np.maximum(n, 1e-6)[:, None], b)  # a point where the pen turns straight back takes the way out
    long = np.concatenate([size[:1], (size[1:] + size[:-1]) / 2, size[-1:]])
    bend = np.arccos(np.clip((a * b).sum(1), -1, 1)) / long
    w = 0.95 + 0.2 * t[:, 1] + 0.35 * bend / (bend + 20)
    for _ in range(4):
        w = (np.concatenate([w[:1], w[:-1]]) + 2 * w + np.concatenate([w[1:], w[-1:]])) / 4
    at = np.concatenate([[0], np.cumsum(size)])
    w *= width / 2 * (0.6 + 0.4 * np.minimum(1, np.minimum(at, at[-1] - at) / 0.03))
    side = np.c_[-t[:, 1], t[:, 0]] * w[:, None]
    return np.concatenate([s + side, (s - side)[::-1]])


def svg(words, path, scale=160, pad=0.3, stroke=2.2, color="#1a237e", ruled=0.0, animate=0.0):
    """ruled: draw the ruled lines this far apart under the writing. animate: replay the writing at this many units of ink a second, in a line
    of one width."""
    if not words:
        raise ValueError("No strokes to save. Enter some text or try a different prompt.")
    pts = np.concatenate(words)
    lo, hi = pts[:, :2].min(0) - pad, pts[:, :2].max(0) + pad
    lines, clock = [], 0.0
    if ruled:
        lo[1], hi[1] = min(lo[1], -ruled + 0.1), max(hi[1], np.ceil(pts[:, 1].max() / ruled) * ruled + 0.05)
        lines += [f'<line x1="0" x2="{(hi[0] - lo[0]) * scale:.1f}" y1="{(y - lo[1]) * scale:.1f}" y2="{(y - lo[1]) * scale:.1f}" '
                  f'stroke="#9ec5e8" stroke-width="1"/>' for y in np.arange(0, pts[:, 1].max() + ruled / 2, ruled)]
    for p in words:
        for a, b in strokes(p):
            timing = ""
            if not animate:
                xy = (ribbon(p[a:b, :2], stroke / scale) - lo) * scale
            else:
                xy = (p[a:b, :2] - lo) * scale
                xy = xy if b - a > 1 else np.concatenate([xy, xy + 0.01])
                took = max(0.04, np.hypot(*np.diff(p[a:b, :2], axis=0).T).sum() / animate)
                timing = f' class="i" pathLength="1" style="animation-duration:{took:.2f}s;animation-delay:{clock:.2f}s"'
                clock += took + 0.06
            lines.append(f'<path{timing} d="M' + " L".join(f"{u:.1f} {v:.1f}" for u, v in xy) + ('"/>' if animate else 'Z"/>'))
    w, h = (hi - lo) * scale
    css = ("<style>.i{stroke-dasharray:1;stroke-dashoffset:1;animation-name:w;animation-timing-function:linear;animation-fill-mode:forwards}"
           "@keyframes w{to{stroke-dashoffset:0}}</style>") if animate else ""
    open(path, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}">{css}'
                          f'<rect width="100%" height="100%" fill="white"/><g fill="{'none' if animate else color}" stroke="{color}" stroke-width="{stroke if animate else 0.3 * stroke:g}" '
                          f'stroke-linecap="round" stroke-linejoin="round">' + "".join(lines) + "</g></svg>")


def paper(words, size=(210, 297), margin=15, xheight=3.5):
    """Each stroke in millimetres from the page's top left: an x-height of `xheight` mm, smaller if the writing would not fit."""
    pts = np.concatenate(words)
    lo, span = pts[:, :2].min(0), np.maximum(np.ptp(pts[:, :2], 0), 1e-9)
    k = min(xheight / 0.123, *((np.array(size, float) - 2 * margin) / span))
    out = []
    for p in words:
        for a, b in strokes(p):
            s = (p[a:b, :2] - lo) * k + margin
            out.append(s if len(s) > 1 else np.concatenate([s, s + 0.1]))
    return out


def gcode(words, path, size=(210, 297), margin=15, up="G0 Z2", down="G1 Z0 F800", feed=1500):
    """G-code in mm for a pen plotter that lifts the pen on Z; change `up` and `down` for a servo (for example M3 S30 / M3 S90)."""
    out = ["; PenGPT Local", "G21", "G90", up]
    for s in paper(words, size, margin):
        x, y = s[:, 0], size[1] - s[:, 1]
        out += [f"G0 X{x[0]:.2f} Y{y[0]:.2f}", down] + [f"G1 X{u:.2f} Y{v:.2f} F{feed}" for u, v in zip(x[1:], y[1:])] + [up]
    open(path, "w").write("\n".join(out + ["G0 X0 Y0", ""]))


def plotter_svg(words, path, size=(210, 297), margin=15, pen=0.4):
    """One open path a stroke, sized in millimetres, nothing filled: what plotter software such as the AxiDraw extension expects."""
    paths = "".join('<path d="M' + " L".join(f"{u:.2f} {v:.2f}" for u, v in s) + '"/>' for s in paper(words, size, margin))
    open(path, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}mm" height="{size[1]}mm" viewBox="0 0 {size[0]} {size[1]}">'
                          f'<g fill="none" stroke="black" stroke-width="{pen}" stroke-linecap="round" stroke-linejoin="round">{paths}</g></svg>')


def main():
    p = argparse.ArgumentParser(description="a small pen: numpy only, and nothing from the rest of this repository. `write` writes text by hand and "
                                            "`draw` draws labels, each with a packed model, and saves an SVG; `export` packs a checkpoint")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--out", default="hand.npz")
    e.add_argument("--bits", type=int, default=8, help="8 for a handwriting model, 6 for a drawing model")
    w = sub.add_parser("write")
    w.add_argument("text", nargs="?", default="The quick brown fox jumps over the lazy dog")
    w.add_argument("--model", help="local weights: clone.npz by default, print.npz for --writer print")
    w.add_argument("--writer", default="", help="a known writer, or a style vector saved by hand.py (me.npy)")
    w.add_argument("--temperature", type=float, default=None,
                   help="0 writes the most likely ink; the default, except 0.5 with --like or --mix and a style file's own")
    w.add_argument("--writers", action="store_true", help="list the writers and exit")
    w.add_argument("--like", help="a hand .json saved by the app or hand.py: write in that hand, each letter a little different")
    w.add_argument("--mix", help="WRITER:AMOUNT blends in a second hand (a known writer, a hand .json or a .npy style), e.g. other.json:0.4")
    w.add_argument("--page", action="store_true", help="ruled paper, with each word a little off the line")
    w.add_argument("--animate", action="store_true", help="the SVG replays the writing")
    w.add_argument("--gcode", help="also save G-code for a pen plotter, in mm")
    w.add_argument("--plotter", help="also save a plotter SVG in mm: open paths, nothing filled")
    w.add_argument("--paper", default="210x297", help="page size in mm for --gcode and --plotter")
    w.add_argument("--pen_up", default="G0 Z2")
    w.add_argument("--pen_down", default="G1 Z0 F800")
    w.add_argument("--feed", type=int, default=1500, help="drawing speed in mm a minute")
    w.add_argument("--out", default="hand.svg")
    d = sub.add_parser("draw")
    d.add_argument("text", nargs="?", default="cat", help="labels separated by |")
    d.add_argument("--model", default="sketch.npz", help="local drawing weights")
    d.add_argument("--n", type=int, default=6, help="drawings of each label")
    d.add_argument("--source", default="", help="draw in the manner of this source; empty for any")
    d.add_argument("--temperature", type=float, default=0.6, help="0 draws the most likely strokes")
    d.add_argument("--guidance", type=float, default=None, help="how hard a drawing is pushed towards its label; 1 is not at all")
    d.add_argument("--ink", type=float, default=None, help="ask for this much ink, in lengths of the longer side")
    d.add_argument("--strokes", type=int, default=None, help="ask for this many strokes")
    d.add_argument("--sources", action="store_true", help="list the sources and exit")
    d.add_argument("--out", default="sketch.svg")
    for q in (w, d):
        q.add_argument("--top_k", type=int, default=None)
        q.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "export":
        export(args.checkpoint, args.out, args.bits)
        return print(f"-> {args.out}")
    try:
        run(args)
    except (FileNotFoundError, ValueError) as error:
        p.error(str(error))


def learned(pen, hand):
    """The style that `hand.py learn` or the app put in a hand .json, "" when there is none. It is a place among one model's styles, so
    `for` holds the start of that model's own unknown style and a style learned with another model is left out."""
    if "style" not in hand:
        return ""
    style, base = np.array(hand["style"], np.float32), pen.w["writer_emb.weight"][0]
    if style.shape != base.shape or not np.allclose(hand.get("for", []), base[:len(hand.get("for", [])) or 1], atol=0.03):
        print("this hand was learned with another model, so only its words are read; learn it again with `hand.py learn`")
        return ""
    return style


def hand_of(pen, writer):
    """A writer name, a .npy style from hand.py or a hand .json, as (writer, copied words, temperature the style file asks for)."""
    if writer.endswith(".json"):
        with open(writer, encoding="utf-8") as f:
            hand = json.load(f)
        return learned(pen, hand), pen.like(hand["words"]), None
    if writer.endswith(".npy"):
        style = np.load(writer)
        if style.shape != (pen.hd * pen.n_head + 1,):
            raise ValueError("Style vector size does not match the model. Select the model used for photo fitting.")
        return style[:-1], [], float(style[-1])
    if writer not in pen.writers:
        raise ValueError(f"Unknown writer {writer!r}. Use --writers to list available styles.")
    return writer, [], None


def run(args):
    if args.command == "write" and args.model is None:
        args.model = "print.npz" if args.writer == "print" else "clone.npz"
    pen, t = Pen(args.model), time.time()
    if getattr(args, "writers", False) or getattr(args, "sources", False):
        return print("\n".join(pen.writers[1:]))
    if args.command == "draw":
        rng = np.random.default_rng(args.seed)
        drawings = [pen.draw(text, args.source, args.temperature, args.top_k, rng, args.guidance, args.ink, args.strokes)
                    for text in args.text.split("|") for _ in range(args.n)]
        svg(sheet(drawings, args.n), args.out, stroke=1.6, color="#111")
        return print(f"{len(drawings)} drawings in {time.time() - t:.1f}s -> {args.out}")
    if not args.writer and pen.writers == ["", "print"]:
        args.writer = "print"
    writer, like, asked = hand_of(pen, args.like or args.writer)
    mix = None
    if args.mix:
        name, _, amount = args.mix.rpartition(":")
        other, other_like, _ = hand_of(pen, name)
        mix = (other, other_like, float(amount))
    varied = bool(like or mix)
    temperature = args.temperature if args.temperature is not None else asked if asked is not None else 0.5 if varied else 0.0
    top_k = args.top_k or (5 if varied or asked is not None else None)
    words = pen.write(args.text, writer, temperature, top_k, args.seed, like=like, mix=mix)
    placed = layout(words, wobble=1.0 if args.page else 0.0, seed=args.seed)
    svg(placed, args.out, ruled=0.55 if args.page else 0.0, animate=1.5 if args.animate else 0.0)
    size = tuple(float(v) for v in args.paper.lower().split("x"))
    if args.gcode:
        gcode(placed, args.gcode, size, up=args.pen_up, down=args.pen_down, feed=args.feed)
    if args.plotter:
        plotter_svg(placed, args.plotter, size)
    print(f"{len(words)} words in {time.time() - t:.2f}s -> " + ", ".join(p for p in (args.out, args.gcode, args.plotter) if p))


if __name__ == "__main__":
    main()
