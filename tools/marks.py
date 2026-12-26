"""Words with accents, a euro sign, inverted marks and symbols in the same 2,000 hands as tools.distill, added to its word bank.

python -m tools.marks generate --hands raw.npz --text 'more/*.txt' --plain 'text/*.txt' --out marks.npz  # the teacher writes the bare letters
python -m tools.marks add marks.npz --bank distill.hand.parquet --out all.hand.parquet  # TrOCR checks them, then the marks go on

The teacher cannot write an accent. Its cross-attention says which strokes belong to which letter, so the mark is drawn over that letter: the
idea and the shapes of the marks come from pull request 4 of greydanus/pengpt (Apache-2.0).
"""
import argparse
import collections
import glob
import json
import re
import sys
import unicodedata

import numpy as np
import torch

sys.path.insert(0, ".")
import pengpt as P
from strokes import Strokes, curves, lengths, resample, save_strokes, to_points, to_strokes
from tools import distill

ABOVE = {"\u0300": "grave", "\u0301": "acute", "\u0302": "circumflex", "\u0303": "tilde", "\u0308": "diaeresis", "\u030a": "ring"}
ACCENTS = "àâäáãåçèêëéìîïíñòôöóõøùûüú"
HEADS = (2, 1), (3, 3)  # layer and head: in printed hands these two change letters where the pen lifts, others run ahead
WORD = re.compile(rf"[A-Za-z{ACCENTS}{ACCENTS.upper()}]{{1,11}}[.,!?]?")


def bare(text):
    """The text the teacher can write, and what to draw: [(byte of the bare text, mark)]."""
    out, marks = "", []
    for c in text:
        base, *rest = unicodedata.normalize("NFD", c)
        if c in "øØ":
            base, rest = "oO"[c == "Ø"], ["slash"]
        elif c == "€":
            base, rest = "C", ["euro"]
        elif c in "¿¡":  # a copy of the closing mark, upside down
            base, rest = "", ["opening"]
        marks += [(len(out), ABOVE.get(m, "cedilla" if m == "\u0327" else m)) for m in rest]
        out += base
    assert out.isascii(), text
    return out, marks


def price(rng):
    n = rng.integers(1, 1000)
    return f"€{n}" + ["", f",{rng.integers(0, 100):02d}", f".{rng.integers(0, 100):02d}"][rng.integers(3)]


def word(rng, accented, plain, p):
    r = rng.random()
    if r < 0.66:
        w = str(rng.choice(accented[rng.choice(list(accented))]))
        return w.upper() if rng.random() < 0.08 else w[0].upper() + w[1:] if rng.random() < 0.15 else w
    if r < 0.74:
        return price(rng)
    w, v = (re.sub(r"\W", "", str(plain[rng.choice(len(plain), p=p)])) for _ in range(2))
    if r < 0.79:
        return rng.choice(["¿" + w + "?", "¡" + w + "!"])
    if r < 0.87:
        return f'"{w}"'
    if r < 0.91:
        return str(rng.choice("don't can't it's I'm you're we'll that's foto's auto's 's".split()))
    if r < 0.95:
        return f"({w})"
    if r < 0.98:
        return f"{w[:6]}-{v[:6]}"
    a, b = rng.integers(1, 100, 2)
    return str(rng.choice([f"{a}/{b}", f"#{a}", f"{a}+{b}", f"{a}={b}"]))


def attention(model, tokens, told, source):
    """How much every token looks at every byte of the text."""
    seen = []

    def look(a, args, kwargs):
        q, k = P._split_heads(a.q(args[0]), a.n_head), P._split_heads(a.kv(args[1])[..., :args[0].size(-1)], a.n_head)
        q, k = a.q_norm(q), a.k_norm(k)
        seen.append((q @ k.mT * q.size(-1) ** -0.5).masked_fill(~kwargs["mask"], float("-inf")).softmax(-1)[:, :, :-1, 1:])  # slot 0 is the hand

    hooks = [model.blocks[layer].cross_attn.register_forward_pre_hook(look, with_kwargs=True) for layer, _ in HEADS]
    with torch.no_grad():
        model(tokens, told, source=source)
    for h in hooks:
        h.remove()
    return sum(w[:, head] for w, (_, head) in zip(seen, HEADS)).cpu().numpy()


def generate(args):
    rng = np.random.default_rng(args.seed)
    device = P.resolve_device("auto")
    z = np.load(args.hands)
    names, hands = z["names"].tolist(), json.loads(str(z["hands"]))
    model, ds, cfg, ckpt = P.load_for_sampling(args.teacher, device)
    st, table = ds.stroke_tok, model.source_emb.weight.data
    lookup = {n: k for k, n in enumerate(names)}
    blends = [h for h in names if hands.get(h, {}).get("kind") == "blend"]
    a, b, mix = (torch.tensor([f(hands[h]) for h in blends], device=table.device) for f in (
        lambda h: lookup[h["parents"][0]], lambda h: lookup[h["parents"][1]], lambda h: h["mix"]))
    model.source_emb = torch.nn.Embedding.from_pretrained(torch.cat([table, mix[:, None] * table[a] + (1 - mix[:, None]) * table[b]]))
    accented = collections.defaultdict(set)
    for path in glob.glob(args.text):
        body = open(path, encoding="utf-8-sig").read().split("*** START OF", 1)[-1].split("*** END OF", 1)[0]
        for w in re.findall(r"[^\W\d_]+[.,!?]?", unicodedata.normalize("NFC", body)):
            if WORD.fullmatch(w):
                for c in set(w.lower()) & set(ACCENTS):
                    accented[c].add(w.lower())
    accented = {c: sorted(accented[c]) for c in ACCENTS}
    print({c: len(w) for c, w in accented.items()})
    plain, p = distill.vocabulary(sorted(glob.glob(args.plain)))
    jobs = []
    for k, n in enumerate(names):
        for _ in range(args.pairs if n else 0):
            full = [word(rng, accented, plain, p) for _ in range(2)]
            if len(bare(" ".join(full))[0]) <= cfg.max_text_length:
                jobs.append((hands[n]["temperature"], k, full))
    jobs.sort(key=lambda j: j[0])
    out = collections.defaultdict(list)
    for temperature in distill.TEMPERATURES:
        todo = [j for j in jobs if j[0] == temperature]
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            texts = [[bare(w)[0] for w in full] for _, _, full in chunk]
            told = torch.from_numpy(np.stack([ds.encode_text(" ".join(t)) for t in texts])).to(device)
            src = torch.tensor([k for _, k, _ in chunk], device=device)
            start = torch.full((len(chunk), 1), st.BOS, device=device)
            with torch.no_grad():
                new = model.generate(start, told, cfg.max_seq_length - 1, temperature=temperature, end_token=st.END, pad_token=st.PAD,
                                     source=src, generator=torch.Generator(device).manual_seed(args.seed + len(out["text"])))
            own = attention(model, new.clone(), told, src)
            for (_, k, full), text, tokens, mine in zip(chunk, texts, new[:, 1:].cpu().numpy(), own):
                end = np.flatnonzero(tokens == st.END)
                if not end.size:
                    continue
                tokens, mine = tokens[:end[0]], mine[:end[0]]
                word_of = np.cumsum(tokens == st.WORD)
                split = [word_of == g for g in np.unique(word_of[tokens != st.WORD])]
                if len(split) != 2:
                    continue
                for rows, w, first in zip(split, full, (0, len(text[0]) + 1)):
                    rows &= tokens != st.WORD
                    out["text"].append(w)
                    out["hand"].append(k)
                    out["tokens"].append(tokens[rows].astype(np.int16))
                    out["own"].append(mine[rows, first:first + len(bare(w)[0])].argmax(-1).astype(np.int16))
            print(f"temperature {temperature}: {min(i + args.batch, len(todo))}/{len(todo)} pairs, {len(out['text'])} words", flush=True)
    np.savez(args.out, text=np.array(out["text"]), hand=np.array(out["hand"]), names=np.array(names), lens=np.array([len(t) for t in out["tokens"]]),
             tokens=np.concatenate(out["tokens"]), own=np.concatenate(out["own"]), merges=np.array(ckpt["merges"]), grid=cfg.grid)
    print(f"-> {args.out}")


def strokes_of(tokens, own, st):
    """[(points, the byte each point belongs to)], in the order they were drawn."""
    out, now, down = [], None, False
    x = np.zeros(2)
    for t, k in zip(tokens, own):
        for b in st.expand([t]):
            if b == st.DOWN:
                down, now = True, ([x.copy()], [k])
            elif b == st.UP:
                if down:
                    out.append((np.array(now[0]) * st.grid, np.array(now[1])))
                down = False
            else:
                x = x + P.DIRECTIONS[b]
                if down:
                    now[0].append(x.copy())
                    now[1].append(k)
    return out


def shape(mark, h, rng):
    """A mark around (0, 0), y down, for letters of height h."""
    t = np.linspace(0, 1, 9)[:, None]
    line = lambda a, b, bend=0.0: h * (np.array(a) * (1 - t) + np.array(b) * t + bend * np.sin(np.pi * t) * [0.3, 1])
    if mark == "acute":
        return [line((0.2, -0.2), (-0.16, 0.16), 0.03)]
    if mark == "grave":
        return [line((-0.2, -0.2), (0.16, 0.16), 0.03)]
    if mark == "circumflex":
        return [np.vstack([line((-0.3, 0.16), (0, -0.18)), line((0, -0.18), (0.3, 0.16))[1:]])]
    if mark == "tilde":
        s = np.linspace(0, 1, 15)
        return [h * np.c_[(s - 0.5) * 0.8, -0.12 * np.sin(2 * np.pi * s)]]
    if mark == "diaeresis":
        tick = rng.choice([0.04, 0.12])
        return [line((dx, -tick), (dx - 0.02, tick)) for dx in (-0.2, 0.2)]
    if mark == "ring":
        a = np.linspace(-0.5 * np.pi, 1.6 * np.pi, 15)
        return [h * 0.17 * np.c_[np.cos(a), np.sin(a)]]
    if mark == "cedilla":
        a = np.linspace(-0.6 * np.pi, 0.7 * np.pi, 12)
        return [h * np.vstack([[[0, -0.12]], np.c_[0.02 + 0.15 * np.cos(a), 0.16 + 0.14 * np.sin(a)]])]
    raise KeyError(mark)


def draw(text, strokes, x_height, hand):
    """The word's strokes with its marks drawn, or None when the letters cannot be told apart. hand: seeds how this writer makes marks."""
    base, marks = bare(text)
    opened = any(m == "opening" for _, m in marks)  # written first, every other mark right after its letter
    n, style = len(base), np.random.default_rng([7, hand])
    size, gap, tilt = style.uniform(0.85, 1.25), style.uniform(0.2, 0.45), style.normal(0, 8)
    rng = np.random.default_rng([hand, *text.encode()])
    if not strokes:
        return None
    small = [np.ptp(s, 0).max() < 0.5 * x_height and s[:, 1].max() < -0.75 * x_height for s, _ in strokes]
    whose = [np.bincount(k, minlength=n).argmax() for _, k in strokes]
    strokes = [(s, np.full(len(k), w) if (k == w).mean() >= 0.8 else k) for (s, k), w in zip(strokes, whose)]
    body = lambda b: [s[k == b] for (s, k), dot in zip(strokes, small) if not dot and (k == b).any()]
    middle, boxes = [], {}
    for b, c in enumerate(base):
        mine = body(b)
        if not c.isalnum() and any(w == b for w in whose):
            continue
        if not mine or sum(map(len, mine)) < 3:
            return None  # a letter without ink: the attention lost its place
        p = np.concatenate(mine)
        middle.append(np.median(p[:, 0]))
        lo, hi = np.quantile(p, 0.05, 0), np.quantile(p, 0.95, 0)
        boxes[b] = lo, hi
    if (np.diff(middle) <= 0).any():
        return None
    gone, front, after = set(), [], collections.defaultdict(list)
    for b, mark in marks:
        extra = front if mark == "opening" else after[max(i for i, (_, k) in enumerate(strokes) if (k == b).any() and not small[i])]
        if mark == "opening":
            mine = [s for (s, _), w in zip(strokes, whose) if w == n - 1]
            q = np.concatenate(mine) if mine else np.zeros((1, 2))
            if base[-1] not in "?!" or len(mine) != 2 or np.ptp(q[:, 1]) < 1.2 * x_height:
                return None  # a clear ? or ! is a stem and a dot
            left = np.concatenate([s for s, _ in strokes])[:, 0].min()
            extra += [[left - 0.4 * x_height + q[:, 0].min(), q[:, 1].min() + q[:, 1].max() + 0.45 * x_height] - s for s in mine]
            continue
        lo, hi = boxes[b]
        width, height = hi - lo
        if width > 2.2 * x_height * (2 if base[b].isupper() else 1) or height < 0.35 * x_height:
            return None
        if mark == "euro":
            left, w = lo[0] - 0.22 * width, max(width, 0.6 * x_height)
            for at in (0.4, 0.62):
                y = lo[1] + (at + rng.normal(0, 0.02)) * height
                extra.append(np.linspace([left, y + 0.03 * height], [left + rng.uniform(0.75, 0.95) * w, y - 0.03 * height], 9))
            continue
        if mark == "slash":
            pad = 0.15 * height
            extra.append(np.linspace([hi[0] + 0.3 * pad, lo[1] - pad], [lo[0] - 0.3 * pad, hi[1] + pad], 12))
            continue
        if base[b] in "ij":
            near = [i for i, dot in enumerate(small) if dot and abs(strokes[i][0][:, 0].mean() - (lo[0] + hi[0]) / 2) < 0.9 * x_height]
            dots = [i for i in near if whose[i] == b] or near
            if len(dots) != 1:
                return None
            gone.update(dots)
        turn = np.deg2rad(tilt + rng.normal(0, 5))
        spin = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        made = [s @ spin * size * rng.uniform(0.9, 1.1) for s in shape(mark, x_height, rng)]
        q = np.concatenate(made)
        top = np.concatenate(body(b))
        top = top[top[:, 1] < lo[1] + 0.35 * height] if mark != "cedilla" else top[top[:, 1] > hi[1] - 0.35 * height]
        x = (top[:, 0].min() + top[:, 0].max()) / 2 + rng.normal(0, 0.05) * x_height
        y = lo[1] - gap * x_height - q[:, 1].max() if mark != "cedilla" else hi[1] - q[:, 1].min() - 0.08 * x_height
        extra += [s + [x, y] for s in made]
    out = front + [q for i, (s, _) in enumerate(strokes) for q in [s] * (i not in gone) + after[i]]
    shift = min(s[:, 0].min() for s, _ in strokes) - min(s[:, 0].min() for s in out) if opened else 0
    return [s + [shift, 0] for s in out]


def finished(strokes, grid):
    """Rounds the corners of the pen's grid as decode_word does and spaces the points evenly."""
    points = to_points(strokes).astype(float)
    return [resample(s, max(1, round(lengths(s)[-1] / P.SPACING))) for s in to_strokes(curves(P._smooth_strokes(points), grid))]


def add(args):
    from tools.legible import Reader, picture
    z = np.load(args.raw)
    st = P.ScribeTokenizer(grid=float(z["grid"]), merges=z["merges"].tolist())
    names, texts, hand = z["names"].tolist(), z["text"].tolist(), z["hand"]
    cut = np.cumsum(z["lens"])[:-1]
    tokens, own = (np.split(z[k].astype(np.int64), cut) for k in ("tokens", "own"))
    drawn = [draw(t, strokes_of(a, b, st), args.x_height, int(h)) for t, a, b, h in zip(texts, tokens, own, hand)]
    rows = [r for r, d in enumerate(drawn) if d is not None]
    print(f"marks placed in {len(rows)} of {len(texts)} words", flush=True)
    keep = []
    if args.kept:
        passed = Strokes(args.kept)
        passed = {passed[k]["id"] for k in range(len(passed))}
        keep = [r for r in rows if f"{names[hand[r]]}-m{r}" in passed]
        rows = []
    else:
        reader = Reader(P.resolve_device("auto"), args.reader)
        reader.model.half()
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        read = reader.read([picture(st.decode_word(tokens[r])) for r in chunk], batch=args.batch)
        keep += [r for r, got in zip(chunk, read) if distill.same(got, bare(texts[r])[0])]
        print(f"read {i + len(chunk)}/{len(rows)}, kept {len(keep)}", flush=True)
    records = [dict(id=f"{names[hand[r]]}-m{r}", label=texts[r], writer=names[hand[r]],
                    strokes=[s * P.X_HEIGHT / args.x_height for s in finished(drawn[r], st.grid)]) for r in keep]
    old = Strokes(args.bank)
    print(f"{len(records)} new words", collections.Counter(c for r in records for c in r["label"] if not c.isalnum() or not c.isascii()).most_common())
    old = [old[k] for k in range(len(old))]
    records += [{**r, "id": f"{r['id']}-{k}"} for k in range(1, args.repeat) for r in records if not r["label"].isascii()]
    old = [r for r in old if r["label"].isascii()]  # distill's reader check could not see a missing accent, so its few accented words go
    save_strokes(old + records, args.out, unit=0.002, about="Words written by the upstream PenGPT hand model (Apache-2.0) in 1,192 hands and "
                 "blends of two, kept when TrOCR reads them back, with accents and other marks drawn in; baseline 0 and x-height 0.123")
    print(f"{len(old)} + {len(records)} words -> {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--teacher", default="hand.pt")
    g.add_argument("--hands", default="raw.npz", help="what tools.distill generate wrote: the same hands are used")
    g.add_argument("--text", required=True, help="glob of plain-text books with accented words")
    g.add_argument("--plain", required=True, help="glob of the English books tools.distill used")
    g.add_argument("--pairs", type=int, default=12)
    g.add_argument("--batch", type=int, default=384)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="marks.npz")
    a = sub.add_parser("add")
    a.add_argument("raw")
    a.add_argument("--bank", default="distill.hand.parquet")
    a.add_argument("--x_height", type=float, default=0.111, help="the teacher's x-height, from distill.hand.parquet.json")
    a.add_argument("--reader", default="microsoft/trocr-small-handwritten")
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--repeat", type=int, default=3, help="how often each word with a mark that is not ASCII goes in, so the marks are not rare")
    a.add_argument("--kept", default="", help="an earlier output: take the words TrOCR passed from there")
    a.add_argument("--out", default="all.hand.parquet")
    args = p.parse_args()
    generate(args) if args.command == "generate" else add(args)


if __name__ == "__main__":
    main()
