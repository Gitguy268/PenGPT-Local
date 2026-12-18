"""Distil a word bank in 2,000 hands from the upstream handwriting model, for a small model that copies a hand from a few words.

python -m tools.distill generate --teacher hand.pt --text 'texts/*.txt' --out raw.npz    # the teacher writes every hand
python -m tools.distill filter raw.npz --out distill.hand.parquet                         # TrOCR keeps the words it can read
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
from strokes import lengths, resample, save_strokes, to_strokes

WORD = re.compile(r"[A-Za-z][a-z']{0,10}[.,!?:;]?|[A-Z]{2,6}")
ACCENTED = ("café mañana über für garçon déjà señor crème naïve élan Zürich año été très être schön één coördinatie "
            "niño façade rôle début fiancé jalapeño piñata Málaga Köln Müller Ångström Göteborg Ça São Bogotá résumé "
            "Mädchen Brüder näher Tür hôtel forêt île Noël crêpe ça déçu Señora España Perú cañón leçon").split()
TEMPERATURES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def vocabulary(paths):
    counts = collections.Counter()
    for path in paths:
        text = open(path, encoding="utf-8-sig").read()
        body = text.split("*** START OF", 1)[-1].split("*** END OF", 1)[0]
        counts.update(w.strip("\"“”‘’()[]_*") for w in body.split())
    words = [w for w in counts if WORD.fullmatch(w)]
    p = np.sqrt([counts[w] for w in words])  # flatten Zipf so rarer letter pairs still appear
    return words, p / p.sum()


def word(rng, words, p):
    r = rng.random()
    if r < 0.03:
        return str(rng.choice(ACCENTED))
    if r < 0.08:
        return rng.choice([str(rng.integers(0, 100)), str(rng.integers(1000, 2100)), f"{rng.integers(1, 13)}:{rng.integers(0, 60):02d}",
                           f"{rng.integers(0, 100)}.{rng.integers(0, 100):02d}", str(rng.integers(100, 100_000))])
    return str(words[rng.choice(len(words), p=p)])


def generate(args):
    rng = np.random.default_rng(args.seed)
    device = P.resolve_device("auto")
    model, ds, cfg, ckpt = P.load_for_sampling(args.teacher, device)
    st, real = ds.stroke_tok, ckpt["sources"][1:]
    table = model.source_emb.weight.data
    pairs = rng.choice(np.arange(1, len(table)), size=(args.virtual, 2))
    mix = torch.tensor(rng.uniform(0.3, 0.7, size=(args.virtual, 1)), dtype=table.dtype, device=table.device)
    blends = mix * table[pairs[:, 0]] + (1 - mix) * table[pairs[:, 1]]
    model.source_emb = torch.nn.Embedding.from_pretrained(torch.cat([table, blends]))
    names = [""] + real + [f"v{k:04d}" for k in range(args.virtual)]
    hands = {n: dict(kind="real" if k <= len(real) else "blend", temperature=float(rng.choice(TEMPERATURES)))
             for k, n in enumerate(names) if n}
    for k, (a, b) in enumerate(pairs):
        hands[f"v{k:04d}"].update(parents=[names[a], names[b]], mix=round(float(mix[k, 0]), 3))
    words, p = vocabulary(sorted(glob.glob(args.text)))
    print(f"{len(words)} words in the vocabulary, {len(hands)} hands")
    jobs = [(t, k, " ".join(word(rng, words, p) for _ in range(2)))
            for k, n in enumerate(names) if n for t in [hands[n]["temperature"]] for _ in range(args.pairs)]
    jobs = [j for j in jobs if len(j[2].encode()) <= cfg.max_text_length]
    out_text, out_hand, out_tokens = [], [], []
    for temperature in TEMPERATURES:
        todo = [j for j in jobs if j[0] == temperature]
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            told = torch.from_numpy(np.stack([ds.encode_text(t) for _, _, t in chunk])).to(device)
            src = torch.tensor([k for _, k, _ in chunk], device=device)
            start = torch.full((len(chunk), 1), st.BOS, device=device)
            with torch.no_grad():
                new = model.generate(start, told, cfg.max_seq_length - 1, temperature=temperature, end_token=st.END, pad_token=st.PAD,
                                     source=src, generator=torch.Generator(device).manual_seed(args.seed + len(out_text)))
            for (_, k, text), tokens in zip(chunk, new[:, 1:].cpu().numpy()):
                end = np.flatnonzero(tokens == st.END)
                if not end.size:
                    continue
                tokens = tokens[:end[0]]
                split = [w[w != st.WORD] for w in np.split(tokens, np.flatnonzero(tokens == st.WORD))]
                split = [w for w in split if len(w)]
                if len(split) != len(text.split()):
                    continue
                for w, t in zip(split, text.split()):
                    out_text.append(t)
                    out_hand.append(k)
                    out_tokens.append(w.astype(np.int16))
            print(f"temperature {temperature}: {min(i + args.batch, len(todo))}/{len(todo)} pairs, {len(out_text)} words", flush=True)
    np.savez(args.out, text=np.array(out_text), hand=np.array(out_hand), names=np.array(names),
             lens=np.array([len(t) for t in out_tokens]), tokens=np.concatenate(out_tokens),
             merges=np.array(ckpt["merges"]), grid=cfg.grid, hands=json.dumps(hands))
    print(f"-> {args.out}")


def plain(text):
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text.lower() if c.isalnum() and not unicodedata.combining(c))


def same(read, text):
    a, b = plain(read), plain(text)
    # TrOCR often reads a trailing comma or "!" as one more letter or digit.
    return bool(b) and (a == b or (text[-1] in ".,!?:;" and len(a) == len(b) + 1 and a.startswith(b)))


def ink(tokens, st):
    points = st.decode_word(tokens)
    return [resample(s, max(1, round(lengths(s)[-1] / P.SPACING))) for s in to_strokes(points)]


def x_height(records):
    """pengpt.check's measure: the median 2nd to 98th percentile height of the ink of words in short letters only."""
    downs = [np.concatenate(r["strokes"]) for r in records if len(r["label"]) >= 2 and set(r["label"]) <= P.SHORT_LETTERS]
    return float(np.median([np.quantile(d[:, 1], 0.98) - np.quantile(d[:, 1], 0.02) for d in downs if len(d) >= 3]))


def filter_words(args):
    from tools.legible import Reader, picture
    z = np.load(args.raw)
    st = P.ScribeTokenizer(grid=float(z["grid"]), merges=z["merges"].tolist())
    names, texts, hand = z["names"].tolist(), z["text"].tolist(), z["hand"]
    tokens = np.split(z["tokens"].astype(np.int64), np.cumsum(z["lens"])[:-1])
    reader, keep = Reader(P.resolve_device("auto"), args.reader), []
    reader.model.half()
    for i in range(0, len(texts), args.batch):
        rows = range(i, min(i + args.batch, len(texts)))
        read = reader.read([picture(st.decode_word(tokens[r])) for r in rows], batch=args.batch)
        keep += [r for r, got in zip(rows, read) if same(got, texts[r])]
        print(f"read {rows[-1] + 1}/{len(texts)}, kept {len(keep)}", flush=True)
    records = [dict(id=f"{names[hand[r]]}-{r}", label=texts[r], writer=names[hand[r]], strokes=ink(tokens[r], st)) for r in keep]
    # the teacher writes a little small; a hand drawn in the app or read from a photo arrives at x-height 0.123
    before = x_height(records)
    for r in records:
        r["strokes"] = [resample(s, max(1, round(lengths(s)[-1] / P.SPACING))) for s in (np.asarray(q) * P.X_HEIGHT / before for q in r["strokes"])]
    save_strokes(records, args.out, unit=0.002, about="Words written by the upstream PenGPT hand model (Apache-2.0) in 1,192 hands and "
                 "blends of two, kept when TrOCR reads them back; baseline 0 and x-height 0.123")
    per = collections.Counter(r["writer"] for r in records)
    with open(args.out + ".json", "w") as f:
        json.dump(dict(words=len(records), read=len(texts), hands=len(per), min_words=min(per.values()), median_words=int(np.median(list(per.values()))),
                       reader=args.reader, x_height_written=before, scaled_by=P.X_HEIGHT / before, hands_detail=json.loads(str(z["hands"]))), f, indent=1)
    print(f"kept {len(records)} of {len(texts)} words in {len(per)} hands -> {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--teacher", default="hand.pt")
    g.add_argument("--text", required=True, help="glob of plain-text books the words are drawn from")
    g.add_argument("--virtual", type=int, default=808, help="hands made by blending two of the teacher's")
    g.add_argument("--pairs", type=int, default=60, help="two-word texts written in each hand")
    g.add_argument("--batch", type=int, default=512)
    g.add_argument("--seed", type=int, default=1337)
    g.add_argument("--out", default="raw.npz")
    f = sub.add_parser("filter")
    f.add_argument("raw")
    f.add_argument("--reader", default="microsoft/trocr-small-handwritten")
    f.add_argument("--batch", type=int, default=128)
    f.add_argument("--out", default="distill.hand.parquet")
    args = p.parse_args()
    generate(args) if args.command == "generate" else filter_words(args)


if __name__ == "__main__":
    main()
