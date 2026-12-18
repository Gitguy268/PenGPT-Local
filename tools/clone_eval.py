"""Gate G3, not a carbon copy: does a copied hand vary the way real writing varies?

The student reads `prime` words of a held-out hand and writes the first of them again, at its default variation (temperature 0.5,
top 5). The copy is measured against the real ink of that word, and against a second copy. The yardstick is the teacher writing a word
twice in one of its own hands at the same settings: two writings of one word by one hand. Passes when the copy is at least half that
far from the real ink and ten copies of one word are all different.

python -m tools.clone_eval best.pt --teacher hand.pt --out eval/clone.md
"""
import argparse
import os
import sys
import tempfile

import numpy as np

sys.path[:0] = [".", "inference"]
import pengpt as P
from inference import pen as mini
from tools.legible import Reader, errors, picture


def ink(points, step=0.005):
    """The pen-down path of a word, a point every `step`, its left edge at x = 0."""
    out = []
    for a, b in mini.strokes(points):
        s = points[a:b, :2]
        if len(s) == 1:
            out.append(s)
            continue
        seg = np.diff(s, axis=0)
        n = np.maximum(1, (np.hypot(*seg.T) / step).astype(int))
        out += [s[i] + seg[i] * np.linspace(0, 1, n[i], endpoint=False)[:, None] for i in range(len(seg))] + [s[-1:]]
    xy = np.concatenate(out) if out else np.zeros((1, 2))
    return xy - [xy[:, 0].min(), 0]


def apart(a, b):
    """Mean distance from each point of one word's ink to the nearest point of the other's, both ways, in model units (x-height 0.123)."""
    a, b = ink(a), ink(b)
    d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return float(d.min(1).mean() + d.min(0).mean()) / 2


def hands(checkpoint, prime, most, seed, dataset="", holdout=0):
    """Held-out hands with more than `prime` words, each a list of (text, points)."""
    _, _, cfg, ckpt = P.load_for_sampling(checkpoint, "cpu")
    cfg.dataset, cfg.holdout = dataset or cfg.dataset, holdout or cfg.holdout
    test = P.create_datasets(cfg, merges=ckpt["merges"], sources=ckpt["sources"])[1]
    out = [[(d.bank_texts[i], np.asarray(d.bank_points[i], float)) for i in g] for d in test.unseen.values() for g in d.groups if len(g) > prime]
    rng = np.random.default_rng(seed)
    return [out[i] for i in rng.permutation(len(out))[:most]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--teacher", required=True)
    p.add_argument("--hands", type=int, default=60)
    p.add_argument("--prime", type=int, default=3)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="", help="read held-out hands from these files, not the checkpoint's own")
    p.add_argument("--holdout", type=int, default=0, help="hold out one writer in this many, in place of the checkpoint's own setting")
    p.add_argument("--out", default="eval/clone.md")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for name, path in (("student", args.checkpoint), ("teacher", args.teacher)):
            mini.export(path, os.path.join(tmp, f"{name}.npz"))
        student, teacher = (mini.Pen(os.path.join(tmp, f"{n}.npz")) for n in ("student", "teacher"))
    found = hands(args.checkpoint, args.prime, args.hands, args.seed, args.dataset, args.holdout)
    if not found:
        raise SystemExit(f"no held-out hand has more than {args.prime} words")
    rng, rows, sheet, read = np.random.default_rng(args.seed), [], [], []
    write = lambda pen, text, writer, seed, like=(): pen.write(text, writer, args.temperature, args.top_k, seed, like=like)[0]
    for k, words in enumerate(found):
        primed = [words[i] for i in rng.choice(len(words), args.prime, replace=False)]
        like = [(t, mini.encode(pts, student.grid, student.merges)) for t, pts in primed]
        text, real = primed[0][0], primed[0][1]
        one, two = write(student, text, "", 2 * k, like), write(student, text, "", 2 * k + 1, like)
        hand = teacher.writers[1 + rng.integers(len(teacher.writers) - 1)]
        t1, t2 = write(teacher, text, hand, 2 * k), write(teacher, text, hand, 2 * k + 1)
        if not (len(one) and len(two) and len(t1) and len(t2)):
            continue
        rows.append((apart(one, real), apart(one, two), apart(t1, t2)))
        read += [(text, one), (text, two)]
        if len(sheet) < 8:
            sheet.append((text, real, one, two))
    like = [(t, mini.encode(pts, student.grid, student.merges)) for t, pts in found[0][:args.prime]]
    copies = [write(student, found[0][0][0], "", 100 + s, like) for s in range(args.samples)]
    distinct = len({c.round(4).tobytes() for c in copies})
    copy, self_, teach = (float(np.mean(c)) for c in zip(*rows))
    passed = copy >= 0.5 * teach and distinct == args.samples
    # not part of the gate: can the copies be read? G2 only reads words written in hands the model learned
    import torch
    seen = Reader("mps" if torch.backends.mps.is_available() else "cpu").read([picture(p) for _, p in read])
    wrong, exact = errors(seen, [t for t, _ in read])
    lines = ["| Measure | Value |", "|---|---|",
             f"| Copy to the real ink of the same word | {copy:.4f} |",
             f"| Copy to a second copy | {self_:.4f} |",
             f"| Teacher: two writings of one word by one hand | {teach:.4f} |",
             f"| Copy distance as a share of the teacher's | {copy / teach:.0%} (pass at 50% or more) |",
             f"| Different copies of '{found[0][0][0]}' in {args.samples} | {distinct} |",
             f"| G3 | {'PASS' if passed else 'FAIL'} |",
             f"| Copies read back by TrOCR-large (not part of the gate): character error, words exact | {wrong:.3f}, {exact:.1%} |"]
    note = (f"\n\n{len(rows)} held-out hands, each read from {args.prime} of its words; the first of those words is written again at "
            f"temperature {args.temperature}, top {args.top_k}. Distances are mean nearest-point distances between the inks, in model units "
            f"(an x-height is 0.123).\n")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + note)
    print("\n".join(lines))
    from PIL import Image, ImageDraw, ImageFont
    tiles = [[picture(p) for p in (real, one, two)] for _, real, one, two in sheet]
    w, h = max(t.width for row in tiles for t in row), max(t.height for row in tiles for t in row)
    out = Image.new("RGB", (3 * w, 40 + len(tiles) * h), "white")
    draw, font = ImageDraw.Draw(out), ImageFont.load_default(size=24)
    for c, label in enumerate(["real ink it read", "copy", "another copy"]):
        draw.text((c * w + 12, 8), label, fill="#555", font=font)
    for r, row in enumerate(tiles):
        for c, t in enumerate(row):
            out.paste(t, (c * w, 40 + r * h))
    out.save(os.path.splitext(args.out)[0] + ".png")


if __name__ == "__main__":
    main()
