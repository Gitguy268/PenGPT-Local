"""Gate G6: does a copied hand get the right mark over the right letter? Geometry only, plus a sheet to look at.

A mark counts when its strokes have the right shape, sit clear of the x-height (a cedilla below the baseline) and are within about one and a
half letters of their own letter. Letter places come from typical letter widths, so this needs no attention from the model.

python -m tools.accents best.pt --out eval/accents.md --sheet eval/accents.svg
"""
import argparse
import collections
import os
import sys
import tempfile

import numpy as np

sys.path[:0] = [".", "inference"]
import pen as mini
from tools.clone_eval import hands
from tools.marks import bare

X = 0.123  # x-height in model units
WORDS = ("café élève était crème très là été fête forêt château noël naïf reçu façade garçon über schön für Tür größer mädchen "
         "señor niño mañana está sí él corazón também não coração pão avô às på också år många är över få smørbrød også blå før sær "
         "één ideeën coördinatie geïnd reünie financiële zoëven à où ça hôpital goût maître Ärger Öl Übung Élan Ça ¿Qué? ¿Dónde? ¡Hola! "
         "¡Sí! €5 €12,50 €99 €7.25 €340").split()
WORDS = [w for w in WORDS if not set(w) & set("ßæœ")]  # letters the teacher has no strokes for


def centres(text):
    w = np.array([0.45 if c in "ijlIt1.,!'" else 1.5 if c in "mwMW" else 1.25 if c.isupper() else 1.0 for c in text])
    return (np.cumsum(w) - w / 2) / w.sum(), w / w.sum()


def looks(mark, s):
    """Is this stroke (or, for a diaeresis, this pair) the mark? y grows downwards."""
    size, d = np.ptp(s, 0), s[-1] - s[0] if s[-1][0] >= s[0][0] else s[0] - s[-1]
    if mark == "acute":
        return size[1] > 0.02 and d[1] < -0.3 * size[1]
    if mark == "grave":
        return size[1] > 0.02 and d[1] > 0.3 * size[1]
    peak = s[np.abs(s[:, 0] - s[:, 0].mean()) < 0.25 * size[0] + 1e-6][:, 1].min(initial=9)
    if mark == "circumflex":
        return size[0] > 0.02 and peak < min(s[0, 1], s[-1, 1]) - 0.012
    if mark == "tilde":
        return size[0] > 1.3 * size[1] and size[0] > 0.04
    if mark == "ring":
        return np.hypot(*(s[-1] - s[0])) < 0.6 * size.max() and size.min() > 0.35 * size.max()
    raise KeyError(mark)


def missing(text, points):
    """The marks of the text that are not in the ink."""
    base, marks = bare(text)
    strokes = [points[a:b, :2] for a, b in mini.strokes(points)]
    if not strokes:
        return [m for _, m in marks]
    bad, ink = [], np.concatenate(strokes)
    opened = any(m == "opening" for _, m in marks)
    left, wide = ink[:, 0].min(), np.ptp(ink[:, 0])
    at, w = centres(("!" if opened else "") + base)
    for b, mark in marks:
        x, near = left + at[b + opened] * wide, max(0.8 * X, 1.5 * w[b + opened] * wide)
        close = [s for s in strokes if abs((s[:, 0].min() + s[:, 0].max()) / 2 - x) < near]
        high = [s for s in close if np.ptp(s, 0).max() < 1.1 * X and s[:, 1].max() < -0.8 * X]
        if mark == "opening":  # its dot is on top, its tail below the line
            first = [s for s in strokes if s[:, 0].min() < left + max(X, 2 * w[0] * wide)]
            ok = any(np.ptp(s, 0).max() < 0.5 * X and s[:, 1].mean() < -0.3 * X for s in first) and any(s[:, 1].max() > 0.1 * X and np.ptp(s[:, 1]) > 0.5 * X for s in first)
        elif mark == "euro":
            ok = sum(np.ptp(s[:, 0]) > 2 * np.ptp(s[:, 1]) and np.ptp(s[:, 0]) > 0.3 * X for s in close) >= 2
        elif mark == "slash":
            ok = any(np.ptp(s[:, 1]) > 0.7 * X and (s[-1] - s[0]).prod() < 0 and np.hypot(*(s[-1] - s[0])) > 0.9 * np.hypot(*np.diff(s, axis=0).T).sum() for s in close)
        elif mark == "cedilla":
            ok = any(s[:, 1].max() > 0.12 * X and s[:, 1].min() > -0.5 * X and np.ptp(s, 0).max() < X for s in close)
        elif mark == "diaeresis":
            small = [s for s in high if np.ptp(s, 0).max() < 0.5 * X]
            ok = any(0.1 * X < abs(a[:, 0].mean() - c[:, 0].mean()) < X for a in small for c in small)
        else:
            ok = any(looks(mark, s) for s in high)
        if not ok:
            bad.append(mark)
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--out")
    p.add_argument("--sheet")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        mini.export(args.checkpoint, os.path.join(tmp, "m.npz"))
        pen = mini.Pen(os.path.join(tmp, "m.npz"))
    found = hands(args.checkpoint, 7, 50, 0)
    rng, seen, wrong, placed, failed = np.random.default_rng(6), collections.Counter(), collections.Counter(), [], []
    for i in range(args.count):
        text = WORDS[i % len(WORDS)]
        words = found[i % len(found)]
        like = [(words[k][0], mini.encode(words[k][1], pen.grid, pen.merges)) for k in rng.permutation(len(words))[:7]]
        points = pen.write(text, "", 0.4, 5, i, like=like)[0]
        bad = missing(text, points)
        kinds = {m for _, m in bare(text)[1]}
        seen.update(kinds), wrong.update(set(bad)), failed.extend([f"{i}:{text}"] * bool(bad))
        placed.append(points + [1.3 * (i % 8), 0.55 * (i // 8), 0])
    good = args.count - len(failed)
    lines = [f"Accents: {good} of {args.count} words have every mark ({good / args.count:.0%}, pass at 90%).", "", "| Mark | Words | Missing |", "|---|---|---|"]
    lines += [f"| {m} | {k} | {wrong[m]} |" for m, k in seen.most_common()] + ["", "Failed: " + ", ".join(failed)]
    print("\n".join(lines))
    if args.out:
        open(args.out, "w").write("\n".join(lines) + "\n")
    if args.sheet:
        mini.svg(placed, args.sheet)


if __name__ == "__main__":
    main()
