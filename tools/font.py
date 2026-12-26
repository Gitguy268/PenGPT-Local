"""A font of a hand: every character written three times by the pen, taking turns as you type, so that the two l's in "hello" differ.

python -m tools.font hand.json --model clone.npz --name "My hand" --out my-hand.ttf

The letters stand apart as in print: a font cannot join them the way the pen does when it writes whole words.
"""
import argparse
import sys

import numpy as np

sys.path[:0] = [".", "inference"]
from inference import pen as mini
from tools.clone_eval import apart

CHARS = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;'\"()-/#+=€"
         "àáâãäåçèéêëìíîïñòóôõöøùúûüÀÁÂÃÄÅÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜ¿¡")
SAME = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}
SCALE = 480 / 0.123  # font units, 1000 an em, in a model unit: an x-height is 480
SIDE = 45  # font units of white on each side of a letter


def versions(pen, char, writer, like, n, tries, seed):
    """n writings of one character out of `tries`: those most like all the others, since a slip of the pen looks like none of them."""
    found = []
    for k in range(tries):
        turn = like[k % len(like):] + like[:k % len(like)] if like else []
        given, ink = pen.primed(turn, [char], [])
        words = pen.tokens(" ".join(given + [char]), writer, ink, 0.5, 5, np.random.default_rng([seed, ord(char), k]))
        points = pen.decode(words[0]) if len(words) == 1 else np.zeros((0, 3))
        if (points[:, 2] == 1).any():
            found.append(points)
    far = [sum(apart(a, b) for b in found) for a in found]
    return [found[i] for i in np.argsort(far)[:n]]


def outlines(points, width):
    """A character's strokes as contours in font units, its left edge at SIDE, and how wide it is."""
    shapes = [mini.ribbon(points[a:b, :2], width) for a, b in mini.strokes(points)]
    left, right = min(s[:, 0].min() for s in shapes), max(s[:, 0].max() for s in shapes)
    return [np.rint((s - [left, 0]) * [SCALE, -SCALE] + [SIDE, 0]).astype(int) for s in shapes], round((right - left) * SCALE + 2 * SIDE)


def build(drawn, name, path, width=0.016):
    """drawn: {character: [points, ...]}, saved as a TrueType font whose `calt` feature deals out the versions in turn."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    glyphs, metrics, cmap, turns = {".notdef": TTGlyphPen(None).glyph(), "space": TTGlyphPen(None).glyph()}, {".notdef": (400, 0), "space": (330, 0)}, {32: "space", 160: "space"}, []
    for char, written in drawn.items():
        names = [f"uni{ord(char):04X}" + (f".v{k}" if k else "") for k in range(len(written))]
        cmap[ord(char)] = names[0]
        for glyph, points in zip(names, written):
            shapes, advance = outlines(points, width)
            pen = TTGlyphPen(None)
            for s in shapes:
                s = s[np.r_[True, (np.diff(s, axis=0) != 0).any(1)]]
                pen.moveTo(tuple(s[0].tolist()))
                for q in s[1:].tolist():
                    pen.lineTo(tuple(q))
                pen.closePath()
            glyphs[glyph] = pen.glyph()
            glyphs[glyph].flags[0] |= 0x40  # OVERLAP_SIMPLE: strokes cross
            metrics[glyph] = advance, min(s[:, 0].min() for s in shapes)
        if len(names) == 3:
            turns.append(names)
    cmap.update({ord(a): cmap[ord(b)] for a, b in SAME.items() if ord(b) in cmap})
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(list(glyphs))
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=1100, descent=-500)
    fb.setupNameTable(dict(familyName=name, styleName="Regular", uniqueFontIdentifier=f"PenGPT Local {name}", fullName=name, version="Version 1.0",
                           psName="".join(c for c in name if c.isascii() and c.isalnum()) or "Hand"))
    fb.setupOS2(sTypoAscender=1100, sTypoDescender=-500, usWinAscent=1300, usWinDescent=700, sxHeight=480, sCapHeight=880)
    fb.setupPost()
    if turns:
        first, second, third = (" ".join(names) for names in zip(*turns))
        fb.addOpenTypeFeatures(f"feature calt {{ @a = [{first}]; @b = [{second}]; @c = [{third}]; sub @a @a' by @b; sub @a space @a' by @b;"
                               f" sub @b @a' by @c; sub @b space @a' by @c; }} calt;")
    fb.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hand", help="a hand .json from the app or hand.py, better after `hand.py learn`; or a writer's name")
    p.add_argument("--model", default="clone.npz")
    p.add_argument("--name", default="My hand")
    p.add_argument("--chars", default=CHARS)
    p.add_argument("--tries", type=int, default=8, help="writings of each character to choose three from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="hand.ttf")
    args = p.parse_args()
    pen = mini.Pen(args.model)
    writer, like, _ = mini.hand_of(pen, args.hand)
    drawn = {c: versions(pen, c, writer, like, 3, args.tries, args.seed) for c in args.chars}
    missing = "".join(c for c, v in drawn.items() if not v)
    build({c: v for c, v in drawn.items() if v}, args.name, args.out)
    print(f"{len(drawn) - len(missing)} characters, {sum(map(len, drawn.values()))} glyphs -> {args.out}" + (f"; could not write {missing}" if missing else ""))


if __name__ == "__main__":
    main()
