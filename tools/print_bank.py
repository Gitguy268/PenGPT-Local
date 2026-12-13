"""Generate PenGPT training examples from original single-line print lettering."""
import random
import string
import sys

import numpy as np

from strokes import lengths, resample, save_strokes

# Each hex pair is x,y on the design grid. Spaces lift the pen. Baseline 8, x-height 5.
GLYPHS = {
    "a": "44331304071838464348", "b": "00080413334447381807", "c": "4433130407183847",
    "d": "44331304071838474048", "e": "05454433130407183847", "f": "40201118 0333",
    "g": "443313040718384743494b1b0a", "h": "00080413334448", "i": "0308 0001",
    "j": "232a1b0b 2021", "k": "0008 430648", "l": "000718", "m": "0803041323343834536468",
    "n": "08030523334448", "o": "331304071838474433", "p": "0b030423334447381807",
    "q": "4433130407183847434b", "r": "0803052333", "s": "43331304153647381807",
    "t": "10172838 0333", "u": "03071838474348", "v": "032843", "w": "0328355863",
    "x": "0348 4308", "y": "0328431a0b", "z": "03430848",
    "A": "083068 1555", "B": "08004051534404 4455574808", "C": "5140100107184857",
    "D": "080030415257481808", "E": "50000858 0444", "F": "080050 0444",
    "G": "51401001071848575535", "H": "0008 5058 0454", "I": "0040 2028 0848",
    "J": "0050 4047381806", "K": "0008 500458", "L": "000858", "M": "0800356068",
    "N": "08005850", "O": "401001071848575140", "P": "08004051534404",
    "Q": "401001071848575140 3559", "R": "08004051534404 2458", "S": "514010010314455547481807",
    "T": "0060 3038", "U": "000718485750", "V": "003860", "W": "0028446880",
    "X": "0058 5008", "Y": "003460 3438", "Z": "00500858",
    "0": "301001071838474130", "1": "022028 0848", "2": "0110304143240848",
    "3": "004024344547381807", "4": "38300656", "5": "400004344547381807",
    "6": "4030010718384745341405", "7": "005018", "8": "3010010314344547381807051434434130",
    "9": "4334140301103041473818", ".": "0708", ",": "170809", "!": "0005 0708",
    "?": "011030414325 2728", "'": "1002", "-": "0545", ":": "0304 0708", "´": "0220",
    "ñ": "08030523334448 01103140", "Ç": "5140100107184857 283a2b1b",
    "é": "05454433130407183847 2130", "á": "44331304071838464348 2130",
    "ö": "331304071838474433 1011 3031", "ü": "03071838474348 1011 3031",
    "è": "05454433130407183847 1021", "ç": "4433130407183847 283a2b1b",
}


def lettering(text):
    x = 0
    for char in text:
        width = 0
        for line in GLYPHS[char].split():
            points = np.array(list(bytes.fromhex(line)))
            grid = np.column_stack((points >> 4, points & 15)).astype(float)
            width = max(width, grid[:, 0].max())
            grid[:, 1] -= 8
            grid[:, 0] += x - 0.12 * grid[:, 1]
            grid *= 0.024
            yield resample(grid, round(lengths(grid)[-1] / 0.01))
        x += width + 2


def bank(count=6000):
    rng = random.Random(1337)
    labels = dict.fromkeys(GLYPHS)
    while len(labels) < count:
        alphabet = rng.choice([string.ascii_lowercase] * 5 + [string.ascii_uppercase, string.digits,
                                                             string.ascii_lowercase + "ñéáöüèç"])
        text = "".join(rng.choices(alphabet, k=rng.randint(2, 10)))
        if rng.random() < 0.35:
            text = rng.choice(string.ascii_uppercase + "Ç") + text[1:]
        if rng.random() < 0.25:
            text += rng.choice(".,!?:-'´")
        labels[text] = None
    return [dict(id=t, label=t, writer="print", strokes=list(lettering(t))) for t in labels]


if __name__ == "__main__":
    save_strokes(bank(), sys.argv[1], unit=0.002, about="Synthetic print, baseline 0 and x-height 0.12")
