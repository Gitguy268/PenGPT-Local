<div align="center">

# PenGPT Local

Any text in your own handwriting, written on your device. Draw three words or show it a photo, and it writes the rest in that hand, with every letter a little different each time.

[Open the app](https://gitguy268.github.io/PenGPT-Local/) · [Offline app](https://github.com/Gitguy268/PenGPT-Local/releases/latest/download/PenGPT-Local.html) · [Hugging Face](https://huggingface.co/Lucasgitguy-co/PenGPT-Local) · [Install](#install) · [Results](#results)

[![CI](https://github.com/Gitguy268/PenGPT-Local/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/PenGPT-Local/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Model](https://img.shields.io/badge/model-2.0M_parameters-informational)
![Runs offline](https://img.shields.io/badge/runs-offline-success)

![The app writing a note in a hand copied from a photo of a letter](static/clone_app.png)

</div>

This is a fork of Sam Greydanus's [PenGPT](https://github.com/greydanus/pengpt), a small transformer that writes with pen strokes one move at a time. It adds a 2,001,164-parameter model I trained to copy a hand. It reads a few of your words as ink, then writes new text in that hand. Give it twelve or more words and it can also learn the hand, which takes about 15 seconds and gets closer. Each pen move is sampled, so writing the same word twice gives two different words, the way a person writes. It does not paste your letters back.

The model runs in the page, in plain numpy, or in ONNX Runtime, OpenVINO, MLX and a GGUF file. Nothing is sent anywhere: the app keeps your hand in the browser's storage, and the command line reads and writes a plain JSON file.

## What it does

| | In the app | On the command line |
|---|---|---|
| Copy a hand you draw | three boxes with a baseline and an x-height guide | `--like hand.json` |
| Learn a hand | add words up to 24, then learn my hand | `inference/hand.py learn hand.json --model clone.npz` |
| Copy a hand from a photo | from a photo (a 4-bit InkSight, 274 MB, downloaded when you use it) | `inference/hand.py photo.jpg` saves `hand.json` |
| A new version each time | write again | `--seed` |
| Mix two hands | mix with, from a little to a lot | `--mix other.json:0.5`, or a learned hand from `--writers` |
| Accents and symbols | é ü ñ ç å ø € ¿ ¡ and quotes | the same |
| Pen pressure | lines that get thinner in fast and upward strokes | the same |
| A font of your hand | | `python -m tools.font hand.json --model clone.npz --out my-hand.ttf` |
| Lined page | ruled lines, wobble, save svg or png | `--page` |
| Pen plotter | g-code and a plotter svg, A4 in mm | `--gcode`, `--plotter`, `--paper` |
| Replay | replay, animated svg | `--animate` |

The app also has the 1,900 hands the model learned to pick from, and a slider from neat to loose.

## Install

The app needs no install. Open [the hosted app](https://gitguy268.github.io/PenGPT-Local/), or download [PenGPT-Local.html](https://github.com/Gitguy268/PenGPT-Local/releases/latest/download/PenGPT-Local.html) and double-click it: the model is inside the file and works offline. Only reading a photo needs the internet, to fetch the 274 MB reader from Hugging Face.

The command line needs Python 3 and numpy (I use 3.12):

```sh
git clone https://github.com/Gitguy268/PenGPT-Local && cd PenGPT-Local
python3 -m venv .venv && source .venv/bin/activate
pip install numpy
curl -fLO https://huggingface.co/Lucasgitguy-co/PenGPT-Local/resolve/main/clone.npz
python inference/pen.py write "Dear Sam, see you soon" --like static/sample_print_hand.json --out note.svg
```

`static/sample_print_hand.json` holds five words traced from [a photo](static/sample_print.jpg). Save your own from the app (save hand), or trace a photo:

```sh
pip install -e '.[photo]'
python -m tools.download photo        # InkSight weights for the command line, 674 MB, checked by SHA-256
python inference/hand.py my-note.jpg --model clone.npz --out me
python inference/pen.py write "Back at six" --like me.json --page --animate --out back.svg
python inference/pen.py write "Back at six" --like me.json --gcode back.gcode --plotter back-plot.svg
```

With twelve words or more in the file, let the model learn the hand first. Only 128 numbers change, and they are saved in the same file, so `--like me.json` uses them from then on:

```sh
python inference/hand.py learn me.json --model clone.npz
pip install -e '.[font]'
python -m tools.font me.json --model clone.npz --name "My hand" --out my-hand.ttf
```

The font has three versions of every character and switches between them while you type, in apps that support contextual alternates.

Use your own hand, or one you have permission to reproduce. Do not use it for signatures or to pass writing off as someone else's.

<details>
<summary>Other formats</summary>

| Format | Files on Hugging Face | Run it |
|---|---|---|
| numpy, 8-bit | `clone.npz` | `python inference/pen.py write ...` (numpy only) |
| PyTorch | `clone.pt` | `python pengpt.py sample --checkpoint clone.pt --text "Hello"` |
| safetensors | `model.safetensors`, `config.json`, `tokenizer.json` | `Pen("config.json")` in `inference/pen.py` |
| GGUF | `gguf/clone-f32.gguf`, `gguf/clone-q8_0.gguf` | `python inference/pen.py write ... --model gguf/clone-f32.gguf` (`pip install gguf`) |
| ONNX | `onnx/model.onnx`, `onnx/model.int8.onnx` | `python inference/backends.py "Hello" --runtime onnx --dir .` |
| OpenVINO | `openvino/model.xml`, `model.bin` | `python inference/backends.py "Hello" --runtime openvino --dir .` |
| MLX | `mlx/` | `python inference/backends.py "Hello" --runtime mlx --dir .` |

The GGUF files use a `pengpt` architecture that llama.cpp and Ollama do not know; `inference/pen.py` reads them. The ONNX graph takes the whole sequence and returns the next move, so any ONNX runtime can drive it; `inference/backends.py` does the sampling, copying and drawing. `pip install -e '.[formats]'` or `'.[mlx]'` installs the runtimes.

</details>

## Results

I set these gates before training. The model is published either way, with the scores.

| Gate | Test | Pass at | Version 2 | Version 2.1 |
|---|---|---|---|---|
| G1 copies a hand | style rank of the true writer among 16 held-out hands, after 3 of their words ([transfer.py](tools/transfer.py)) | 3.0 or better (chance is 8.5) | 1.39 | 1.35, the true writer first 81% of the time: pass |
| G2 legible | character error of held-out words read by TrOCR-large, student against teacher ([legible.py](tools/legible.py)) | at most the teacher's + 0.05 | 0.074, teacher 0.042 | 0.074, teacher 0.042: pass |
| G3 not a carbon copy | a copied word's distance from the ink it read, against two writings of one word by one teacher hand; ten copies all different ([clone_eval.py](tools/clone_eval.py)) | 50% or more, 10 of 10 | 127%, 10 of 10 | 113%, 10 of 10: pass |
| G4 formats | greedy pen moves of every float format against PyTorch on 20 prompts ([formats.py](tools/formats.py)) | identical | 20 of 20 | 20 of 20 in PyTorch, safetensors, GGUF F32, ONNX, OpenVINO and MLX: pass |
| G5 learning helps | error on held-out words of six real writers after learning 12 of their words, against reading 3 | lower for at least 5 of 6 | not in it | lower for 6 of 6: pass |
| G6 accents | the right mark over the right letter, 200 words in held-out hands ([accents.py](tools/accents.py)) | 90% | 3% | 97.5%: pass |
| G7 browser | the app's style gradients against PyTorch | within 0.001 | not in it | 0.000006: pass |

All seven pass. G1 and G3 use hands held out of training, but the teacher wrote those hands and some are blends of two of its own, so both numbers are kinder than real handwriting would be. The photos below are the better guide. G3 on its own would also pass for a model that ignores the hand it reads, which is why it sits next to G1. G2 measures writing in hands the model learned. On version 2's words, the 60 copies G3 writes read back at a character error of 0.040, against 0.074 for version 2. On its own words, some of them accented, that is 0.125.

G5 uses the [six sheets](https://github.com/Gitguy268/LvW-Handwriting) this model was not trained on. With 6 words instead of 12, learning did not reliably help. For G6 a script checks where each mark is, and I looked at all 200 words: one misses its mark. The ring on å is the weak one. It is so small that 18 of 21 look like a tick, and with those counted as wrong the score is 90.5%. My first training run got 76%. After that I changed the order in which marks are drawn and showed marked words three times as often, so G6 is not an untouched test. 56 of its 71 different words never occur in training.

Real handwriting, from the two public-domain photos in `static/`. The top line of each is the ink traced from the photo. The three lines under it are the model writing a new sentence in that hand, at the default settings and three seeds.

![Words traced from a printed note, then the model writing a sentence three times in that hand](static/clone_print.svg)

![Words traced from a cursive letter, then the model writing a sentence three times in that hand](static/clone_cursive.svg)

Copies of single words from held-out hands. The left column is the ink the model read; the other two are copies:

![Words a held-out hand wrote, and two copies of each](static/clone_sheet.png)

<details>
<summary>Every format, tokens and legibility</summary>

The 8-bit files (`clone.npz`, the q8_0 GGUF and the int8 ONNX) take slightly different pen moves than the float weights. On 60 words their character error is no worse than that of the float weights.

| Format | Same tokens as PyTorch | Moves in step before the first difference | Character error | Seconds |
|---|---|---|---|---|
| PyTorch, clone.pt | 20/20 | 100% | 0.110 | |
| numpy, model.safetensors | 20/20 | 100% | 0.126 | 91.7 |
| numpy, gguf/clone-f32.gguf | 20/20 | 100% | 0.126 | 41.6 |
| numpy, gguf/clone-q8_0.gguf | 0/20 | 25% | 0.100 | 130.3 |
| numpy, clone.npz (8-bit) | 2/20 | 33% | 0.115 | 115.3 |
| ONNX Runtime, onnx/model.onnx | 20/20 | 100% | 0.126 | 176.6 |
| ONNX Runtime, onnx/model.int8.onnx | 0/20 | 12% | 0.087 | 75.9 |
| OpenVINO, openvino/model.xml | 20/20 | 100% | 0.126 | 122.0 |
| MLX, mlx/model.safetensors | 20/20 | 100% | 0.126 | 105.3 |

Greedy writing of 20 prompts, half with no writer and half with writers 1 to 10, against PyTorch on CPU. Character error: 60 held-out words, each in its own writer's hand, read by microsoft/trocr-large-handwritten. These words include accented ones, which TrOCR reads badly, so the errors can't be compared with version 2's table. The Mac was busy with other work, so the seconds only say that each one runs.

</details>

## Tested

| What | How | Result |
|---|---|---|
| Tests | `pytest tests web/test_web.py`: 105 tests, including the browser's JavaScript pen against the numpy pen | pass |
| Offline app | [web/e2e.mjs](web/e2e.mjs) in headless Chromium on `PenGPT-Local.html` from file://: draw three words, write in that hand, write again, mix, lined page, SVG, PNG, animated SVG, G-code, plotter SVG, replay, save and open a hand, hand kept after reload, learn a hand, open a learned hand | 21 of 21 |
| Photo in the browser | the hosted app with [sample_print.jpg](static/sample_print.jpg), the reader on WebGPU (Apple M4) | read 12 words, 6 of them with mistakes that the app asks you to fix, then wrote in that hand; 120 to 209 s while the Mac was also training, 19 s for 3 words in version 2 |
| Hosted app | the same test on gitguy268.github.io, five times, and once more with the photo reader downloaded from Hugging Face | 21 of 21 each time, 23 of 23 with the photo |
| Released offline app | `PenGPT-Local.html` from the v2.1.0 release against the file I tested | identical |
| Downloads | Hugging Face files against SHA256SUMS on the server; the model card's quick start in an empty folder; release files against my build | all match |
| CI | GitHub Actions on Ubuntu, Python 3.12 | 105 passed |
| Writing speed in the browser | a 12-word note in a copied hand, WebAssembly on an M4 | version 2: 0.74 s |
| Photo on the command line | `hand.py` on both sample photos, then `pen.py write --like` | 8 and 7 words traced |
| Formats | [tools/formats.py](tools/formats.py) `check`, 20 prompts against PyTorch | see Results |
| Photo reader ONNX | 6 words of sample_print.jpg: the fp32 graphs against PyTorch, and the 4-bit graphs | fp32 identical; 4-bit within 1.3 px on 224 px word images, same words |
| Training on Apple Silicon | 30,000 steps on MPS after the memory fix in pengpt.py | GPU memory flat at 10.9 GB |

## Not tested

| What | Why |
|---|---|
| Windows and Linux | I only ran the app and the command line on macOS. The app is plain HTML and pen.py needs only numpy. |
| Safari and Firefox | The browser test drives Chromium. |
| Reading a photo without WebGPU | The test browser had WebGPU, so the photo reader's WebAssembly fallback never ran. |
| A real pen plotter | I checked that the G-code parses and stays on the page. |
| Touch and stylus drawing | The browser test draws with a mouse. |
| Many real hands | Two photos only. |

<details>
<summary>How the model was made</summary>

There is no open, commercially usable set of pen strokes with many writers: IAM-OnDB and BRUSH are for non-commercial use, and the InkSight derenderings have no text labels. So I distilled. The teacher is PenGPT's own handwriting model, `hand.pt` (6.1M parameters, 1,192 hands, Apache-2.0), from [the upstream release](https://github.com/greydanus/pengpt/releases/tag/models-2026-11-16).

1. [tools/distill.py](tools/distill.py) `generate`: the teacher writes 60 two-word texts in each of its 1,192 hands and in 808 more hands made by blending two of its writer vectors. Each hand gets one temperature from 0.3 to 0.8, so some write neatly and some loosely. The words come from ten public-domain Project Gutenberg books, plus numbers.
2. `filter`: TrOCR-small reads every word back and only words it reads correctly stay, so the student does not learn the teacher's misspellings. Of 238,852 words, 133,630 (56%) were kept, at least 5 and a median of 68 for each hand. The teacher writes at an x-height of 0.111; the kept ink is scaled to 0.123, the size a drawn or photographed hand arrives at.
3. `pengpt.py train`: six layers, width 128, four words of one writer a sequence, and the writer dropped half the time, so the model has to pick up the hand from the words it is given. 30,000 steps on the M4's GPU, 3.6 hours. This was version 2.
4. [tools/marks.py](tools/marks.py): the teacher cannot write accents. It writes the bare letters of words from ten more books, TrOCR checks them, and the marks are drawn over the letters its attention points at. That gave 13,143 more words, 9,607 of them with a mark that is not ASCII.
5. [tools/grow.py](tools/grow.py) widens version 2 to eight words a sequence, and training goes on from there: 12,000 steps, then 8,000 with each mark drawn right after its letter and the marked words three times as often. 2.8 hours on the M4.

```sh
pip install -e '.[dev,eval,formats]'
python -m tools.download teacher --dir models
python -m tools.distill generate --teacher models/hand.pt --text 'data/text/*.txt' --out raw.npz
python -m tools.distill filter raw.npz --out distill.hand.parquet
python pengpt.py train --dataset distill.hand.parquet --out_dir v2 --device mps --no-compile --n_layer 6 --n_embd 128 --n_head 4 \
  --grid 0.02 --max_words 4 --max_seq_length 384 --source_dropout 0.5 --holdout 20 --steps 30000 --eval_every 2000 --batch_size 64
python -m tools.marks generate --hands raw.npz --teacher models/hand.pt --text 'data/more/*.txt' --plain 'data/text/*.txt' --out marks.npz
python -m tools.marks add marks.npz --bank distill.hand.parquet --out all.hand.parquet
python -m tools.grow v2/last.pt --dataset all.hand.parquet --max_words 8 --max_seq_length 640 --max_text_length 96 --out grown.pt
python pengpt.py train --resume grown.pt --dataset all.hand.parquet --out_dir train --device mps --no-compile \
  --steps 20000 --eval_every 1000 --batch_size 40 --learning_rate 3e-3 --embedding_lr 3e-3 --matrix_lr 0.02
python -m tools.formats export train/best.pt --out release
python -m tools.inksight_onnx export --tracer models/inksight --out release/photo
python web/standalone.py release/clone.npz PenGPT-Local.html
```

The books are listed in [NOTICE](NOTICE); download them as plain text from gutenberg.org into `data/text/`, the ten for the marks into `data/more/`. I trained in two runs, because I changed step 4 halfway; the commands do it in one.

</details>

## Ideas

Things I would like to add next. None of these are built.

- Line width from real stylus pressure, and a fountain pen look
- Scripts other than Latin, and the letters ß, æ and œ
- A long page that drifts and tires like a real hand, with the odd crossing-out
- Ghost ink that suggests the next words while you write on a tablet
- Neaten my notes: rewrite a photo of messy notes in the same hand, tidier
- Fill in cards, letters and PDF forms
- Plugins for tldraw, Excalidraw and Obsidian, and an MCP tool
- An installable PWA, and CoreML and LiteRT exports
- The same copying for drawings, with the sketch model
- An invisible watermark in generated ink

## Version 1

The first version was a 417,610-parameter model trained from scratch on one synthetic print alphabet. It is in the [v1.0.0 release](https://github.com/Gitguy268/PenGPT-Local/releases/tag/v1.0.0) and in `v1/` on Hugging Face.

## Credits and license

[Apache License 2.0](LICENSE). PenGPT is by Sam Greydanus; the [original documentation](UPSTREAM.md) covers the research, the larger models and the paper. The photo reader is [InkSight-Small-p](https://huggingface.co/Derendering/InkSight-Small-p) by Google Research (Apache-2.0). [NOTICE](NOTICE) lists every source.
