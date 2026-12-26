import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from inference import pen as mini

SCRIPT = """
import fs from 'node:fs'
import {Pen, npz, accelerate, ribbon} from '%s'
const b = fs.readFileSync('tests/fixtures/tiny.model.npz')
const pen = new Pen(await npz(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)))
const draw = w => [...pen.raw(w.text, w.writer, [], 0, null, null, w.guidance)]
const wanted = JSON.parse(fs.readFileSync('tests/fixtures/tiny.model.json')), plain = wanted.map(draw)
await accelerate(pen)
const walks = JSON.parse(fs.readFileSync('%s'))
console.log(JSON.stringify([plain, wanted.map(draw), walks.map(w => [...pen.decode(w)]), JSON.parse(fs.readFileSync('%s')).map(s => ribbon(s, 0.0135))]))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_browser_pen_draws_the_same_tokens_and_the_same_curves_as_the_numpy_pen_with_and_without_its_wasm_kernel(tmp_path):
    page = open("web/index.html", encoding="utf-8").read()
    (tmp_path / "pen.mjs").write_text(page[page.index('id="pen">') + 9:page.index("</script>")], encoding="utf-8")
    rng, turn = np.random.default_rng(0), lambda rng, n: np.cumsum(rng.choice([-1, 0, 0, 0, 1], n)) % 8
    walks = [np.concatenate([[mini.DOWN, *turn(rng, rng.integers(0, 60)), mini.UP, *turn(rng, 3)] for _ in range(6)]).tolist() for _ in range(40)]
    walks += [[mini.DOWN, *[0] * 6, *[2] * 6, *[4] * 6, *[6] * 6, mini.UP], [mini.DOWN, *[6] * 9, *[2] * 9, mini.UP], [mini.DOWN, mini.UP], []]
    (tmp_path / "walks.json").write_text(json.dumps(walks))
    lines = [np.cumsum(rng.normal(0, 0.01, (n, 2)), 0) for n in (1, 2, 3, 40, 200)] + [np.array([[0, 0], [0, 0.1], [0, 0.1], [0, 0]])]
    (tmp_path / "lines.json").write_text(json.dumps([s.tolist() for s in lines]))
    out = subprocess.run(["node", "--input-type=module", "-e", SCRIPT % (tmp_path / "pen.mjs", tmp_path / "walks.json", tmp_path / "lines.json")], capture_output=True, text=True, check=True)
    wanted = [w["tokens"] for w in json.load(open("tests/fixtures/tiny.model.json"))]
    plain, fast, drawn, inked = json.loads(out.stdout)
    assert [plain, fast] == [wanted, wanted]
    for s, got in zip(lines, inked):
        assert np.allclose(got, mini.ribbon(s, 0.0135), atol=1e-9)
    pen = mini.Pen("tests/fixtures/tiny.model.npz")
    for walk, got in zip(walks, drawn):
        want = pen.decode(walk)
        assert len(got) == want.size and np.abs(np.array(got).reshape(-1, 3) - want).max(initial=0) < 1e-6


CLONE = """
import fs from 'node:fs'
import {Pen, npz, encode} from '%s'
const job = JSON.parse(fs.readFileSync('%s')), b = fs.readFileSync(job.model)
const pen = new Pen(await npz(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)))
const words = []
for await (const p of pen.write(job.text, 'a', 0, null, 0, 2, pen.like(job.like), ['b', pen.like(job.like.slice(1)), 0.4])) words.push([...p])
console.log(JSON.stringify({encoded: job.words.map(w => encode(w, job.grid, job.merges)),
  liked: pen.like(job.like).map(([t, k]) => [t, k]), primed: pen.primed(pen.like(job.like), ['hi', 'there'], [Array(30).fill(3)]), mixed: [...pen.raw('cat', 'a', job.prefix, 0, null, null, null, null, null, null, ['cat', 'b', [], 0.5])], words}))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_browser_pen_encodes_copies_and_mixes_hands_as_the_numpy_pen_does(tmp_path):
    import pengpt as P
    page = open("web/index.html", encoding="utf-8").read()
    (tmp_path / "pen.mjs").write_text(page[page.index('id="pen">') + 9:page.index("</script>")], encoding="utf-8")
    rng = np.random.default_rng(3)
    words = [mini.to_points([np.cumsum(rng.normal(0, 0.02, (rng.integers(1, 30), 2)), 0) + rng.normal(0, 0.1, 2) for _ in range(rng.integers(1, 5))])
             for _ in range(60)]
    merges = P.learn_merges([P.ScribeTokenizer(grid=0.02).encode_word(w) for w in words], 40, min_count=2)
    like = [{"text": t, "strokes": [np.cumsum(rng.normal(0, 0.012, (6, 2)), 0).tolist()]} for t in ("ox", "ab", "c")]
    import torch
    from dataclasses import asdict
    torch.manual_seed(0)
    st = P.ScribeTokenizer(grid=0.02, merges=[(0, 0, 10), (10, 2, 11)])
    model = P.PenTransformer(P.ModelConfig(n_layer=2, n_head=2, n_embd=64, n_sources=3, pen_pos_jitter=0, vocab_size=st.vocab_size, block_size=80,
                                           context_vocab_size=258, context_block_size=51))
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3)
    P.attach_pen_deltas(model, st)
    P.save_checkpoint(tmp_path / "m.pt", model, asdict(P.DataConfig(max_seq_length=80)), st.merges, step=1, sources=["", "a", "b"])
    mini.export(tmp_path / "m.pt", tmp_path / "m.npz")
    pen = mini.Pen(str(tmp_path / "m.npz"))
    prefix = [mini.encode(mini.to_points([[[0, 0], [0.03, 0.01]]]), pen.grid, pen.merges).tolist()]
    job = {"words": [w.ravel().tolist() for w in words], "grid": 0.02, "merges": np.ravel(merges).tolist(), "like": like, "prefix": prefix, "text": "hi there you", "model": str(tmp_path / "m.npz")}
    (tmp_path / "job.json").write_text(json.dumps(job))
    out = subprocess.run(["node", "--input-type=module", "-e", CLONE % (tmp_path / "pen.mjs", tmp_path / "job.json")], capture_output=True, text=True, check=True)
    got = json.loads(out.stdout)
    assert got["encoded"] == [mini.encode(w, 0.02, merges).tolist() for w in words]
    assert got["liked"] == [[t, k.tolist()] for t, k in pen.like(like)]
    mixed = pen.raw("cat", "a", prefix, mix=("cat", "b", [], 0.5))[0]
    assert got["mixed"] == mixed.tolist() and len(set(mixed.tolist())) >= 3
    want = pen.write("hi there you", "a", like=pen.like(like), mix=("b", pen.like(like[1:]), 0.4))
    texts, kept = pen.primed(pen.like(like), ["hi", "there"], [[3] * 30])
    assert got["primed"] == [texts, [k.tolist() for k in kept]] and 0 < len(texts) < len(like)
    # a random model never ends a word, so this checks that both write empty words the same way
    assert len(got["words"]) == len(want) and all(np.abs(np.array(g).reshape(-1, 3) - w).max(initial=0) < 1e-5 for g, w in zip(got["words"], want))


LEARN = """
import fs from 'node:fs'
import {Pen, npz, accelerate} from '%s'
const job = JSON.parse(fs.readFileSync('%s')), b = fs.readFileSync(job.model)
const pen = new Pen(await npz(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)))
const slopes = () => job.words.map(([t, k]) => pen.slope(t, k, Float32Array.from(job.style)))
const plain = slopes()
await accelerate(pen)
const fast = slopes(), out = []
for await (const s of pen.learn(job.words, 5)) out.push(s.loss)
console.log(JSON.stringify([plain, fast].map(r => r.map(s => ({...s, grad: [...s.grad]}))).concat([out])))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_browser_learns_a_hand_with_the_gradients_pytorch_gives(tmp_path):
    from inference import hand
    page = open("web/index.html", encoding="utf-8").read()
    (tmp_path / "pen.mjs").write_text(page[page.index('id="pen">') + 9:page.index("</script>")], encoding="utf-8")
    rng, model = np.random.default_rng(5), "tests/fixtures/tiny.model.npz"
    pen, texts = mini.Pen(model), ["cat", "of", "house"]
    points = [mini.to_points([np.cumsum(rng.normal(0, 0.02, (n, 2)), 0) for n in (7, 3)]) for _ in texts]
    style = pen.w["writer_emb.weight"][0] + rng.normal(0, 0.5, pen.hd * pen.n_head)
    words = [[t, np.asarray(mini.encode(p, pen.grid, pen.merges)).tolist()] for t, p in zip(texts, points)]
    (tmp_path / "job.json").write_text(json.dumps(dict(model=model, words=words, style=style.tolist())))
    out = subprocess.run(["node", "--input-type=module", "-e", LEARN % (tmp_path / "pen.mjs", tmp_path / "job.json")], capture_output=True, text=True)
    assert not out.stderr, out.stderr
    plain, fast, losses = json.loads(out.stdout)
    for got in (plain, fast):
        for one, text, p in zip(got, texts, points):
            loss, n, grad = hand.slope(pen, text, p, style)
            assert one["n"] == n and abs(one["loss"] - loss) < 1e-3 * loss
            assert np.linalg.norm(np.array(one["grad"]) - grad) < 1e-3 * np.linalg.norm(grad)
    assert losses[-1] < losses[0]
    seen = []
    hand.fit_style(pen, texts, points, steps=5, watch=lambda step, loss: seen.append(loss))
    assert np.allclose(seen[:5], losses, rtol=2e-3)
