# Copying a hand: the numpy encoder, priming with someone's words, mixing two hands and the page outputs.
import json
import xml.etree.ElementTree as ET

import numpy as np

import pengpt as P
from inference import pen as mini

TINY = "tests/fixtures/tiny.model.npz"


def word(rng, n_strokes=3):
    strokes = [np.cumsum(rng.normal(0, 0.02, size=(rng.integers(1, 30), 2)), 0) + rng.normal(0, 0.1, 2) for _ in range(n_strokes)]
    return mini.to_points(strokes)


def test_the_numpy_encoder_gives_the_tokens_the_training_tokenizer_gives():
    rng = np.random.default_rng(0)
    words = [word(rng, rng.integers(1, 5)) for _ in range(60)]
    merges = P.learn_merges([P.ScribeTokenizer(grid=0.02).encode_word(w) for w in words], 40, min_count=2)
    assert merges
    for grid in (0.02, 0.0125):
        st = P.ScribeTokenizer(grid=grid, merges=merges)
        for w in words:
            assert np.array_equal(mini.encode(w, grid, merges), st.encode_word(w))
    assert len(mini.encode(np.zeros((0, 3)), 0.02)) == 0


def test_copied_words_read_back_as_the_same_ink():
    pen, rng = mini.Pen(TINY), np.random.default_rng(1)
    strokes = [np.cumsum(rng.normal(0, 0.03, size=(20, 2)), 0) for _ in range(2)]
    (text, tokens), = pen.like([{"text": "hi", "strokes": [s.tolist() for s in strokes]}])
    back = mini.to_points([np.rint(s / pen.grid) * pen.grid for s in strokes])
    assert text == "hi" and np.array_equal(tokens, mini.encode(back, pen.grid, pen.merges))


def test_a_mix_of_none_or_all_of_the_second_hand_is_that_hand_alone():
    pen = mini.Pen(TINY)
    a, b = pen.writers[1], pen.writers[-1]
    mine = pen.raw("cat", a)[0]
    theirs = pen.raw("dog cat", b, [[0, 1, 2]])[0]
    assert np.array_equal(pen.raw("cat", a, mix=("dog cat", b, [[0, 1, 2]], 0.0))[0], mine)
    assert np.array_equal(pen.raw("cat", a, mix=("dog cat", b, [[0, 1, 2]], 1.0))[0], theirs)
    half = pen.raw("cat", a, mix=("dog cat", b, [[0, 1, 2]], 0.5))[0]
    assert len(half)


def test_priming_keeps_the_text_and_ink_budgets():
    pen = mini.Pen(TINY)
    pen.max_seq_length = pen.block_size = 384
    like = [("word", np.zeros(40, int)), ("x" * 40, np.zeros(5, int)), ("more", np.zeros(500, int)), ("ok", np.zeros(3, int))]
    texts, ink = pen.primed(like, ["new", "text"], [np.zeros(10, int)])
    assert texts == ["word", "ok"] and [len(t) for t in ink] == [40, 3]
    assert len(" ".join(texts + ["new", "text"]).encode()) <= pen.max_text_length


def test_writing_like_someone_varies_from_seed_to_seed():
    pen, rng = mini.Pen(TINY), np.random.default_rng(2)
    hand = [{"text": t, "strokes": [np.cumsum(rng.normal(0, 0.012, (6, 2)), 0).tolist()]} for t in ("the", "fox")]
    given, ink = pen.primed(pen.like(hand), ["cat"], [])
    assert given == ["the", "fox"]
    one, two = (pen.raw("the fox cat", "", ink, 0.8, None, np.random.default_rng(seed))[0] for seed in (0, 1))
    assert len(one) and len(two) and (len(one) != len(two) or (one != two).any())


def test_copying_writes_each_word_after_at_most_max_words_minus_one_of_the_hand_taking_turns():
    pen, rng = mini.Pen(TINY), np.random.default_rng(3)
    names = ["ab", "cd", "ef", "gh", "ij"]
    like = pen.like([{"text": t, "strokes": [np.cumsum(rng.normal(0, 0.01, (3, 2)), 0).tolist()]} for t in names])
    calls = []
    pen.tokens = lambda text, writer, prefix, *a, **k: calls.append((text.split(), len(prefix))) or [np.array([0, 0])]
    assert len(pen.write("one two three four", like=like)) == 4
    assert [c[0][-1] for c in calls] == ["one", "two", "three", "four"]
    assert all(len(words) <= pen.max_words and len(words) == n + 1 for words, n in calls)
    assert len({c[0][0] for c in calls}) > 1


def test_page_outputs_parse(tmp_path):
    w = np.array([[0, 0, 1], [0.2, -0.1, 1], [0.2, -0.1, 0], [0.3, 0, 1], [0.3, 0, 0]], float)
    placed = mini.layout([w] * 30, line_width=2.0, wobble=1.0)
    assert len({round(p[0, 1], 2) for p in placed}) > 3
    mini.svg(placed, tmp_path / "a.svg", ruled=0.55, animate=1.5)
    root = ET.parse(tmp_path / "a.svg").getroot()
    ns = "{http://www.w3.org/2000/svg}"
    assert len(list(root.iter(f"{ns}line"))) >= 4 and sum(1 for p in root.iter(f"{ns}path") if p.get("class") == "i") == 60
    mini.plotter_svg(placed, tmp_path / "p.svg")
    root = ET.parse(tmp_path / "p.svg").getroot()
    assert root.get("width") == "210mm" and len(list(root.iter(f"{ns}path"))) == 60
    mini.gcode(placed, tmp_path / "p.gcode")
    lines = (tmp_path / "p.gcode").read_text().splitlines()
    xy = np.array([[float(t[1:]) for t in l.split()[1:3]] for l in lines if l.startswith(("G0 X", "G1 X"))])
    assert lines.count("G1 Z0 F800") == 60 and (xy[:-1] >= 15 - 1e-6).all() and (xy[:-1, 0] <= 195).all() and (xy[:-1, 1] <= 282).all()


def test_a_float_gguf_and_a_safetensors_folder_write_what_torch_writes(tmp_path):
    import torch
    from dataclasses import asdict
    from safetensors.numpy import save_file
    from tools.formats import write_gguf
    torch.manual_seed(0)
    st = P.ScribeTokenizer(grid=0.02, merges=[(0, 0, 10), (10, 6, 11)])
    cfg = P.ModelConfig(n_layer=2, n_head=2, n_embd=64, n_sources=3, pen_pos_jitter=0, vocab_size=st.vocab_size, block_size=40,
                        context_vocab_size=258, context_block_size=51)
    model = P.PenTransformer(cfg)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3)
    P.attach_pen_deltas(model, st)
    P.save_checkpoint(tmp_path / "m.pt", model, asdict(P.DataConfig(max_seq_length=40)), st.merges, step=1, sources=["", "a", "b"])
    meta, merges, writers, arrays = mini.packed(tmp_path / "m.pt", None)
    for q8 in (False, True):
        write_gguf(str(tmp_path / f"m{q8}.gguf"), meta, merges, writers, arrays, q8)
    save_file({k: np.ascontiguousarray(v, np.float32) for k, v in arrays.items()}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"pengpt": meta}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"merges": merges.tolist(), "writers": writers.tolist()}))
    _, ds, _, _ = P.load_for_sampling(tmp_path / "m.pt")
    exact, close, folder = mini.Pen(str(tmp_path / "mFalse.gguf")), mini.Pen(str(tmp_path / "mTrue.gguf")), mini.Pen(str(tmp_path / "config.json"))
    assert exact.writers == ["", "a", "b"] and exact.merges == [[0, 0, 10], [10, 6, 11]]
    assert np.abs(close.w["blocks.0.fc.weight"] - exact.w["blocks.0.fc.weight"]).max() < 0.05
    for text, source in [("cat", ""), ("dog", "b")]:
        out = model.generate(torch.tensor([[st.BOS]]), torch.from_numpy(ds.encode_text(text))[None], 39, do_sample=False, end_token=st.END,
                             pad_token=st.PAD, source=torch.tensor([P.source_id(ds, source)]))[0, 1:].numpy()
        end = np.flatnonzero(out == st.END)
        want = out[:end[0] + 1] if end.size else out
        assert np.array_equal(exact.raw(text, source)[0], want) and np.array_equal(folder.raw(text, source)[0], want)
