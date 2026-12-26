import json

import numpy as np
import torch
import pytest

from inference import pen as mini
from tools import marks

H = 0.111


def letter(x, own, kind="o"):
    """An o, or an i with its dot, at x, as (points, the byte of the text each point belongs to)."""
    a = np.linspace(0, 2 * np.pi, 20)
    if kind == "o":
        return [(np.c_[x + 0.04 * np.sin(a), -H / 2 - H / 2 * np.cos(a)], np.full(20, own))]
    return [(np.c_[np.full(9, x), np.linspace(-H, 0, 9)], np.full(9, own)), (np.array([[x, -1.6 * H], [x + 0.01, -1.6 * H]]), np.full(2, own))]


def test_bare_text_and_marks():
    assert marks.bare("één") == ("een", [(0, "acute"), (1, "acute")])
    assert marks.bare("¿Señor?") == ("Senor?", [(0, "opening"), (2, "tilde")])
    assert marks.bare("€5ø") == ("C5o", [(0, "euro"), (2, "slash")])
    for c in marks.ACCENTS + marks.ACCENTS.upper() + "€¿¡":
        assert marks.bare(c)[1], c


@pytest.mark.parametrize("text, k, below", [("óoo", 0, False), ("oõo", 1, False), ("ooö", 2, False), ("çoo", 0, True)])
def test_a_mark_lands_on_its_own_letter(text, k, below):
    word = [s for i in range(3) for s in letter(0.12 * i, i)]
    drawn = marks.draw(text, word, H, hand=3)
    new = np.concatenate(drawn[k + 1:len(drawn) - (2 - k)])  # drawn straight after its letter, before the next one
    assert abs(new[:, 0].mean() - 0.12 * k) < 0.04
    assert new[:, 1].min() > -0.3 * H if below else new[:, 1].max() < -H


def test_an_accent_takes_the_place_of_the_dot_and_a_lost_letter_drops_the_word():
    word = letter(0, 0) + letter(0.12, 1, "i") + letter(0.24, 2)
    assert len(marks.draw("oio", word, H, 3)) == 4
    drawn = marks.draw("oío", word, H, 3)
    assert len(drawn) == 4 and np.ptp(drawn[2][:, 0]) > 0.02 and drawn[2][:, 1].max() < -H  # the dot is gone, one accent stands there
    assert marks.draw("oíoo", word, H, 3) is None


def test_an_opening_mark_is_the_closing_one_upside_down():
    stem = [(np.c_[np.full(9, 0.12), np.linspace(-2 * H, -0.6 * H, 9)], np.full(9, 1)), (np.array([[0.12, -0.1 * H], [0.125, -0.1 * H]]), np.full(2, 1))]
    out = marks.draw("¡o!", letter(0, 0) + stem, H, 3)
    assert len(out) == 5
    first, dot = out[:2]
    assert first[:, 0].max() < out[2][:, 0].min() and dot[:, 1].max() < first[:, 1].min() + 1e-9


def test_a_font_holds_three_versions_of_a_letter_that_take_turns(tmp_path):
    tt = pytest.importorskip("fontTools.ttLib")
    from tools import font
    o = [mini.to_points([letter(0, 0)[0][0] * [1 + 0.1 * k, 1]]) for k in range(3)]
    font.build({"o": o, "é": o[:1]}, "Test", tmp_path / "t.ttf")
    f = tt.TTFont(tmp_path / "t.ttf")
    assert f.getBestCmap()[ord("o")] == "uni006F" and "uni006F.v2" in f.getGlyphOrder()
    assert [r.FeatureTag for r in f["GSUB"].table.FeatureList.FeatureRecord] == ["calt"]
    box = f["glyf"]["uni006F"]
    assert box.xMin > 0 and abs(box.yMax - 433) < 40 and f["hmtx"]["uni006F.v2"][0] > f["hmtx"]["uni006F"][0]


def test_learning_keeps_the_style_in_the_hand_file_and_only_that_model_uses_it(tmp_path, capsys):
    from inference import hand
    model, path = "tests/fixtures/tiny.model.npz", tmp_path / "me.json"
    rng = np.random.default_rng(0)
    words = [dict(text=t, strokes=[np.cumsum(rng.normal(0, 0.02, (6, 2)), 0).tolist()]) for t in "a of cat dog is it".split()]
    path.write_text(json.dumps(dict(words=words[:3])))
    with pytest.raises(SystemExit, match="from 6 words"):
        hand.learn([str(path), "--model", model])
    path.write_text(json.dumps(dict(words=words)))
    hand.learn([str(path), "--model", model])
    pen, kept = mini.Pen(model), json.loads(path.read_text())
    style, like, _ = mini.hand_of(pen, str(path))
    assert len(like) == 6 and kept["words"] == words and np.allclose(style, kept["style"])
    kept["for"] = [u + 1 for u in kept["for"]]
    path.write_text(json.dumps(kept))
    assert mini.hand_of(pen, str(path))[0] == ""
    assert "another model" in capsys.readouterr().out


def test_grow_keeps_the_weights_and_adds_places():
    from tools.grow import grow
    old = torch.randn(51, 4)
    c = grow(dict(model={"ctx_pos_emb.weight": old}, data_config=dict(text_end=True), model_config={}, optimizer=[1]), "x", 8, 640, 96)
    new = c["model"]["ctx_pos_emb.weight"]
    assert new.shape == (97, 4) and torch.equal(new[:51], old) and c["step"] == 0 and c["optimizer"] == []
