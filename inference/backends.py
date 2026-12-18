"""Write with a PenGPT Local model in ONNX Runtime, OpenVINO or MLX. The runtime does the forward pass; reading the text, sampling,
copying a hand, decoding the strokes and saving the SVG are pen.py's.

python inference/backends.py --runtime onnx "Hello there" --like hand.json --out hello.svg
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pen as mini


class Runtime(mini.Pen):
    """A Pen whose forward pass is `forward(tokens[1, T], text bytes[1, L], writer[1, C]) -> next-move log-probabilities[1, V]`.
    The runtime sees the whole sequence at every step, so it needs no cache."""

    def __init__(self, config, forward):
        super().__init__(config)
        self.forward = forward

    def stream(self, text, v, prefix, hints):
        ids = [b + 1 for b in text.encode()][:self.max_text_length] + [257] * self.text_end
        return dict(seq=[self.BOS] + [int(t) for word in prefix for t in [*word, self.WORD, self.WORD]], t=0,
                    n=min(self.max_seq_length, self.block_size), text=np.array([ids], np.int64), v=np.asarray(v, np.float32)[None])

    def advance(self, s):
        s["t"] += 1
        if s["t"] < len(s["seq"]):
            return None  # a token already written: only the last one asks for the next move
        return np.asarray(self.forward(np.array([s["seq"]], np.int64), s["text"], s["v"]), np.float32)[0]


def onnx(path):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return lambda tokens, text, writer: sess.run(None, {"tokens": tokens, "text": text, "writer": writer})[0]


def openvino(path):
    import openvino as ov
    model = ov.Core().compile_model(path, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    return lambda tokens, text, writer: model([tokens, text, writer])[0]


def mlx(config):
    """The forward pass in MLX, from the float weights in model.safetensors beside config.json."""
    import mlx.core as mx
    pen = mini.Pen(config)
    assert not pen.pen_rotary and not pen.vector, "the MLX runner covers handwriting models"
    w = {k: mx.array(v) for k, v in pen.w.items()}
    H, hd, C = pen.n_head, pen.hd, pen.hd * pen.n_head
    deltas, eps = mx.array(pen.deltas), float(mini.EPS)
    norm = lambda x, g=None: x * mx.rsqrt((x * x).mean(-1, keepdims=True) + eps) * (1 if g is None else g)
    heads = lambda x: x.reshape(x.shape[0], -1, H, hd).transpose(0, 2, 1, 3)

    def rotate(u, cos, sin):
        a, b = u[..., :hd // 2], u[..., hd // 2:]
        return mx.concatenate([a * cos + b * sin, b * cos - a * sin], -1)

    def forward(tokens, text, writer):
        idx, T = mx.array(tokens), tokens.shape[1]
        xy = mx.cumsum(deltas[idx], axis=1).astype(mx.float32)
        x = w["tok_emb.weight"][idx]
        if pen.bands:
            angles = xy[..., None] * mx.array(pen.freq)
            x = x + mx.concatenate([mx.sin(angles), mx.cos(angles)], -1).reshape(1, T, -1) @ w["pen_pos_proj.weight"].T
        x0 = x = norm(x)
        ctx = mx.concatenate([norm(mx.array(writer))[:, None], norm(w["ctx_emb.weight"][mx.array(text)] + w["ctx_pos_emb.weight"][:text.shape[1]])], 1)
        cos, sin = mx.array(pen.cos[:T]), mx.array(pen.sin[:T])
        causal = mx.where(mx.triu(mx.ones((T, T)), k=1) > 0, -mx.inf, 0.0)
        for i in range(pen.n_layer):
            L = lambda k: w[f"blocks.{i}.{k}.weight"]
            x = w["resid_scale"][i] * x + w["x0_scale"][i] * x0
            a = norm(x)
            k, v = mx.split(a @ L("attn.kv").T, 2, axis=-1)
            q, k = rotate(norm(heads(a @ L("attn.q").T), L("attn.q_norm")), cos, sin), rotate(norm(heads(k), L("attn.k_norm")), cos, sin)
            y = mx.fast.scaled_dot_product_attention(q, k, heads(v), scale=hd ** -0.5, mask=causal)
            x = x + y.transpose(0, 2, 1, 3).reshape(1, T, C) @ L("attn.proj").T
            k, v = mx.split(ctx @ L("cross_attn.kv").T, 2, axis=-1)
            q = norm(heads(norm(x) @ L("cross_attn.q").T), L("cross_attn.q_norm"))
            y = mx.fast.scaled_dot_product_attention(q, norm(heads(k), L("cross_attn.k_norm")), heads(v), scale=hd ** -0.5)
            x = x + y.transpose(0, 2, 1, 3).reshape(1, T, C) @ L("cross_attn.proj").T
            x = x + mx.square(mx.maximum(norm(x) @ L("fc").T, 0)) @ L("fc_out").T
        logits = 15 * mx.tanh(norm(x[:, -1]) @ w["head.weight"].T / 15)
        return np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))

    return forward


def load(runtime, root="."):
    """A Runtime for one of the formats in a downloaded copy of the Hugging Face repo."""
    config = os.path.join(root, "config.json")
    forward = {"onnx": lambda: onnx(os.path.join(root, "onnx", "model.onnx")),
               "onnx-int8": lambda: onnx(os.path.join(root, "onnx", "model.int8.onnx")),
               "openvino": lambda: openvino(os.path.join(root, "openvino", "model.xml")),
               "mlx": lambda: mlx(os.path.join(root, "mlx", "config.json"))}[runtime]()
    return Runtime(config, forward)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text")
    p.add_argument("--runtime", choices=["onnx", "onnx-int8", "openvino", "mlx"], default="onnx")
    p.add_argument("--dir", default=".", help="the downloaded repo: config.json, tokenizer.json, model.safetensors and the format folders")
    p.add_argument("--writer", default="", help="a known writer")
    p.add_argument("--like", help="a hand .json to copy")
    p.add_argument("--temperature", type=float, default=None, help="0 is the most likely ink; 0.5 by default with --like")
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="hand.svg")
    args = p.parse_args()
    t, pen = time.time(), load(args.runtime, args.dir)
    like = pen.like(args.like) if args.like else []
    temperature = args.temperature if args.temperature is not None else 0.5 if like else 0.0
    words = pen.write(args.text, args.writer, temperature, args.top_k or (5 if like else None), args.seed, like=like)
    mini.svg(mini.layout(words), args.out)
    print(f"{len(words)} words with {args.runtime} in {time.time() - t:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
