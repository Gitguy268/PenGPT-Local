"""Every format of a PenGPT Local checkpoint, and a check that each one writes what PyTorch writes.

python -m tools.formats export best.pt --out release     # clone.npz, clone.pt, model.safetensors, config.json, tokenizer.json, gguf/, onnx/, openvino/, mlx/
python -m tools.formats check release --checkpoint best.pt --out parity.md
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path[:0] = [".", "inference"]
import pengpt as P
from inference import backends
from inference import pen as mini

PROMPTS = [("Hello world", ""), ("The quick brown", ""), ("fox jumps over", ""), ("Café mañana", ""), ("1984 and 2026", ""),
           ("lazy dog.", ""), ("Dear Sam,", ""), ("see you soon!", ""), ("handwriting", ""), ("Wednesday 10:30", ""),
           ("Hello world", 1), ("The quick brown", 2), ("fox jumps over", 3), ("Café mañana", 4), ("1984 and 2026", 5),
           ("lazy dog.", 6), ("Dear Sam,", 7), ("see you soon!", 8), ("handwriting", 9), ("Wednesday 10:30", 10)]


class Logprobs(torch.nn.Module):
    """(tokens [B, T], text bytes [B, L], writer vector [B, C]) -> log-probabilities of the next pen move [B, V]."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, tokens, text, writer):
        m = self.m
        c = torch.cat([P.rms_norm(writer)[:, None], m.told_bytes(text)[0]], 1)
        everywhere = torch.ones_like(c[..., 0], dtype=torch.bool)[:, None, None, :]
        rotary = P.rotary_tables(tokens.shape[1], m.cfg.n_embd // m.cfg.n_head, tokens.device)
        return m.logits(m.embed(tokens, m.pen_deltas[tokens].cumsum(1)), c, everywhere, rotary)[:, -1].log_softmax(-1)


def write_gguf(path, meta, merges, writers, arrays, q8):
    import gguf
    g = gguf.GGUFWriter(path, "pengpt")
    g.add_name("PenGPT Local Clone")
    g.add_string("pengpt.meta", json.dumps(meta))
    g.add_array("pengpt.writers", [str(x) for x in writers])
    g.add_array("pengpt.merges", [int(v) for v in merges.ravel()])
    for name, w in arrays.items():
        w = np.ascontiguousarray(w, np.float32)
        if q8 and w.ndim == 2 and w.shape[1] % 32 == 0:
            g.add_tensor(name, gguf.quants.quantize(w, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            g.add_tensor(name, w)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()


def export(checkpoint, out, name="clone"):
    from safetensors.numpy import save_file
    os.makedirs(out, exist_ok=True)
    mini.export(checkpoint, os.path.join(out, f"{name}.npz"))
    shutil.copyfile(checkpoint, os.path.join(out, f"{name}.pt"))
    meta, merges, writers, arrays = mini.packed(checkpoint, None)
    arrays = {k: np.ascontiguousarray(v, np.float32) for k, v in arrays.items()}
    save_file(arrays, os.path.join(out, "model.safetensors"), metadata={"format": "np"})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({"model_type": "pengpt", "architectures": ["PenTransformer"], "parameters": int(sum(v.size for v in arrays.values())),
                   "pengpt": meta}, f, indent=1)
    with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as f:
        n = mini.N_BASE + len(merges)
        json.dump({"grid": meta["grid"], "directions": mini.DIRECTIONS.tolist(), "DOWN": mini.DOWN, "UP": mini.UP,
                   "PAD": n, "END": n + 1, "WORD": n + 2, "BOS": n + 3, "merges": merges.tolist(), "writers": writers.tolist()}, f, ensure_ascii=False)
    os.makedirs(os.path.join(out, "mlx"), exist_ok=True)
    for f in ("config.json", "tokenizer.json", "model.safetensors"):
        shutil.copyfile(os.path.join(out, f), os.path.join(out, "mlx", f))
    os.makedirs(os.path.join(out, "gguf"), exist_ok=True)
    for q8, tag in ((False, "f32"), (True, "q8_0")):
        write_gguf(os.path.join(out, "gguf", f"{name}-{tag}.gguf"), meta, merges, writers, arrays, q8)
    model, ds, _, _ = P.load_for_sampling(checkpoint, "cpu")
    os.makedirs(os.path.join(out, "onnx"), exist_ok=True)
    onnx_path = os.path.join(out, "onnx", "model.onnx")
    example = (torch.full((1, 7), ds.stroke_tok.BOS), torch.from_numpy(ds.encode_text("Hello"))[None], torch.randn(1, model.cfg.n_embd))
    rms_norm = torch.nn.functional.rms_norm
    # shortcut: opset 17 has no RMSNormalization, so the export spells it out; drop this once ORT web and OpenVINO read opset 23
    torch.nn.functional.rms_norm = lambda x, shape, weight=None, eps=None: (
        x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + (torch.finfo(x.dtype).eps if eps is None else eps)) * (1 if weight is None else weight))
    try:
        torch.onnx.export(Logprobs(model.eval()), example, onnx_path, input_names=["tokens", "text", "writer"], output_names=["logprobs"],
                          dynamic_axes={"tokens": {0: "batch", 1: "moves"}, "text": {0: "batch", 1: "bytes"}, "writer": {0: "batch"}},
                          opset_version=17, dynamo=False)
    finally:
        torch.nn.functional.rms_norm = rms_norm
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(onnx_path, os.path.join(out, "onnx", "model.int8.onnx"), weight_type=QuantType.QInt8)
    import openvino as ov
    os.makedirs(os.path.join(out, "openvino"), exist_ok=True)
    ov.save_model(ov.convert_model(onnx_path), os.path.join(out, "openvino", "model.xml"), compress_to_fp16=False)
    print(f"-> {out}")


def check(root, checkpoint, out, name="clone", each=0):
    """Greedy tokens of every format on PROMPTS, against PyTorch with the float weights. each > 0 also writes that many held-out
    words of each source with every format and has TrOCR read them back, for the character error of each format."""
    model, ds, cfg, ckpt = P.load_for_sampling(checkpoint, "cpu")
    st, writers = ds.stroke_tok, ckpt["sources"]
    prompts = [(text, writers[k] if k else "") for text, k in PROMPTS]
    want = []
    for text, writer in prompts:
        new = model.generate(torch.tensor([[st.BOS]]), torch.from_numpy(ds.encode_text(text))[None], cfg.max_seq_length - 1, do_sample=False,
                             end_token=st.END, pad_token=st.PAD, source=torch.tensor([P.source_id(ds, writer)]))[0, 1:].numpy()
        end = np.flatnonzero(new == st.END)
        want.append(new[:end[0] + 1] if end.size else new)
    pens = {"numpy, model.safetensors": lambda: mini.Pen(os.path.join(root, "config.json")),
            f"numpy, gguf/{name}-f32.gguf": lambda: mini.Pen(os.path.join(root, "gguf", f"{name}-f32.gguf")),
            f"numpy, gguf/{name}-q8_0.gguf": lambda: mini.Pen(os.path.join(root, "gguf", f"{name}-q8_0.gguf")),
            f"numpy, {name}.npz (8-bit)": lambda: mini.Pen(os.path.join(root, f"{name}.npz")),
            "ONNX Runtime, onnx/model.onnx": lambda: backends.load("onnx", root),
            "ONNX Runtime, onnx/model.int8.onnx": lambda: backends.load("onnx-int8", root),
            "OpenVINO, openvino/model.xml": lambda: backends.load("openvino", root),
            "MLX, mlx/model.safetensors": lambda: backends.load("mlx", root)}
    read = None
    if each:
        from tools import legible
        test = P.create_datasets(cfg, merges=ckpt["merges"], sources=ckpt["sources"])[1]
        _, _, texts, sources = legible.words(test, each)
        reader, names = legible.Reader(P.resolve_device("auto")), [writers[k] for k in sources]
        read = lambda inks: legible.errors(reader.read([legible.picture(p) for p in inks]), texts)[0]
        torch_cer = read(legible.written(model, test, texts, sources, True, 0))
    lines = ["| Format | Same tokens as PyTorch | Moves in step before the first difference | Character error | Seconds |", "|---|---|---|---|---|"]
    if read:
        lines.append(f"| PyTorch, {name}.pt | {len(prompts)}/{len(prompts)} | 100% | {torch_cer:.3f} | |")
    for label, make in pens.items():
        t, pen = time.time(), make()
        got = [pen.raw(text, writer)[0] for text, writer in prompts]
        same = [np.array_equal(g, w) for g, w in zip(got, want)]
        agree = [next((i for i, (a, b) in enumerate(zip(g, w)) if a != b), min(len(g), len(w))) / max(len(w), 1) for g, w in zip(got, want)]
        cer = f"{read([(pen.write(x, wr) or [np.zeros((0, 3))])[0] for x, wr in zip(texts, names)]):.3f}" if read else ""
        lines.append(f"| {label} | {sum(same)}/{len(same)} | {np.mean(agree):.0%} | {cer} | {time.time() - t:.1f} |")
        print(lines[-1], flush=True)
    text = "\n".join(lines) + (f"\n\nGreedy writing of {len(prompts)} prompts, half with no writer and half with writers 1 to 10, against PyTorch on CPU."
                               + (f" Character error: {len(texts)} held-out words, each in its own writer's hand, read by {legible.READER}." if read else "") + "\n")
    with open(out, "w") as f:
        f.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("checkpoint")
    e.add_argument("--out", required=True)
    e.add_argument("--name", default="clone")
    c = sub.add_parser("check")
    c.add_argument("root")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--name", default="clone")
    c.add_argument("--out", default="parity.md")
    c.add_argument("--each", type=int, default=0, help="held-out words a source to write with every format and read back")
    args = p.parse_args()
    export(args.checkpoint, args.out, args.name) if args.command == "export" else check(args.root, args.checkpoint, args.out, args.name, args.each)


if __name__ == "__main__":
    main()
