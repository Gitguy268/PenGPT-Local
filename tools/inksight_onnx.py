"""InkSight-Small-p (Google, Apache-2.0) as two ONNX graphs for the browser, so a photo of handwriting can be traced in the page.

encoder.onnx: a 224 x 224 word crop, with the fixed prompt "Recognize and derender.", to each decoder layer's cross-attention keys and values.
decoder.onnx: one token and the cache so far, to the next token's logits and the cache one longer.
inksight.json: the prompt, the special ids and the text pieces, so the page can show what was read.

python -m tools.inksight_onnx export --tracer inksight --out photo
python -m tools.inksight_onnx check photo --tracer inksight --image static/sample_print.jpg
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [".", "inference"]
from tracing import D, EOS, H, HD, IMG_LEN, INK0, L, MAX_LEN, N_INK, PLAIN, SIZE, InkSight, bucket, rms, scale_and_pad


class Encoder(torch.nn.Module):

    def __init__(self, ink, prompt):
        super().__init__()
        self.ink, w = ink, ink.w
        self.prompt = w["token_embedder__embedding"][torch.tensor(prompt)]
        n = IMG_LEN + len(prompt)
        self.bias = [b[:, :n, :n] for b in ink.enc_bias]

    def vit(self, img):
        w, p, B = self.ink.w, "vit_encoder__Transformer__", img.shape[0]
        ln = lambda x, n: F.layer_norm(x, (D,), w[f"{n}__scale"], w[f"{n}__bias"], 1e-6)
        x = F.conv2d(img, w["vit_encoder__embedding__kernel"].permute(3, 2, 0, 1), w["vit_encoder__embedding__bias"], stride=16)
        x = torch.cat([w["vit_encoder__cls"].expand(B, -1, -1), x.flatten(2).transpose(1, 2)], 1) + w[f"{p}posembed_input__pos_embedding"]
        for i in range(12):
            b = f"{p}encoderblock_{i}__"
            a = f"{b}MultiHeadDotProductAttention_0__"
            h = ln(x, f"{b}LayerNorm_0")
            q, k, v = ((h @ w[f"{a}{n}__kernel"].reshape(D, D) + w[f"{a}{n}__bias"].reshape(D)).view(B, -1, H, HD).transpose(1, 2)
                       for n in ("query", "key", "value"))
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, D)
            x = x + o @ w[f"{a}out__kernel"].reshape(D, D) + w[f"{a}out__bias"]
            h = F.gelu(ln(x, f"{b}LayerNorm_1") @ w[f"{b}MlpBlock_0__Dense_0__kernel"] + w[f"{b}MlpBlock_0__Dense_0__bias"], approximate="tanh")
            x = x + h @ w[f"{b}MlpBlock_0__Dense_1__kernel"] + w[f"{b}MlpBlock_0__Dense_1__bias"]
        return ln(x, f"{p}encoder_norm")

    def forward(self, pixels):
        ink, w, B = self.ink, self.ink.w, pixels.shape[0]
        x = torch.cat([self.vit(pixels) @ w["encoder__image_dense_embedder__embedders_image_dense__kernel"], self.prompt.expand(B, -1, -1)], 1)
        for wl, bias in zip(ink.enc, self.bias):
            h = rms(x, wl["pre_attention_layer_norm__scale"])
            q, k, v = (ink.heads(h, wl[f"attention__{n}__kernel"]) for n in ("query", "key", "value"))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
            x = ink.mlp(x + o.transpose(1, 2).reshape(x.shape) @ wl["attention__out__kernel"], wl)
        enc = rms(x, w["encoder__encoder_norm__scale"])
        return tuple(torch.stack([ink.heads(enc, wl[f"encoder_decoder_attention__{n}__kernel"]) for wl in ink.dec]) for n in ("key", "value"))


class Step(torch.nn.Module):

    def __init__(self, ink, half=False):
        super().__init__()
        self.ink, w = ink, ink.w
        self.table = torch.stack([wl["relpos_bias__rel_embedding"][:, bucket(-torch.arange(MAX_LEN), False)] for wl in ink.dec])
        # the 4-bit graph keeps the 31,828-row embedding in fp16: a Gather is not quantized, and fp32 would add 49 MB to the download
        self.emb = w["token_embedder__embedding"].half() if half else w["token_embedder__embedding"]

    def forward(self, token, past_k, past_v, cross_k, cross_v):
        ink, w, B = self.ink, self.ink.w, token.shape[0]
        x = self.emb[token].float()[:, None]
        n = past_k.shape[3] + 1
        bias = self.table[:, :, n - 1 - torch.arange(n)]
        keys, values = [], []
        for l, wl in enumerate(ink.dec):
            h = rms(x, wl["pre_self_attention_layer_norm__scale"])
            q, k, v = (h[:, 0] @ wl["qkv"]).view(B, 3, H, HD).unbind(1)
            keys.append(torch.cat([past_k[l], k[:, :, None]], 2))
            values.append(torch.cat([past_v[l], v[:, :, None]], 2))
            o = torch.softmax(q[:, :, None] @ keys[-1].transpose(-1, -2) + bias[l][None, :, None], -1) @ values[-1]
            x = x + o.transpose(1, 2).reshape(B, 1, D) @ wl["self_attention__out__kernel"]
            h = rms(x, wl["pre_cross_attention_layer_norm__scale"])
            o = torch.softmax(ink.heads(h, wl["encoder_decoder_attention__query__kernel"]) @ cross_k[l].transpose(-1, -2), -1) @ cross_v[l]
            x = ink.mlp(x + o.transpose(1, 2).reshape(B, 1, D) @ wl["encoder_decoder_attention__out__kernel"], wl)
        return rms(x[:, 0], w["decoder__decoder_norm__scale"]) @ w["decoder__logits_dense__kernel"], torch.stack(keys), torch.stack(values)


def initializers(model):
    """Weights traced from plain tensors come out as Constant nodes; the 4-bit quantizer only reads initializers."""
    keep = []
    for n in model.graph.node:
        value = next((a.t for a in n.attribute if a.name == "value"), None) if n.op_type == "Constant" else None
        if value is not None and np.prod(value.dims) >= 256:
            value.name = n.output[0]
            model.graph.initializer.append(value)
        else:
            keep.append(n)
    del model.graph.node[:]
    model.graph.node.extend(keep)
    return model


def export(args):
    ink = InkSight(args.tracer, device="cpu", dtype=torch.float32)
    prompt = ink.sp.encode(PLAIN) + [EOS]
    os.makedirs(args.out, exist_ok=True)
    full = os.path.join(args.out, "fp32")
    os.makedirs(full, exist_ok=True)
    pixels = torch.zeros(1, 3, SIZE, SIZE)
    with torch.no_grad():
        k, v = Encoder(ink, prompt)(pixels)
        torch.onnx.export(Encoder(ink, prompt), (pixels,), os.path.join(full, "encoder.onnx"), input_names=["pixels"],
                          output_names=["cross_k", "cross_v"], opset_version=17, dynamo=False)
        past = torch.zeros(L, 1, H, 3, HD)
        for half, path in ((False, os.path.join(full, "decoder.onnx")), (True, os.path.join(full, "decoder.half.onnx"))):
            torch.onnx.export(Step(ink, half), (torch.zeros(1, dtype=torch.long), past, past, k, v), path,
                              input_names=["token", "past_k", "past_v", "cross_k", "cross_v"], output_names=["logits", "present_k", "present_v"],
                              dynamic_axes={"past_k": {3: "past"}, "past_v": {3: "past"}, "present_k": {3: "length"}, "present_v": {3: "length"}},
                              opset_version=17, dynamo=False)
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    for name, source in (("encoder", "encoder"), ("decoder", "decoder.half")):
        q = MatMulNBitsQuantizer(initializers(onnx.load(os.path.join(full, f"{source}.onnx"))), block_size=args.block, is_symmetric=True, bits=args.bits)
        q.process()
        q.model.save_model_to_file(os.path.join(args.out, f"{name}.onnx"), use_external_data_format=False)
    os.remove(os.path.join(full, "decoder.half.onnx"))
    pieces = [ink.sp.id_to_piece(i) for i in range(INK0 - 100)]
    with open(os.path.join(args.out, "inksight.json"), "w", encoding="utf-8") as f:
        json.dump({"prompt": PLAIN, "EOS": EOS, "INK0": INK0, "N_INK": N_INK, "SIZE": SIZE, "MAX_LEN": MAX_LEN, "layers": L, "heads": H,
                   "head_dim": HD, "pieces": pieces}, f, ensure_ascii=False)
    print(f"-> {args.out}")


def greedy(enc, dec, pixels, cap=MAX_LEN):
    k, v = enc.run(None, {"pixels": pixels})
    past = np.zeros((L, 1, H, 0, HD), np.float32)
    pk, pv, token, out = past, past, np.zeros(1, np.int64), []
    for _ in range(cap):
        logits, pk, pv = dec.run(None, {"token": token, "past_k": pk, "past_v": pv, "cross_k": k, "cross_v": v})
        token = logits.argmax(-1).astype(np.int64)
        out.append(int(token[0]))
        if out[-1] == EOS:
            break
    return out


def lines(tokens):
    from tracing import detokenize
    return detokenize("".join(f"<ink_token_{i - INK0}>" for i in tokens if INK0 <= i < INK0 + N_INK))


def apart(a, b):
    """Mean distance in 224 px from each traced point to the nearest point of the other trace, both ways."""
    a, b = (np.concatenate([np.asarray(s, float) for s in t]) if t else np.zeros((1, 2)) for t in (lines(a), lines(b)))
    d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return (d.min(1).mean() + d.min(0).mean()) / 2


def check(args):
    """The torch tracer and both ONNX exports read the same word crops: the tokens they write, and how many agree."""
    import onnxruntime as ort
    from PIL import Image
    import hand
    from tracing import shrink
    photo, _ = hand.load_photo(args.image)
    crops, h = hand.find_words(photo)
    ink = InkSight(args.tracer, device="cpu", dtype=torch.float32)
    prompt = torch.tensor([ink.sp.encode(PLAIN) + [EOS]])
    rows = []
    sessions = {name: [ort.InferenceSession(os.path.join(root, f"{part}.onnx"), providers=["CPUExecutionProvider"]) for part in ("encoder", "decoder")]
                for name, root in (("fp32", os.path.join(args.root, "fp32")), (f"int{args.bits}", args.root))}
    for crop in crops[:args.words]:
        img, *_ = scale_and_pad(shrink(crop.convert("RGB"))[0])
        px = ((np.asarray(img, np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        t = time.time()
        want = ink.generate(torch.from_numpy(px), prompt).tolist()[0]
        want = want[:want.index(EOS) + 1] if EOS in want else want
        row = {"torch": ink.sp.decode([i for i in want if 2 < i < INK0 - 100]), "ink tokens": sum(INK0 <= i < INK0 + N_INK for i in want),
               "torch s": round(time.time() - t, 1)}
        for name, (enc, dec) in sessions.items():
            t = time.time()
            got = greedy(enc, dec, px)
            first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            row.update({f"{name} same": got == want, f"{name} agree": round(first / len(want), 2), f"{name} px apart": round(apart(got, want), 2),
                        f"{name} read": ink.sp.decode([i for i in got if 2 < i < INK0 - 100]), f"{name} s": round(time.time() - t, 1)})
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(args.root, "parity.json"), "w") as f:
        json.dump(rows, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--tracer", default="inksight")
    e.add_argument("--out", default="photo")
    c = sub.add_parser("check")
    c.add_argument("root")
    c.add_argument("--tracer", default="inksight")
    c.add_argument("--image", default="static/sample_print.jpg")
    c.add_argument("--words", type=int, default=6)
    for q in (e, c):
        q.add_argument("--bits", type=int, default=4)
        q.add_argument("--block", type=int, default=32)
    args = p.parse_args()
    export(args) if args.command == "export" else check(args)


if __name__ == "__main__":
    main()
