"""Start training from an older checkpoint with longer pages: the same weights and pen moves, room for more words, a fresh optimizer.

python -m tools.grow v2/last.pt --dataset all.hand.parquet --max_words 8 --max_seq_length 640 --max_text_length 96 --out grown.pt
python pengpt.py train --resume grown.pt ...
"""
import argparse

import torch


def grow(ckpt, dataset, max_words, max_seq_length, max_text_length):
    data, model = ckpt["data_config"], ckpt["model_config"]
    data.update(dataset=dataset, max_words=max_words, max_seq_length=max_seq_length, max_text_length=max_text_length)
    model.update(block_size=max_seq_length, context_block_size=max_text_length + data["text_end"])
    old = ckpt["model"]["ctx_pos_emb.weight"]
    more = model["context_block_size"] - len(old)
    assert more >= 0, "can only grow"
    ckpt["model"]["ctx_pos_emb.weight"] = torch.cat([old, old[-8:].mean(0, keepdim=True).expand(more, -1)])  # places in the text never seen before
    ckpt.update(optimizer=[], step=0, best_loss=None)
    return ckpt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--dataset", required=True)
    p.add_argument("--max_words", type=int, default=8)
    p.add_argument("--max_seq_length", type=int, default=640)
    p.add_argument("--max_text_length", type=int, default=96)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    torch.save(grow(ckpt, args.dataset, args.max_words, args.max_seq_length, args.max_text_length), args.out)


if __name__ == "__main__":
    main()
