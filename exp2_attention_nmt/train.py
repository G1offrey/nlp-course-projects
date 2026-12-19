"""训练入口：python train.py --epochs 120

CPU 上约二十秒。训练后打印整句准确率、翻译结果与注意力对齐矩阵，
直观看到 Luong global attention 学出了"源-目标一一对应"的对齐。

代码结构：
    fit(args)    —— 完整训练流程，返回模型与逐轮 loss（供 make_figures.py 复用）
    translate()  —— 贪心解码，同时记录每步注意力
    main()       —— 命令行入口
"""

import argparse
import random

import torch
import torch.nn as nn
import torch.optim as optim

from data import build_vocab, generate, encode, PAD, EOS
from model import Encoder, LuongAttnDecoder


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--n-train", type=int, default=300)
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--emb-dim", type=int, default=16)
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def make_batch(pairs, src_v, tgt_v):
    x, y = encode(pairs, src_v, tgt_v)
    xl = torch.tensor([len(s) for s in x], dtype=torch.long)
    yl = torch.tensor([len(s) for s in y], dtype=torch.long)
    max_x, max_y = xl.max().item(), yl.max().item()
    xs = torch.zeros(len(x), max_x, dtype=torch.long)
    ys = torch.zeros(len(y), max_y, dtype=torch.long)
    for i, (a, b) in enumerate(zip(x, y)):
        xs[i, :len(a)] = torch.tensor(a)
        ys[i, :len(b)] = torch.tensor(b)
    return xs, ys, xl, yl


def fit(args, verbose=True):
    """跑完整训练，返回两个模型、词表与逐轮 loss。"""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    src_v, tgt_v = build_vocab()
    pairs = generate(args.n_train, seed=args.seed)
    xs, ys, xl, yl = make_batch(pairs, src_v, tgt_v)
    enc_mask = (xs != src_v[PAD]).long()

    encoder = Encoder(len(src_v), args.emb_dim, args.hidden_dim)
    decoder = LuongAttnDecoder(len(tgt_v), args.emb_dim, args.hidden_dim)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = optim.Adam(params, lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_v[PAD])

    hist = {"epoch": [], "loss": []}
    for ep in range(1, args.epochs + 1):
        enc_out, enc_h = encoder(xs, xl)
        logits, _ = decoder(ys, enc_out, enc_mask, enc_h, teacher_forcing=1.0)
        loss = criterion(logits.reshape(-1, len(tgt_v)), ys.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

        hist["epoch"].append(ep)
        hist["loss"].append(loss.item())
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"epoch {ep:3d}  loss {loss.item():.4f}")

    return {
        "encoder": encoder,
        "decoder": decoder,
        "src_v": src_v,
        "tgt_v": tgt_v,
        "hist": hist,
    }


def translate(encoder, decoder, src_ids, src_v, tgt_v, max_len=12):
    """贪心解码：逐步生成，记录每步注意力权重。"""
    encoder.eval(); decoder.eval()
    with torch.no_grad():
        enc_out, enc_h = encoder(src_ids.unsqueeze(0), torch.tensor([src_ids.size(0)]))
        enc_mask = (src_ids.unsqueeze(0) != src_v[PAD]).long()
        hidden = enc_h
        context = torch.zeros(1, decoder.enc_dim)
        y_prev = torch.tensor([tgt_v[PAD]])
        out_ids, attns = [], []
        for _ in range(max_len):
            logits, hidden, context, attn = decoder.forward_step(
                y_prev, hidden, context, enc_out, enc_mask
            )
            nxt = logits.argmax(dim=2).item()
            attns.append(attn.squeeze(0).tolist())
            if nxt == tgt_v[EOS]:
                break
            out_ids.append(nxt)
            y_prev = torch.tensor([nxt])
    return out_ids, attns


def evaluate(encoder, decoder, pairs, src_v, tgt_v):
    """整句准确率：预测序列与目标序列逐词完全一致的样本占比。"""
    inv_tgt = {v: k for k, v in tgt_v.items()}
    ok = 0
    for ds, ws in pairs:
        src_ids = torch.tensor([src_v[d] for d in ds])
        out_ids, _ = translate(encoder, decoder, src_ids, src_v, tgt_v)
        pred = [inv_tgt[i] for i in out_ids]
        ok += int(pred == ws[:-1])
    return ok / len(pairs)


def show_heatmap(attn_matrix, src_tokens, tgt_tokens):
    """用等宽数字打印注意力矩阵（行=目标词，列=源词）。"""
    print("注意力对齐（行=目标词，列=源词；数字为该目标词分配给源词的权重）")
    print("        " + "".join(f"{s:>6}" for s in src_tokens))
    for tgt, row in zip(tgt_tokens, attn_matrix):
        cells = "".join(f"{a:6.2f}" for a in row)
        print(f"{tgt:>7}  {cells}")


def main():
    args = parse_args()
    out = fit(args)
    encoder, decoder = out["encoder"], out["decoder"]
    src_v, tgt_v = out["src_v"], out["tgt_v"]

    print("\n=== 三条样本的翻译与注意力对齐 ===")
    test = generate(3, seed=args.seed + 999)
    inv_tgt = {v: k for k, v in tgt_v.items()}
    for ds, ws in test:
        src_ids = torch.tensor([src_v[d] for d in ds])
        out_ids, attns = translate(encoder, decoder, src_ids, src_v, tgt_v)
        pred = [inv_tgt[i] for i in out_ids]
        print(f"\n源: {' '.join(ds)}")
        print(f"目标: {' '.join(ws[:-1])}   (应为)")
        print(f"预测: {' '.join(pred)}")
        show_heatmap(attns, ds, pred)

    eval_set = generate(args.n_eval, seed=args.seed + 2024)
    acc = evaluate(encoder, decoder, eval_set, src_v, tgt_v)
    print(f"\n整句准确率（{len(eval_set)} 条留出样本）: {acc:.3f}")


if __name__ == "__main__":
    main()
