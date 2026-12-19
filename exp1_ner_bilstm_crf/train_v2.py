"""实验一增强版：把"每轮一次全量更新"改为真正的 minibatch 训练，并补实体级 F1。

原 train.py 的 fit() 里，300 条样本作为一个 batch、每轮只做 1 次梯度更新，
300 轮 = 300 次更新。这不是常规训练设置，也是 loss 到 300 轮仍在下降的原因。

本脚本提供四个可单独开关的增强项，用于归因：
    --batch-size 32      minibatch（1 = 原全量行为）
    --n-train 2000       扩充合成语料
    --hidden-dim 128     加大隐层
    --epochs 300         轮数

用法：
    python train_v2.py                                   # 默认增强组合
    python train_v2.py --batch-size 1                    # 回到全量单步，作对照
    python train_v2.py --batch-size 32 --n-train 300     # 只改 minibatch
"""

import argparse
import random
import time

import torch
import torch.optim as optim

from data import generate, build_vocab
from model import BiLSTM_CRF
from train import batchify, evaluate
from diag import entity_prf


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def fit(args, verbose=True):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_data = generate(args.n_train, seed=args.seed)
    test_data = generate(args.n_test, seed=args.seed + 1000)
    word2idx, tag2idx = build_vocab(train_data + test_data)
    tag2idx["<PAD>"] = len(tag2idx)
    pad_tag = tag2idx["<PAD>"]
    idx2tag = {v: k for k, v in tag2idx.items()}

    xs, ys, mask, lengths = batchify(train_data, word2idx, tag2idx, pad_tag)
    tx, ty, tmask, tlen = batchify(test_data, word2idx, tag2idx, pad_tag)

    model = BiLSTM_CRF(len(word2idx), tag2idx, args.emb_dim, args.hidden_dim)
    opt = optim.SGD(model.parameters(), lr=args.lr)

    n = xs.size(0)
    bs = min(args.batch_size, n) if args.batch_size > 0 else n
    steps_per_epoch = (n + bs - 1) // bs
    order = list(range(n))

    hist = {"epoch": [], "loss": [], "acc": []}
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(order)
        total_loss, nb = 0.0, 0
        for i in range(0, n, bs):
            idx = order[i: i + bs]
            if len(idx) < 2:                      # CRF 的 viterbi 需 batch>=1，单条也可，跳过空
                continue
            bi = torch.tensor(idx)
            loss = model.neg_log_likelihood(xs[bi], ys[bi], mask[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            nb += 1

        acc = evaluate(model, tx, ty, tmask, tlen, idx2tag)
        avg_loss = total_loss / max(nb, 1)
        hist["epoch"].append(epoch + 1)
        hist["loss"].append(avg_loss)
        hist["acc"].append(acc)

        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(f"epoch {epoch+1:3d}  loss {avg_loss:.4f}  test-token-acc {acc:.3f}")

    if verbose:
        print(f"\n训练耗时 {time.time() - t0:.1f} 秒，每轮 {steps_per_epoch} 次更新，"
              f"共 {steps_per_epoch * args.epochs} 次")
    return {"model": model, "idx2tag": idx2tag, "tx": tx, "ty": ty, "tlen": tlen,
            "tag2idx": tag2idx, "hist": hist, "test_data": test_data}


def report(out, n_test):
    model, idx2tag = out["model"], out["idx2tag"]
    tx, ty, tlen = out["tx"], out["ty"], out["tlen"]
    model.eval()
    preds = model(tx, tlen)
    gold_seqs, pred_seqs = [], []
    for i, pred in enumerate(preds):
        n = tlen[i].item()
        gold_seqs.append([idx2tag[t] for t in ty[i, :n].tolist()])
        pred_seqs.append([idx2tag[p] for p in pred[:n]])
    rows, overall, total = entity_prf(gold_seqs, pred_seqs)
    print(f"\n=== 实体级 P/R/F1（{n_test} 句留出）===")
    print(f"  {'类型':<6}{'P':>8}{'R':>8}{'F1':>8}{'TP':>6}{'FP':>6}{'FN':>6}")
    for t, p, r, f, tp, fp, fn in rows:
        print(f"  {t:<6}{p:>8.3f}{r:>8.3f}{f:>8.3f}{tp:>6d}{fp:>6d}{fn:>6d}")
    print(f"  {'微平均':<6}{overall[0]:>8.3f}{overall[1]:>8.3f}{overall[2]:>8.3f}"
          f"{total['tp']:>6d}{total['fp']:>6d}{total['fn']:>6d}")
    return overall, rows


def main():
    args = parse_args()
    out = fit(args, verbose=not args.quiet)
    overall, _ = report(out, args.n_test)
    print(f"\n[epochs={args.epochs} n_train={args.n_train} batch={args.batch_size} "
          f"hidden={args.hidden_dim}]")
    print(f"实体微平均 F1: {overall[2]:.4f}")


if __name__ == "__main__":
    main()
