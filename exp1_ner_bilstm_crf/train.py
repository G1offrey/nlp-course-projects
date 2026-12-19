"""训练入口：python train.py --epochs 300

CPU 上约十几秒完成。演示 CRF 学出的标签转移约束与实体识别效果。

代码结构：
    fit(args)  —— 完整训练流程，返回模型与训练历史（供 make_figures.py 复用）
    main()     —— 命令行入口，打印转移矩阵与三条预测样例
"""

import argparse
import random

import torch
import torch.optim as optim

from data import generate, build_vocab, encode
from model import BiLSTM_CRF


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--n-train", type=int, default=300)
    p.add_argument("--n-test", type=int, default=60)
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def batchify(pairs, word2idx, tag2idx, pad_tag):
    """把不等长句子 pad 成等长 batch，并给出 mask。"""
    encoded = [encode(w, t, word2idx, tag2idx) for w, t in pairs]
    maxlen = max(len(x) for x, _ in encoded)
    xs = torch.full((len(encoded), maxlen), 0, dtype=torch.long)
    ys = torch.full((len(encoded), maxlen), pad_tag, dtype=torch.long)
    mask = torch.zeros(len(encoded), maxlen, dtype=torch.long)
    lengths = torch.zeros(len(encoded), dtype=torch.long)
    for i, (x, y) in enumerate(encoded):
        xs[i, :len(x)] = torch.tensor(x)
        ys[i, :len(y)] = torch.tensor(y)
        mask[i, :len(y)] = 1
        lengths[i] = len(y)
    return xs, ys, mask, lengths


def evaluate(model, xs, ys, mask, lengths, idx2tag):
    hits = total = 0
    preds = model(xs, lengths)
    for i, pred in enumerate(preds):
        n = lengths[i].item()
        gold = ys[i, :n].tolist()
        hits += sum(a == b for a, b in zip(gold, pred[:n]))
        total += n
    return hits / total


def fit(args, verbose=True):
    """跑完整训练，返回模型、词表与逐轮历史。"""
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_data = generate(args.n_train, seed=args.seed)
    test_data = generate(args.n_test, seed=args.seed + 1000)
    word2idx, tag2idx = build_vocab(train_data + test_data)
    # 标签表加一个 <PAD> 专用于 batch 填充，不参与 CRF
    tag2idx["<PAD>"] = len(tag2idx)
    pad_tag = tag2idx["<PAD>"]
    idx2tag = {v: k for k, v in tag2idx.items()}

    xs, ys, mask, lengths = batchify(train_data, word2idx, tag2idx, pad_tag)
    tx, ty, tmask, tlen = batchify(test_data, word2idx, tag2idx, pad_tag)

    model = BiLSTM_CRF(len(word2idx), tag2idx, args.emb_dim, args.hidden_dim)
    opt = optim.SGD(model.parameters(), lr=args.lr)

    hist = {"epoch": [], "loss": [], "acc": []}
    for epoch in range(args.epochs):
        model.train()
        loss = model.neg_log_likelihood(xs, ys, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()

        acc = evaluate(model, tx, ty, tmask, tlen, idx2tag)
        hist["epoch"].append(epoch + 1)
        hist["loss"].append(loss.item())
        hist["acc"].append(acc)

        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(f"epoch {epoch+1:3d}  loss {loss.item():.4f}  test-token-acc {acc:.3f}")

    return {
        "model": model,
        "tag2idx": tag2idx,
        "idx2tag": idx2tag,
        "word2idx": word2idx,
        "train_data": train_data,
        "test_data": test_data,
        "tx": tx,
        "tlen": tlen,
        "hist": hist,
    }


def main():
    args = parse_args()
    out = fit(args)
    model, tag2idx, idx2tag = out["model"], out["tag2idx"], out["idx2tag"]
    test_data, tx, tlen = out["test_data"], out["tx"], out["tlen"]

    print(f"\n词表 {len(out['word2idx'])} 词，标签表 {len(tag2idx)-1} 个（另加 <PAD>）")
    print("标签:", [t for t in tag2idx if t != "<PAD>"])

    print("\n=== 学到的转移得分（只列语义标签，START/STOP 略）===")
    present = [t for t in ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"] if t in tag2idx]
    relevant = [tag2idx[t] for t in present]
    print("从\\到".ljust(9) + "".join(t[:7].rjust(9) for t in present))
    for i, ti in zip(relevant, present):
        print(ti.ljust(9) + "".join(f"{model.trans[i, j].item():9.2f}" for j in relevant))

    print("\n=== 三条测试句的预测 ===")
    model.eval()
    preds = model(tx, tlen)
    for i in range(min(3, len(preds))):
        words = test_data[i][0]
        gold_tags = test_data[i][1]
        pred_tags = [idx2tag[p] for p in preds[i][:tlen[i].item()]]
        print("原句:", " ".join(words))
        print("真实:", " ".join(f"{w}/{g}" for w, g in zip(words, gold_tags)))
        print("预测:", " ".join(f"{w}/{p}" for w, p in zip(words, pred_tags)))
        print()


if __name__ == "__main__":
    main()
