"""实验一诊断：token 准确率掩盖了什么。

跑三件事：
    1. 标签分布  —— O 标签占比决定 token acc 的"免费基线"
    2. 实体级 P/R/F1（BIO 转 span 后按类型严格匹配）
    3. 训练集 vs 测试集表现 —— 区分欠拟合与过拟合

用法：
    python diag.py                # 默认 300 轮，与 train.py 同参
    python diag.py --epochs 800
"""

import argparse
from collections import Counter

from train import fit, batchify, evaluate
from data import generate, build_vocab


def extract_spans(tags):
    """BIO 序列转实体集合 {(start, end, type)}，end 为开区间。"""
    spans = []
    start, typ = None, None
    for i, t in enumerate(tags):
        if t.startswith("B-"):
            if start is not None:
                spans.append((start, i, typ))
            start, typ = i, t[2:]
        elif t.startswith("I-"):
            if start is None or typ != t[2:]:
                # 非法的 I 开头：按 B 处理，避免静默丢实体
                if start is not None:
                    spans.append((start, i, typ))
                start, typ = i, t[2:]
        else:
            if start is not None:
                spans.append((start, i, typ))
                start, typ = None, None
    if start is not None:
        spans.append((start, len(tags), typ))
    return set(spans)


def entity_prf(gold_list, pred_list, types=("PER", "LOC", "ORG")):
    """按类型统计实体级精确率/召回率/F1。"""
    stats = {t: {"tp": 0, "fp": 0, "fn": 0} for t in types}
    for gold, pred in zip(gold_list, pred_list):
        g = extract_spans(gold)
        p = extract_spans(pred)
        for t in types:
            gt = {(s, e) for s, e, ty in g if ty == t}
            pt = {(s, e) for s, e, ty in p if ty == t}
            stats[t]["tp"] += len(gt & pt)
            stats[t]["fp"] += len(pt - gt)
            stats[t]["fn"] += len(gt - pt)
    rows, total = [], {"tp": 0, "fp": 0, "fn": 0}
    for t in types:
        s = stats[t]
        prec = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        rec = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append((t, prec, rec, f1, s["tp"], s["fp"], s["fn"]))
        for k in total:
            total[k] += s[k]
    prec = total["tp"] / (total["tp"] + total["fp"]) if total["tp"] + total["fp"] else 0.0
    rec = total["tp"] / (total["tp"] + total["fn"]) if total["tp"] + total["fn"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return rows, (prec, rec, f1), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--emb-dim", type=int, default=32)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = fit(args, verbose=False)
    model, idx2tag = out["model"], out["idx2tag"]
    train_data, test_data = out["train_data"], out["test_data"]
    tx, ty, tmask, tlen = batchify(test_data, out["word2idx"], out["tag2idx"], out["tag2idx"]["<PAD>"])
    tr_x, tr_y, tr_mask, tr_len = batchify(train_data, out["word2idx"], out["tag2idx"], out["tag2idx"]["<PAD>"])

    # 1. 标签分布
    cnt = Counter()
    for _, tags in train_data + test_data:
        cnt.update(tags)
    total_tok = sum(cnt.values())
    o_ratio = cnt["O"] / total_tok
    print(f"\n=== 1. 标签分布（共 {total_tok} 个 token）===")
    for tag, c in cnt.most_common():
        print(f"  {tag:<8} {c:6d}  {c / total_tok:6.2%}")
    print(f"  → 全预测 O 的 token 准确率 = {o_ratio:.4f}（这是 token acc 的免费基线）")

    # 2. 训练集与测试集
    model.eval()
    tr_acc = evaluate(model, tr_x, tr_y, tr_mask, tr_len, idx2tag)
    te_acc = evaluate(model, tx, ty, tmask, tlen, idx2tag)
    print(f"\n=== 2. 训练集 vs 测试集 token 准确率 ===")
    print(f"  训练集 {tr_acc:.4f}   测试集 {te_acc:.4f}   差距 {tr_acc - te_acc:+.4f}")

    # 3. 实体级 P/R/F1
    preds = model(tx, tlen)
    gold_seqs, pred_seqs = [], []
    for i, pred in enumerate(preds):
        n = tlen[i].item()
        gold_seqs.append([idx2tag[t] for t in ty[i, :n].tolist()])
        pred_seqs.append([idx2tag[p] for p in pred[:n]])

    rows, overall, total = entity_prf(gold_seqs, pred_seqs)
    print(f"\n=== 3. 实体级 P/R/F1（测试集 {len(test_data)} 句，严格 span 匹配）===")
    print(f"  {'类型':<6}{'P':>8}{'R':>8}{'F1':>8}{'TP':>6}{'FP':>6}{'FN':>6}")
    for t, p, r, f, tp, fp, fn in rows:
        print(f"  {t:<6}{p:>8.3f}{r:>8.3f}{f:>8.3f}{tp:>6d}{fp:>6d}{fn:>6d}")
    print(f"  {'微平均':<6}{overall[0]:>8.3f}{overall[1]:>8.3f}{overall[2]:>8.3f}"
          f"{total['tp']:>6d}{total['fp']:>6d}{total['fn']:>6d}")
    print(f"\n  → token acc {te_acc:.4f} vs 实体 F1 {overall[2]:.4f}，"
          f"差值 {te_acc - overall[2]:+.4f} 即指标稀释程度")


if __name__ == "__main__":
    main()
