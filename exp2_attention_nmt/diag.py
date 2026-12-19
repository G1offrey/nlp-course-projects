"""实验二诊断：0.905 的整句准确率错在哪里。

按三个维度拆分错误率，定位瓶颈：
    1. 句长      —— 是否长句崩
    2. 相邻重复  —— 同内容 token 无法区分（无位置编码的直接后果）
    3. 错误位置  —— 错在第几位，是否集中在尾部

用法：
    python diag.py
    python diag.py --epochs 400
"""

import argparse
from collections import defaultdict

import torch

from data import generate
from train import fit, translate, parse_args as train_parse_args


def has_adjacent_dup(seq):
    """相邻位置是否有相同 token（如 7 7）。"""
    return any(a == b for a, b in zip(seq, seq[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = fit(args, verbose=False)
    encoder, decoder = out["encoder"], out["decoder"]
    src_v, tgt_v = out["src_v"], out["tgt_v"]
    inv_tgt = {v: k for k, v in tgt_v.items()}

    eval_set = generate(args.n_eval, seed=args.seed + 2024)

    by_len = defaultdict(lambda: [0, 0])       # len -> [correct, total]
    by_dup = defaultdict(lambda: [0, 0])       # has_dup -> [correct, total]
    err_pos = defaultdict(int)                 # 第几位出错
    err_kind = defaultdict(int)                # 错误类型
    wrong_samples = []

    for ds, ws in eval_set:
        src_ids = torch.tensor([src_v[d] for d in ds])
        out_ids, _ = translate(encoder, decoder, src_ids, src_v, tgt_v)
        pred = [inv_tgt[i] for i in out_ids]
        gold = ws[:-1]                         # 去掉 <eos>
        ok = pred == gold

        by_len[len(ds)][0] += int(ok)
        by_len[len(ds)][1] += 1
        key = has_adjacent_dup(ds)
        by_dup[key][0] += int(ok)
        by_dup[key][1] += 1

        if not ok:
            for i, (p, g) in enumerate(zip(pred + [None] * 20, gold + [None] * 20)):
                if p != g:
                    err_pos[i] += 1
                    if p is None:
                        err_kind["提前截断（少生成）"] += 1
                    elif g is None:
                        err_kind["多余输出（未停）"] += 1
                    elif i > 0 and g == pred[i - 1]:
                        err_kind["重复位混淆"] += 1
                    else:
                        err_kind["单词替换"] += 1
                    break
            if len(wrong_samples) < 6:
                wrong_samples.append((ds, gold, pred))

    print(f"\n=== 1. 按句长 ===")
    print(f"  {'长度':<6}{'准确率':>10}{'样本数':>8}")
    for L in sorted(by_len):
        c, n = by_len[L]
        print(f"  {L:<6}{c / n:>10.3f}{n:>8d}")

    print(f"\n=== 2. 按是否含相邻重复 token ===")
    for k in (False, True):
        if k in by_dup:
            c, n = by_dup[k]
            label = "含相邻重复" if k else "无相邻重复"
            print(f"  {label:<12}{c / n:>10.3f}{n:>8d}")

    print(f"\n=== 3. 首次出错位置分布 ===")
    for pos in sorted(err_pos):
        print(f"  第{pos + 1}位: {err_pos[pos]}")

    print(f"\n=== 4. 错误类型 ===")
    for k, v in sorted(err_kind.items(), key=lambda x: -x[1]):
        print(f"  {k:<16}{v}")

    print(f"\n=== 5. 错例（最多 6 条）===")
    for ds, gold, pred in wrong_samples:
        print(f"  源  : {' '.join(ds)}")
        print(f"  应得: {' '.join(gold)}")
        print(f"  预测: {' '.join(pred)}")
        print()


if __name__ == "__main__":
    main()
