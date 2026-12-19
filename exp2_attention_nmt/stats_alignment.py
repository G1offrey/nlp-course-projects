"""拆解整句准确率：长度对齐 与 内容正确 各自贡献多少。

用于回答一个概念问题——整句准确率到底在衡量什么。
输出四项：
  1) 长度正确率      生成序列与金标长度相同的比例
  2) 整句准确率      长度相同且每一位都正确的比例
  3) 长度对但内容错  说明「学会数长度」比「每个词都对」容易
  4) 逐位准确率      token 级正确率，并检验 整句 ≈ 逐位^平均句长
"""

import torch

from data import EOS, PAD, build_vocab, generate
from train_v2 import fit, parse_args, translate


def main():
    args = parse_args([])
    args.pos_enc = True
    args.fix_offset = True

    out = fit(args, verbose=False)
    enc, dec = out["encoder"], out["decoder"]
    src_v, tgt_v = out["src_v"], out["tgt_v"]
    inv = {v: k for k, v in tgt_v.items()}

    pairs = generate(args.n_eval, seed=args.seed + 2024)
    n = len(pairs)
    sent_ok = 0
    len_ok = 0
    len_ok_bad = 0
    tok_ok = 0
    tok_all = 0
    len_hist = []
    examples = []

    for ds, ws in pairs:
        gold = ws[:-1]
        out_ids, _ = translate(
            enc, dec, torch.tensor([src_v[d] for d in ds]), src_v, tgt_v, 1
        )
        pred = [inv[i] for i in out_ids]
        len_hist.append(len(gold))

        for a, b in zip(pred, gold):
            tok_all += 1
            tok_ok += int(a == b)

        if len(pred) == len(gold):
            len_ok += 1
            if pred == gold:
                sent_ok += 1
            else:
                len_ok_bad += 1
                if len(examples) < 5:
                    examples.append((ds, gold, pred))

    avg_len = sum(len_hist) / n
    p_tok = tok_ok / tok_all
    print()
    print("留出样本 %d 条，平均句长 %.2f" % (n, avg_len))
    print("长度正确率          %.4f  (%d/%d)" % (len_ok / n, len_ok, n))
    print("整句准确率          %.4f  (%d/%d)" % (sent_ok / n, sent_ok, n))
    print("长度对但内容错      %.4f  (%d/%d)" % (len_ok_bad / n, len_ok_bad, n))
    print("逐位 token 准确率   %.4f  (%d/%d)" % (p_tok, tok_ok, tok_all))
    print("独立假设下 整句≈逐位^平均句长 = %.4f" % (p_tok ** avg_len))

    if examples:
        print()
        print("长度正确但内容错误的样例：")
        for ds, gold, pred in examples:
            print("  源  : " + " ".join(ds))
            print("  金标: " + " ".join(gold))
            print("  预测: " + " ".join(pred))


if __name__ == "__main__":
    main()
