"""生成实验二的报告用图（跑一次 train 后出三张 PNG）。

用法（在 PowerShell 里）：
    & "D:\anaconda\envs\d2l\python.exe" make_figures.py

输出到 ..\\figures\\：
    exp2_attention.png      注意力对齐热图（一般样例，对角线）
    exp2_attention_dup.png  注意力热图（源句含重复数字，展示权重摊分）
    exp2_curve.png          loss 曲线（对数纵轴）
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import generate, PAD, EOS
from train import parse_args, fit, translate

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "figures"))


def plot_attention(attn, src_tokens, tgt_tokens, path, title):
    mat = np.array(attn[:len(tgt_tokens)], dtype=float)
    fig, ax = plt.subplots(figsize=(max(4.6, 0.72 * len(src_tokens) + 2.4), 0.62 * len(tgt_tokens) + 1.9))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(src_tokens)), src_tokens)
    ax.set_yticks(range(len(tgt_tokens)), tgt_tokens)
    ax.set_xlabel("源句 token")
    ax.set_ylabel("生成的目标词")
    ax.set_title(title, pad=12, fontsize=11)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if v > 0.55 else "#222222")

    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="注意力权重")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curve(hist, path):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(hist["epoch"], hist["loss"], color="#2f6fb3", lw=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("交叉熵损失（对数刻度）")
    ax.set_title("Luong 注意力 NMT 的训练损失")
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def decode_one(encoder, decoder, ds, src_v, tgt_v, inv_tgt):
    src_ids = torch.tensor([src_v[d] for d in ds])
    out_ids, attns = translate(encoder, decoder, src_ids, src_v, tgt_v)
    return [inv_tgt[i] for i in out_ids], attns


def main():
    args = parse_args([])
    out = fit(args, verbose=False)
    encoder, decoder = out["encoder"], out["decoder"]
    src_v, tgt_v = out["src_v"], out["tgt_v"]
    inv_tgt = {v: k for k, v in tgt_v.items()}

    # 只挑「预测完全正确」的样本作图，避免把错误样例放进报告
    pool = generate(40, seed=args.seed + 999)
    good = []
    for ds, ws in pool:
        pred, attn = decode_one(encoder, decoder, ds, src_v, tgt_v, inv_tgt)
        if pred == ws[:-1]:
            good.append((ds, pred, attn))
    plain = next((g for g in good if len(set(g[0])) == len(g[0]) and 4 <= len(g[0]) <= 6), good[0])
    # 优先挑「相邻重复」的样本：第二个重复词的注意力会摊到两个相同位置上
    dup = next((g for g in good
                if any(g[0][i] == g[0][i + 1] for i in range(len(g[0]) - 1))), None)
    if dup is None:
        dup = next((g for g in good if len(set(g[0])) < len(g[0])), plain)

    os.makedirs(OUT, exist_ok=True)
    p1 = os.path.join(OUT, "exp2_attention.png")
    p2 = os.path.join(OUT, "exp2_attention_dup.png")
    p3 = os.path.join(OUT, "exp2_curve.png")

    plot_attention(plain[2], plain[0], plain[1], p1,
                   "注意力对齐：%s → %s" % (" ".join(plain[0]), " ".join(plain[1])))
    plot_attention(dup[2], dup[0], dup[1], p2,
                   "重复数字样例：%s → %s" % (" ".join(dup[0]), " ".join(dup[1])))
    plot_curve(out["hist"], p3)

    print("正确样本 %d / %d" % (len(good), len(pool)))
    print("普通样例 源 %s → 预测 %s" % (" ".join(plain[0]), " ".join(plain[1])))
    print("重复样例 源 %s → 预测 %s" % (" ".join(dup[0]), " ".join(dup[1])))
    print("最终 loss %.5f" % out["hist"]["loss"][-1])
    for p in (p1, p2, p3):
        print("saved:", p, "%.0f KB" % (os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
