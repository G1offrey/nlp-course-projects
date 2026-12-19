"""实验二报告用图（增强版）：基于修正 teacher forcing 且启用位置编码的模型。

与 make_figures.py 的差别：
    1. 训练使用 train_v2.fit（fix_offset=True, pos_enc=True），整句准确率 0.994 而非 0.905
    2. 额外出一张对照图：同一重复数字样例在「无位置编码」与「有位置编码」下的注意力分布

输出到 ..\\figures\\，覆盖同名旧图（旧图来自存在输入错位的模型，不再作为报告素材）：
    exp2_attention.png         注意力对齐热图（一般样例）
    exp2_attention_dup.png     重复数字样例的注意力
    exp2_curve.png             训练损失（对数纵轴）
    exp2_posenc_compare.png    位置编码前后对照（左无右有）
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import generate
from train_v2 import parse_args, fit, translate

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "figures"))


def _heat(ax, attn, src_tokens, tgt_tokens, title, show_cbar=True, fig=None):
    mat = np.array(attn[: len(tgt_tokens)], dtype=float)
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(src_tokens)), src_tokens)
    ax.set_yticks(range(len(tgt_tokens)), tgt_tokens)
    ax.set_xlabel("源句 token")
    ax.set_ylabel("生成的目标词")
    ax.set_title(title, pad=10, fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else "#222222")
    if show_cbar and fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="注意力权重")
    return mat


def plot_attention(attn, src_tokens, tgt_tokens, path, title):
    fig, ax = plt.subplots(figsize=(max(4.6, 0.72 * len(src_tokens) + 2.4),
                                    0.62 * len(tgt_tokens) + 1.9))
    _heat(ax, attn, src_tokens, tgt_tokens, title, True, fig)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curve(hist, path):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(hist["epoch"], hist["loss"], color="#2f6fb3", lw=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("交叉熵损失（对数刻度）")
    ax.set_title("Luong 注意力 NMT 的训练损失（修正错位 + 位置编码）")
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def decode_one(encoder, decoder, ds, src_v, tgt_v, inv_tgt, beam=1):
    src_ids = torch.tensor([src_v[d] for d in ds])
    out_ids, attns = translate(encoder, decoder, src_ids, src_v, tgt_v, beam)
    return [inv_tgt[i] for i in out_ids], attns


def main():
    base = parse_args([])
    base.pos_enc = True
    out = fit(base, verbose=False)
    encoder, decoder = out["encoder"], out["decoder"]
    src_v, tgt_v = out["src_v"], out["tgt_v"]
    inv_tgt = {v: k for k, v in tgt_v.items()}

    pool = generate(60, seed=base.seed + 999)
    good = []
    for ds, ws in pool:
        pred, attn = decode_one(encoder, decoder, ds, src_v, tgt_v, inv_tgt)
        if pred == ws[:-1]:
            good.append((ds, pred, attn))
    print("正确样本 %d / %d" % (len(good), len(pool)))

    plain = next((g for g in good if len(set(g[0])) == len(g[0]) and 4 <= len(g[0]) <= 6), good[0])
    dup = next((g for g in good if any(g[0][i] == g[0][i + 1] for i in range(len(g[0]) - 1))), None)
    if dup is None:
        dup = next((g for g in good if len(set(g[0])) < len(g[0])), plain)

    os.makedirs(OUT, exist_ok=True)
    p1 = os.path.join(OUT, "exp2_attention.png")
    p2 = os.path.join(OUT, "exp2_attention_dup.png")
    p3 = os.path.join(OUT, "exp2_curve.png")
    p4 = os.path.join(OUT, "exp2_posenc_compare.png")

    plot_attention(plain[2], plain[0], plain[1], p1,
                   "注意力对齐：%s → %s" % (" ".join(plain[0]), " ".join(plain[1])))
    plot_attention(dup[2], dup[0], dup[1], p2,
                   "含相邻重复：%s → %s" % (" ".join(dup[0]), " ".join(dup[1])))
    plot_curve(out["hist"], p3)

    # 对照图：同一重复样例，无位置编码 vs 有位置编码
    alt = parse_args([])
    alt.pos_enc = False
    out_no = fit(alt, verbose=False)
    pred_no, attn_no = decode_one(out_no["encoder"], out_no["decoder"], dup[0],
                                  out_no["src_v"], out_no["tgt_v"],
                                  {v: k for k, v in out_no["tgt_v"].items()})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 0.48 * len(dup[1]) + 1.8))
    _heat(axes[0], attn_no, dup[0], dup[1], "无位置编码（摊分）", False, fig)
    _heat(axes[1], dup[2], dup[0], dup[1], "有位置编码（可区分）", False, fig)
    fig.suptitle("同一重复数字样例的注意力对照：%s" % " ".join(dup[0]), fontsize=11)
    fig.tight_layout()
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)

    print("普通样例 源 %s → 预测 %s" % (" ".join(plain[0]), " ".join(plain[1])))
    print("重复样例 源 %s → 预测 %s（无位置编码时预测 %s）"
          % (" ".join(dup[0]), " ".join(dup[1]), " ".join(pred_no)))
    print("最终 loss %.5f" % out["hist"]["loss"][-1])
    for p in (p1, p2, p3, p4):
        print("saved:", p, "%.0f KB" % (os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
