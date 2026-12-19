"""实验一报告用图（增强版）：基于 minibatch 训练的模型。

与 make_figures.py 的差别：
    1. 训练改用 train_v2.fit（batch=32、300 条语料），与报告正文的表格同源
    2. 额外出一张对照图：全量单步（原实现）与 minibatch 的 token 准确率曲线

输出到 ..\\figures\\，覆盖同名旧图（旧图来自每轮仅一次更新的训练设置，不再作为报告素材）：
    exp1_transition.png    CRF 标签转移得分热图
    exp1_curve.png         minibatch 训练的损失与准确率
    exp1_batch_compare.png 两种更新方式的准确率对照
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_v2 import parse_args, fit

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "figures"))


def plot_transition(model, tag2idx, path):
    labels = [t for t in ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"] if t in tag2idx]
    idx = [tag2idx[t] for t in labels]
    mat = model.trans.detach()[idx][:, idx].numpy()

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    vmax = float(np.abs(mat).max())
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("下一标签")
    ax.set_ylabel("当前标签")
    ax.set_title("CRF 学到的标签转移得分（红=鼓励，蓝=抑制）", pad=12)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if abs(v) > vmax * 0.55 else "#222222")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curve(hist, path):
    ep = hist["epoch"]
    fig, ax1 = plt.subplots(figsize=(7.2, 4.2))
    l1, = ax1.plot(ep, hist["loss"], color="#2f6fb3", lw=1.8, label="训练损失 NLL")
    ax1.set_xlabel("训练轮次 epoch")
    ax1.set_ylabel("负对数似然损失", color="#2f6fb3")
    ax1.tick_params(axis="y", labelcolor="#2f6fb3")
    ax1.grid(alpha=0.25, ls="--", lw=0.6)

    ax2 = ax1.twinx()
    l2, = ax2.plot(ep, hist["acc"], color="#c0504d", lw=1.8, label="测试集 token 准确率")
    ax2.set_ylabel("token 级准确率", color="#c0504d")
    ax2.tick_params(axis="y", labelcolor="#c0504d")
    ax2.set_ylim(0, 1.02)

    ax1.set_title("BiLSTM-CRF 训练过程（minibatch=32，300 条语料）")
    ax1.legend(handles=[l1, l2], loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_batch_compare(hist_full, hist_mini, path):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(hist_full["epoch"], hist_full["acc"], color="#8c8c8c", lw=1.8, ls="--",
            label="全量单步（原实现，300 轮=300 次更新）")
    ax.plot(hist_mini["epoch"], hist_mini["acc"], color="#2f6fb3", lw=2.0,
            label="minibatch=32（300 轮=3000 次更新）")
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("测试集 token 准确率")
    ax.set_ylim(0, 1.02)
    ax.axhline(0.344, color="#c0504d", lw=1.0, ls=":",
               label="全预测 O 的基线 0.344")
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    ax.set_title("更新方式对收敛的影响（同一数据、同一轮数）")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    # 报告正文的表2、表3、表5 均基于 300 条语料，图必须与表格同源
    args = parse_args([])
    args.n_train = 300
    out = fit(args, verbose=False)

    # 对照图：固定 300 条语料与 300 轮，只改 batch 大小，保证归因干净
    full = parse_args([])
    full.n_train, full.batch_size = 300, 300
    out_full = fit(full, verbose=False)

    mini = parse_args([])
    mini.n_train, mini.batch_size = 300, 32
    out_mini = fit(mini, verbose=False)

    os.makedirs(OUT, exist_ok=True)
    p1 = os.path.join(OUT, "exp1_transition.png")
    p2 = os.path.join(OUT, "exp1_curve.png")
    p3 = os.path.join(OUT, "exp1_batch_compare.png")

    plot_transition(out["model"], out["tag2idx"], p1)
    plot_curve(out["hist"], p2)
    plot_batch_compare(out_full["hist"], out_mini["hist"], p3)

    print("主模型  最终 loss %.4f  token acc %.3f" % (out["hist"]["loss"][-1], out["hist"]["acc"][-1]))
    print("全量组  最终 loss %.4f  token acc %.3f" % (out_full["hist"]["loss"][-1], out_full["hist"]["acc"][-1]))
    print("小组    最终 loss %.4f  token acc %.3f" % (out_mini["hist"]["loss"][-1], out_mini["hist"]["acc"][-1]))
    for p in (p1, p2, p3):
        print("saved:", p, "%.0f KB" % (os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
