"""生成实验一的报告用图（跑一次 train 后出两张 PNG）。

用法（在 PowerShell 里）：
    & "D:\anaconda\envs\d2l\python.exe" make_figures.py

输出到 ..\\figures\\：
    exp1_transition.png   CRF 标签转移得分热图
    exp1_curve.png        loss 与 token 准确率曲线
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import parse_args, fit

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

    ax1.set_title("BiLSTM-CRF 训练过程：损失下降，准确率上升")
    ax1.legend(handles=[l1, l2], loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args([])
    out = fit(args, verbose=False)
    os.makedirs(OUT, exist_ok=True)

    p1 = os.path.join(OUT, "exp1_transition.png")
    p2 = os.path.join(OUT, "exp1_curve.png")
    plot_transition(out["model"], out["tag2idx"], p1)
    plot_curve(out["hist"], p2)

    print("最终 loss %.4f，token 准确率 %.3f" % (out["hist"]["loss"][-1], out["hist"]["acc"][-1]))
    for p in (p1, p2):
        print("saved:", p, "%.0f KB" % (os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
