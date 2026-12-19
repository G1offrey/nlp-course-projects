"""实验三自包含运行脚本（不改动教师原始文件）。

修复原代码三处导致本机无法运行的问题：
1. model.py 顶层 import torchsummary，本机未安装 -> 本脚本内联同构 LeNet 定义；
2. model_train.py 权重保存路径写死为他人桌面 -> 改为相对本脚本目录；
3. matplotlib plt.show() 在无界面环境无输出 -> 使用 Agg 后端并保存 PNG。

用法：
    python run_exp3.py                 # 完整20轮训练 + 测试
    python run_exp3.py --smoke         # 冒烟：1轮、每轮2个batch
    python run_exp3.py --epochs 5      # 自定义轮数
"""
import argparse
import copy
import json
import os
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import FashionMNIST

BASE = os.path.dirname(os.path.abspath(__file__))

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class LeNet(nn.Module):
    """与教师 model.py 完全同构的 LeNet。"""

    def __init__(self):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.f5 = nn.Linear(400, 120)
        self.f6 = nn.Linear(120, 84)
        self.f7 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.sigmoid(self.c1(x))
        x = self.s2(x)
        x = self.sigmoid(self.c3(x))
        x = self.s4(x)
        x = self.flatten(x)
        x = self.f7(self.f6(self.f5(x)))
        return x


def build_loaders(batch_size=32):
    tf = transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()])
    full = FashionMNIST(root=os.path.join(BASE, "data"), train=True,
                        transform=tf, download=False)
    n_train = round(0.8 * len(full))
    n_val = len(full) - n_train
    train_set, val_set = random_split(full, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_set = FashionMNIST(root=os.path.join(BASE, "data"), train=False,
                            transform=tf, download=False)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, len(train_set), len(val_set), len(test_set)


def run_epoch(model, loader, device, loss_fn, optimizer=None, max_batches=0):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, num = 0.0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for step, (bx, by) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            bx, by = bx.to(device), by.to(device)
            out = model(bx)
            loss = loss_fn(out, by)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * bx.size(0)
            correct += (out.argmax(dim=1) == by).sum().item()
            num += bx.size(0)
    return loss_sum / num, correct / num


def save_curves(df, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["epoch"], df["train_loss_all"], "ro-", label="train_loss")
    axes[0].plot(df["epoch"], df["val_loss_all"], "ys-", label="val_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[1].plot(df["epoch"], df["train_acc_all"], "ro-", label="train_acc")
    axes[1].plot(df["epoch"], df["val_acc_all"], "ys-", label="val_acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_predictions(model, test_loader, device, out_png, n=16):
    model.eval()
    imgs, trues, preds = [], [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            out = model(bx)
            imgs.append(bx.cpu().squeeze().numpy())
            preds.append(out.argmax(dim=1).item())
            trues.append(by.item())
            if len(imgs) >= n:
                break
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i], cmap="gray")
        color = "black" if preds[i] == trues[i] else "red"
        ax.set_title(f"pred:{CLASSES[preds[i]]}\ntrue:{CLASSES[trues[i]]}",
                     fontsize=8, color=color)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return sum(p == t for p, t in zip(preds, trues)) / len(trues)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 1 if args.smoke else args.epochs
    max_batches = 2 if args.smoke else 0

    train_loader, val_loader, test_loader, n_train, n_val, n_test = build_loaders(args.batch_size)
    model = LeNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"device={device} train={n_train} val={n_val} test={n_test} epochs={epochs}")

    train_loss_all, val_loss_all, train_acc_all, val_acc_all, epoch_secs = [], [], [], [], []
    best_acc, best_wts, best_epoch = 0.0, None, -1
    t_start = time.time()

    for epoch in range(epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, device, loss_fn, optimizer, max_batches)
        va_loss, va_acc = run_epoch(model, val_loader, device, loss_fn, None, max_batches)
        train_loss_all.append(tr_loss)
        train_acc_all.append(tr_acc)
        val_loss_all.append(va_loss)
        val_acc_all.append(va_acc)
        dt = time.time() - t0
        epoch_secs.append(dt)
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            best_wts = copy.deepcopy(model.state_dict())
        print(f"epoch {epoch}/{epochs - 1} train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} {dt:.1f}s", flush=True)

    total_sec = time.time() - t_start
    model.load_state_dict(best_wts)
    test_loss, test_acc = run_epoch(model, test_loader, device, loss_fn, None)

    df = pd.DataFrame({
        "epoch": range(epochs), "train_loss_all": train_loss_all,
        "val_loss_all": val_loss_all, "train_acc_all": train_acc_all,
        "val_acc_all": val_acc_all,
    })
    csv_path = os.path.join(BASE, "exp3_train_log.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    curve_path = os.path.join(BASE, "exp3_curves.png")
    save_curves(df, curve_path)
    pred_path = os.path.join(BASE, "exp3_predictions.png")
    sample_acc = save_predictions(model, test_loader, device, pred_path)

    ckpt_path = os.path.join(BASE, "best_model_para_exp3.pth")
    torch.save(best_wts, ckpt_path)

    result = {
        "device": str(device), "epochs": epochs, "batch_size": args.batch_size,
        "lr": args.lr, "seed": args.seed,
        "n_train": n_train, "n_val": n_val, "n_test": n_test,
        "best_epoch": best_epoch, "best_val_acc": best_acc,
        "test_loss": test_loss, "test_acc": test_acc,
        "sample16_acc": sample_acc,
        "total_sec": total_sec,
        "mean_epoch_sec": float(np.mean(epoch_secs)),
        "final_train_loss": train_loss_all[-1], "final_train_acc": train_acc_all[-1],
        "final_val_loss": val_loss_all[-1], "final_val_acc": val_acc_all[-1],
    }
    json_path = os.path.join(BASE, "exp3_result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"artifacts: {csv_path} | {curve_path} | {pred_path} | {ckpt_path} | {json_path}")


if __name__ == "__main__":
    main()
