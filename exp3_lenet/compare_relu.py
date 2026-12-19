"""控制变量实验：仅将LeNet的Sigmoid替换为ReLU，其余配置与run_exp3.py完全一致。

用于支撑实验报告中「ReLU与Sigmoid优缺点对比」的分析要求。
输出：relu_train_log.csv / relu_result.json / exp3_relu_curves.png
"""
import copy
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from run_exp3 import LeNet, build_loaders, run_epoch, save_curves, BASE


class LeNetReLU(nn.Module):
    """与LeNet同构，仅激活函数改为ReLU。"""
    def __init__(self):
        super().__init__()
        self.act = nn.ReLU()
        self.c1 = nn.Conv2d(1, 6, 5, padding=2)
        self.s2 = nn.AvgPool2d(2, stride=2)
        self.c3 = nn.Conv2d(6, 16, 5)
        self.s4 = nn.AvgPool2d(2, stride=2)
        self.flatten = nn.Flatten()
        self.f5 = nn.Linear(400, 120)
        self.f6 = nn.Linear(120, 84)
        self.f7 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.s2(self.act(self.c1(x)))
        x = self.s4(self.act(self.c3(x)))
        x = self.flatten(x)
        return self.f7(self.f6(self.f5(x)))


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, ntr, nva, nte = build_loaders(32)
    model = LeNetReLU().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    n_params = sum(p.numel() for p in model.parameters())
    sig_params = sum(p.numel() for p in LeNet().parameters())

    tl, vl, ta, va, secs = [], [], [], [], []
    best_acc, best_wts, best_epoch = 0.0, None, -1
    t0 = time.time()
    for epoch in range(20):
        ts = time.time()
        a, b = run_epoch(model, train_loader, device, loss_fn, optimizer)
        c, d = run_epoch(model, val_loader, device, loss_fn, None)
        tl.append(a); ta.append(b); vl.append(c); va.append(d)
        secs.append(time.time() - ts)
        if d > best_acc:
            best_acc, best_epoch = d, epoch
            best_wts = copy.deepcopy(model.state_dict())
        print(f"relu epoch {epoch}/19 train_loss={a:.4f} train_acc={b:.4f} "
              f"val_loss={c:.4f} val_acc={d:.4f} {secs[-1]:.1f}s", flush=True)

    total = time.time() - t0
    model.load_state_dict(best_wts)
    _, test_acc = run_epoch(model, test_loader, device, loss_fn, None)

    df = pd.DataFrame({"epoch": range(20), "train_loss_all": tl, "val_loss_all": vl,
                       "train_acc_all": ta, "val_acc_all": va})
    df.to_csv(os.path.join(BASE, "relu_train_log.csv"), index=False, encoding="utf-8-sig")
    save_curves(df, os.path.join(BASE, "exp3_relu_curves.png"))

    result = {
        "activation": "ReLU", "seed": seed, "epochs": 20, "batch_size": 32, "lr": 1e-3,
        "n_params": n_params, "sigmoid_n_params": sig_params,
        "best_epoch": best_epoch, "best_val_acc": best_acc, "test_acc": test_acc,
        "total_sec": total, "mean_epoch_sec": float(np.mean(secs)),
        "final_train_loss": tl[-1], "final_train_acc": ta[-1],
        "final_val_loss": vl[-1], "final_val_acc": va[-1],
    }
    with open(os.path.join(BASE, "relu_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
