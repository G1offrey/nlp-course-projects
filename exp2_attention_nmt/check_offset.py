"""验证 teacher forcing 的输入—目标错位：只打印对应关系，不训练。"""

import torch

from data import build_vocab, generate

src_v, tgt_v = build_vocab()
inv = {v: k for k, v in tgt_v.items()}
pairs = generate(1, seed=1)
ds, ws = pairs[0]
y = [tgt_v[w] for w in ws]
ys = torch.tensor([y])
print("目标序列:", [inv[i] for i in y])
print()
print("当前实现（train.py 第 87 行 y_prev = trg[:, 0]）：")
y_prev = ys[:, 0]
for t in range(ys.size(1)):
    print(f"  step {t}: 输入={inv[y_prev[0].item()]:<8} 目标={inv[ys[0, t].item()]}")
    y_prev = ys[:, t]

print()
print("修正实现（y_prev 初始为 PAD，等价于 <sos>）：")
y_prev = torch.zeros(1, dtype=torch.long)
for t in range(ys.size(1)):
    print(f"  step {t}: 输入={inv[y_prev[0].item()]:<8} 目标={inv[ys[0, t].item()]}")
    y_prev = ys[:, t]
