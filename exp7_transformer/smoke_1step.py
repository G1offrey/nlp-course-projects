# -*- coding: utf-8 -*-
"""
端到端冒烟 + 稳态测速。

用法：
    python smoke_1step.py 16              # 跑 1 步，验证链路正确（看每 token 损失）
    python smoke_1step.py 16 --bench 12   # 跑 12 步，测稳态速度（首步含预热，不计入）

判据：
    每 token 损失 = loss ÷ ntokens，未训练模型应 ≈ ln(32000) = 10.373
    实测 10.39~10.42 属正常（初始化时 logits 并非严格均匀）
"""

import argparse
import os
import statistics
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import config                                        # noqa: E402
from tools.data_loader import MTDataset              # noqa: E402
from model.tf_model import make_model                # noqa: E402
from model.train_utils import MultiGPULossCompute, get_std_opt   # noqa: E402
from tools.tokenizer_utils import english_tokenizer_load, chinese_tokenizer_load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("batch", nargs="?", type=int, default=16, help="批大小，默认 16")
ap.add_argument("--bench", type=int, default=0, help="跑 N 步测稳态速度；0 表示只跑 1 步验证")
ap.add_argument("--chunk-size", type=int, default=5, help="损失分块粒度，教师默认 5")
ap.add_argument("--layers", type=int, default=None, help="覆盖 config.n_layers")
ap.add_argument("--d-model", type=int, default=None, help="覆盖 config.d_model")
ap.add_argument("--d-ff", type=int, default=None, help="覆盖 config.d_ff")
ap.add_argument("--heads", type=int, default=None, help="覆盖 config.n_heads")
args = ap.parse_args()
BS = args.batch

# 模型配置在调用 make_model 前覆盖，config.py 文件本身不动
if args.layers is not None:
    config.n_layers = args.layers
if args.d_model is not None:
    config.d_model = args.d_model
if args.d_ff is not None:
    config.d_ff = args.d_ff
if args.heads is not None:
    config.n_heads = args.heads

print("=" * 70)
print("device = %s | batch_size = %d | 模式 = %s"
      % (config.device, BS, ("测速 %d 步" % args.bench) if args.bench else "单步验证"))
print("模型   : %d 层, d_model=%d, d_ff=%d, %d 头"
      % (config.n_layers, config.d_model, config.d_ff, config.n_heads))

free, total = torch.cuda.mem_get_info()
print("VRAM   : free %.0f MiB / total %.0f MiB" % (free / 2 ** 20, total / 2 ** 20))
if free / 2 ** 20 < 1500:
    print("  [警告] 可用显存偏低，可能有程序占着 GPU。训练会溢出到系统内存，速度可能慢 3~5 倍。")

print("\n[1] 加载训练集 ...")
ds = MTDataset(config.train_data_path)
print("    样本数:", len(ds))
print("    PAD/BOS/EOS =", ds.PAD, ds.BOS, ds.EOS)

from torch.utils.data import DataLoader   # noqa: E402
dl = DataLoader(ds, shuffle=True, batch_size=BS, collate_fn=ds.collate_fn)
batch = next(iter(dl))
print("\n[2] 一个真实批次")
print("    src      :", tuple(batch.src.shape))
print("    trg      :", tuple(batch.trg.shape))
print("    trg_mask :", tuple(batch.trg_mask.shape), " (必须是三维)")
print("    ntokens  :", int(batch.ntokens))

sp_en = english_tokenizer_load()
print("\n[3] 第一条样本")
print("    EN 切分 :", sp_en.encode_as_pieces(batch.src_text[0])[:12], "...")
print("    子词数  :", len(sp_en.EncodeAsIds(batch.src_text[0])))
print("    id 越界检查: src max=%d (词表 32000)" % int(batch.src.max()))

print("\n[4] 构建模型 ...")
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

model = make_model(config.src_vocab_size, config.tgt_vocab_size, config.n_layers,
                   config.d_model, config.d_ff, config.n_heads, config.dropout)
model_par = torch.nn.DataParallel(model)
criterion = torch.nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
optimizer = get_std_opt(model)
loss_compute = MultiGPULossCompute(model.generator, criterion, config.device_id, optimizer,
                                   chunk_size=args.chunk_size)

n_steps = args.bench if args.bench > 0 else 1
times = []
first_loss = None

try:
    for i in range(n_steps):
        optimizer.optimizer.zero_grad()
        t0 = time.time()
        out = model_par(batch.src, batch.trg, batch.src_mask, batch.trg_mask)
        loss = loss_compute(out, batch.trg_y, batch.ntokens)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        if first_loss is None:
            first_loss = float(loss)
        print("    step %2d: %.2f s   loss=%.1f" % (i + 1, times[-1], float(loss)))
except RuntimeError as e:
    msg = str(e).split("\n")[0][:150]
    kind = "显存不足" if "out of memory" in str(e).lower() else "运行时报错"
    print("    [失败:%s] %s" % (kind, msg))
    traceback.print_exc()
    sys.exit(1)

peak = torch.cuda.max_memory_allocated() / 2 ** 20
per_tok = first_loss / max(1, int(batch.ntokens))

print("\n[5] 结果")
print("    每 token 损失 : %.3f    (理论值 ln(32000)=10.373)" % per_tok)
print("    首个学习率    : %.6g" % optimizer.rate())
print("    峰值显存      : %.0f MiB" % peak)

if args.bench > 1:
    steady = times[1:]                    # 丢掉首步（含 CUDA 预热）
    med = statistics.median(steady)
    print("    稳态单步      : 中位 %.2f s   最快 %.2f   最慢 %.2f"
          % (med, min(steady), max(steady)))
    steps = len(ds) / BS
    print("    %d 句 / batch %d = %.0f 步/epoch" % (len(ds), BS, steps))
    print("    3 epoch ≈ %.1f 小时（按稳态中位值外推）" % (steps * 3 * med / 3600))
else:
    print("    单步耗时      : %.2f s（含预热，偏悲观；用 --bench 12 测真实速度）" % times[0])

print("=" * 70)
