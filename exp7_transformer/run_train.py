# -*- coding: utf-8 -*-
"""
实验七 训练启动器（不改动教师任何文件）

只做一件事：在导入 main 之前覆盖 config 里的超参，然后调用 main.run()。

用法：
    python run_train.py                       # batch=16, 3 epoch
    python run_train.py --batch-size 64       # 大显存卡（如 16GB）
    python run_train.py --chunk-size 16       # 减少损失分块数，降 CPU 开销
    python run_train.py --dry-run             # 只打印配置，不训练

为什么需要它：
    config.py 里 batch_size=32 在 2GB 显存的机器上会溢出到系统内存，
    单步耗时是不溢出版本的 5 倍；改成 16 才跑得动。改的是运行时数值，
    config.py 文件本身不动。

关于 --chunk-size：
    MultiGPULossCompute 默认按序列每 5 个位置切一块，逐块前向+反向。
    每切一块都要走一次线程调度，这部分开销与显卡快慢无关，属于 CPU 侧固定成本。
    在快卡上它可能成为瓶颈（GPU 算完了还在等 Python 调度）。
    把它调大（如 16、32）可显著减少块数。数学上完全等价，只影响分块粒度与显存占用。
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)                      # main.py 与 config.py 都用相对路径

import config                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--chunk-size", type=int, default=5, help="损失分块的序列长度，默认沿用教师的 5")
ap.add_argument("--layers", type=int, default=None, help="覆盖 config.n_layers")
ap.add_argument("--d-model", type=int, default=None, help="覆盖 config.d_model")
ap.add_argument("--d-ff", type=int, default=None, help="覆盖 config.d_ff")
ap.add_argument("--heads", type=int, default=None, help="覆盖 config.n_heads")
ap.add_argument("--train-json", default=None, help="覆盖训练集路径，如 ./data/json/train_120k.json")
ap.add_argument("--warmup", type=int, default=None,
                help="覆盖 Noam 预热步数（教师 10000）。总步数小时必须缩小，否则学习率全程爬坡")
ap.add_argument("--noam-factor", type=float, default=1.0,
                help="Noam 的 factor，配合 --warmup 控制峰值学习率")
ap.add_argument("--resume", default=None, metavar="PATH",
                help="从已有权重续训。给 auto 表示自动挑最新的 best_bleu_*.pth")
ap.add_argument("--resume-step", type=int, default=None,
                help="续训的起始全局步数。缺省时按 --done-epochs × 每轮 batch 数推算")
ap.add_argument("--done-epochs", type=int, default=0,
                help="续训前已经跑完的轮数，用于推算 --resume-step（默认 0）")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

config.batch_size = args.batch_size
if args.epochs is not None:
    config.epoch_num = args.epochs
if args.layers is not None:
    config.n_layers = args.layers
if args.d_model is not None:
    config.d_model = args.d_model
if args.d_ff is not None:
    config.d_ff = args.d_ff
if args.heads is not None:
    config.n_heads = args.heads
if args.train_json:
    config.train_data_path = args.train_json

if config.d_model % config.n_heads != 0:
    print("【错误】d_model=%d 不能被头数 %d 整除" % (config.d_model, config.n_heads))
    sys.exit(1)

import torch                        # noqa: E402
import main                         # noqa: E402

# 教师 main.py 的 train() 里用了 os.path.exists / os.remove，
# 但 os 只在 `if __name__ == "__main__":` 块内导入。
# 直接 import main 调用 run() 时，第 2 个 epoch 会 NameError。
# 从外部补一个同名全局量即可，不改他的源文件。
main.os = os

# 可选：加大损失分块粒度。教师默认 chunk_size=5，序列长 56 时要切 12 块，
# 每块都走一次 nn.parallel 的线程调度。在快卡上这部分 CPU 开销会盖过 GPU 计算，
# 调大后块数减少、总耗时下降，数学结果不变。
if args.chunk_size and args.chunk_size != 5:
    _Base = main.MultiGPULossCompute
    _chunk = args.chunk_size

    class _ChunkedLoss(_Base):
        def __init__(self, generator, criterion, devices, opt=None, chunk_size=_chunk):
            super(_ChunkedLoss, self).__init__(generator, criterion, devices, opt, chunk_size)

    main.MultiGPULossCompute = _ChunkedLoss

# ============ 续训支持 ============
# 教师 train() 里只 torch.save(model.state_dict())，没有存 Adam 的一阶/二阶矩。
# 因此续训能恢复“参数”，不能恢复“优化器状态”：续训最初几百步会有一次重新适应
# （动量从零重建），之后回到正常下降节奏。这是可接受的，但要心里有数。
_resume_path = None
_start_step = 0
if args.resume:
    import glob as _glob
    import json as _json
    _resume_path = args.resume
    if _resume_path == "auto":
        _cands = _glob.glob(os.path.join("run", "train", "exp*", "weights", "*.pth"))
        _best = [c for c in _cands if "best_bleu" in os.path.basename(c)]
        _cands = _best or _cands
        if not _cands:
            print("【错误】--resume auto 没找到任何 .pth 权重")
            sys.exit(1)
        _resume_path = max(_cands, key=os.path.getmtime)
    if not os.path.exists(_resume_path):
        print("【错误】续训权重不存在：%s" % _resume_path)
        sys.exit(1)

    if args.resume_step is not None:
        _start_step = args.resume_step
    else:
        if args.done_epochs <= 0:
            print("【错误】续训时必须给 --resume-step，或用 --done-epochs 指定已完成轮数")
            sys.exit(1)
        import math as _math
        with open(config.train_data_path, "r", encoding="utf-8") as _f:
            _n_train = len(_json.load(_f))
        _per_epoch = _math.ceil(_n_train / config.batch_size)
        _start_step = _per_epoch * args.done_epochs
        print("  推算起始步数   : %d 条 / batch %d = %d 步/轮 × %d 轮 = %d"
              % (_n_train, config.batch_size, _per_epoch, args.done_epochs, _start_step))

    # make_model 在 main 命名空间里是独立引用，patch 它即可让 run() 建好模型后立刻载入权重
    _orig_make_model = main.make_model

    def _make_model_resumed(*a, **kw):
        _m = _orig_make_model(*a, **kw)
        _m.load_state_dict(torch.load(_resume_path, map_location="cpu"))
        return _m

    main.make_model = _make_model_resumed

    if args.warmup is None:
        print("【警告】续训未指定 --warmup，将沿用教师默认 10000。"
              "若上次训练用的是别的值，学习率会跳变，请显式指定。")

# 可选：覆盖 Noam 学习率调度，并让续训的步数从断点继续。
# main.py 里是 `from model.train_utils import get_std_opt`，
# 所以必须改 main 命名空间里的那个名字，改 train_utils 无效。
if args.warmup is not None or _resume_path:
    from model.train_utils import NoamOpt      # noqa: E402
    _warmup = args.warmup if args.warmup is not None else 10000
    _factor = args.noam_factor

    def _std_opt(model):
        _opt = NoamOpt(model.src_embed[0].d_model, _factor, _warmup,
                       torch.optim.Adam(model.parameters(), lr=0,
                                        betas=(0.9, 0.98), eps=1e-9))
        _opt._step = _start_step          # ★ 关键：不从 0 重新爬坡
        return _opt

    main.get_std_opt = _std_opt

print("=" * 66)
print("实验七 训练启动器")
print("=" * 66)
print("  device        :", config.device)
print("  batch_size    :", config.batch_size)
print("  epoch         :", config.epoch_num)
print("  chunk_size    :", args.chunk_size, "(教师默认 5)")
print("  模型           : %d 层, d_model=%d, d_ff=%d, %d 头"
      % (config.n_layers, config.d_model, config.d_ff, config.n_heads))
print("  max_len / beam : %d / %d" % (config.max_len, config.beam_size))
if _resume_path:
    print("  续训权重       : %s" % _resume_path)
    print("  起始全局步数   : %d" % _start_step)
if args.warmup is not None or _resume_path:
    import math as _math2
    from model.train_utils import NoamOpt      # noqa: E402
    with open(config.train_data_path, "r", encoding="utf-8") as _f2:
        _n2 = len(__import__("json").load(_f2))
    _per2 = _math2.ceil(_n2 / config.batch_size)
    _end_step = _start_step + _per2 * config.epoch_num
    _probe = NoamOpt(config.d_model, _factor, _warmup,
                     torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))]))
    print("  学习率调度     : Noam factor=%.3f warmup=%d（教师 1.0 / 10000）"
          % (_factor, _warmup))
    print("  步数区间       : %d → %d（%d 步/轮 × %d 轮，本次新增 %d 步）"
          % (_start_step, _end_step, _per2, config.epoch_num, _end_step - _start_step))
    for _s in (_start_step + 1, _start_step + (_end_step - _start_step) // 2, _end_step):
        print("       @ step %6d -> %.3e" % (_s, _probe.rate(_s)))
for tag, p in (("train", config.train_data_path),
               ("dev  ", config.dev_data_path),
               ("test ", config.test_data_path)):
    print("  %s json     : %s  %s"
          % (tag, p, "存在" if os.path.exists(p) else "【缺失】"))
print("=" * 66)

if args.dry_run:
    print("dry-run：配置就绪，未开始训练。")
    sys.exit(0)

# 把本次生效的模型配置落盘。模型维度改过之后权重形状也变了，
# run_translate.py 必须按同样的维度重建模型才能 load_state_dict，
# 否则会报 size mismatch。
import json                         # noqa: E402
_manifest = {
    "n_layers": config.n_layers,
    "d_model": config.d_model,
    "d_ff": config.d_ff,
    "n_heads": config.n_heads,
    "dropout": config.dropout,
    "src_vocab_size": config.src_vocab_size,
    "tgt_vocab_size": config.tgt_vocab_size,
    "batch_size": config.batch_size,
    "epoch_num": config.epoch_num,
    "chunk_size": args.chunk_size,
    "max_len": config.max_len,
    "beam_size": config.beam_size,
    "resume_from": _resume_path,
    "start_step": _start_step,
    "warmup": args.warmup,
    "noam_factor": args.noam_factor,
}
os.makedirs("run", exist_ok=True)
with open(os.path.join("run", "last_model_config.json"), "w", encoding="utf-8") as f:
    json.dump(_manifest, f, ensure_ascii=False, indent=2)
print("模型配置已记录: run/last_model_config.json")

main.run()
