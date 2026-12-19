# -*- coding: utf-8 -*-
"""
实验七 单句翻译演示（不修改教师任何文件）

用法：
    python run_translate.py                                  # 用 dev 集前 3 句做演示
    python run_translate.py --weights run/train/exp/weights/best_bleu_18.20.pth
    python run_translate.py "The economy is growing."

说明：
    translate.py 里读的权重路径写死在 config.test_model_path，
    指向一个仓库里不存在的 best_bleu_26.30.pth。
    本脚本在运行时把它覆盖成你实际训出的权重，config.py 文件本身不动。
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=None, help="指定 .pth 路径，缺省自动找最新的 best_bleu_*.pth")
ap.add_argument("--num", type=int, default=3, help="演示多少条 dev 样例")
ap.add_argument("sentence", nargs="*", help="直接给一句英文，留空则用 dev 样例")
args = ap.parse_args()

if args.weights:
    weights = args.weights
else:
    cands = glob.glob(os.path.join("run", "train", "exp*", "weights", "*.pth"))
    if not cands:
        print("没找到任何权重文件。请先完成训练，或用 --weights 指定路径。")
        sys.exit(1)
    weights = max(cands, key=os.path.getmtime)

if not os.path.exists(weights):
    print("权重不存在：%s" % weights)
    sys.exit(1)

print("=" * 66)
print("使用权重：", weights)
config.test_model_path = weights  # 运行时覆盖，不改 config.py

# 若训练时缩过模型维度，必须按同样的维度重建模型，否则 load_state_dict 会报
# size mismatch。run_train.py 会把生效的配置写到 run/last_model_config.json。
_manifest = os.path.join("run", "last_model_config.json")
if os.path.exists(_manifest):
    with open(_manifest, "r", encoding="utf-8") as f:
        _m = json.load(f)
    config.n_layers = _m.get("n_layers", config.n_layers)
    config.d_model = _m.get("d_model", config.d_model)
    config.d_ff = _m.get("d_ff", config.d_ff)
    config.n_heads = _m.get("n_heads", config.n_heads)
    config.tgt_vocab_size = _m.get("tgt_vocab_size", config.tgt_vocab_size)
    config.src_vocab_size = _m.get("src_vocab_size", config.src_vocab_size)
    print("模型配置   ： %d 层 / d_model=%d / d_ff=%d / %d 头（读自 %s）"
          % (_m.get("n_layers"), _m.get("d_model"), _m.get("d_ff"),
             _m.get("n_heads"), _manifest))
else:
    print("模型配置   ： 未找到 %s，按 config.py 默认值重建" % _manifest)

import torch  # noqa: E402
import translate  # noqa: E402

print("device  ：", config.device)
print("beam    ：", config.beam_size, "  max_len：", config.max_len)
print("=" * 66)

# 预热模型一次，避免每句都重建（one_sentence_translate 内部会建模型）
if args.sentence:
    sent = " ".join(args.sentence)
    print("\nEN :", sent)
    print("MT :", translate.one_sentence_translate(sent))
    sys.exit(0)

dev = json.load(open(os.path.join("data", "json", "dev.json"), encoding="utf-8"))
for en, zh in dev[: args.num]:
    print("\nEN :", en)
    print("MT :", translate.one_sentence_translate(en))
    print("REF:", zh)
print()
