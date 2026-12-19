# -*- coding: utf-8 -*-
"""
把 WMT18 中英语料整理成实验七所需的 data/json/{train,dev,test}.json

格式：[[英文, 中文], [英文, 中文], ...]

只有本文件是新增的，教师原有的任何文件都不改动。

用法：
    python build_json.py                    # 全量 NC v13（默认）
    python build_json.py --max-train 100000 # 只取前 10 万句对
    python build_json.py --max-src-words 50 # 更严格的长句过滤

输入（由 data/raw 下载并解压得到）：
    data/raw/extracted/training-parallel-nc-v13/news-commentary-v13.zh-en.en/.zh
    data/raw/extracted/dev/newsdev2017-enzh-src.en.sgm / -ref.zh.sgm
    data/raw/extracted/test/newstest2018-enzh-src.en.sgm / -ref.zh.sgm
"""

import argparse
import html
import json
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw", "extracted")
OUT = os.path.join(HERE, "data", "json")

NC_EN = os.path.join(RAW, "training-parallel-nc-v13", "news-commentary-v13.zh-en.en")
NC_ZH = os.path.join(RAW, "training-parallel-nc-v13", "news-commentary-v13.zh-en.zh")
DEV_EN = os.path.join(RAW, "dev", "newsdev2017-enzh-src.en.sgm")
DEV_ZH = os.path.join(RAW, "dev", "newsdev2017-enzh-ref.zh.sgm")
TST_EN = os.path.join(RAW, "test", "newstest2018-enzh-src.en.sgm")
TST_ZH = os.path.join(RAW, "test", "newstest2018-enzh-ref.zh.sgm")

RE_SEG = re.compile(r"<seg[^>]*>(.*?)</seg>", re.S)
RE_CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])")
RE_WS = re.compile(r"[ \t\u3000]+")


def read_plain(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.rstrip("\n").rstrip("\r") for ln in f]


def read_sgm(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    out = []
    for m in RE_SEG.finditer(txt):
        s = re.sub(r"<[^>]+>", "", m.group(1))
        out.append(html.unescape(s).strip())
    return out


def norm_en(s):
    return RE_WS.sub(" ", s).strip()


def norm_zh(s):
    # WMT 中文参考要求不分词；只清理 CJK 字符之间残留的空格（语料里的断词痕迹）
    s = RE_CJK_SPACE.sub("", s)
    return RE_WS.sub(" ", s).strip()


def pct(vals, q):
    if not vals:
        return 0
    vals = sorted(vals)
    k = min(len(vals) - 1, int(len(vals) * q))
    return vals[k]


def build_pairs(en_list, zh_list, tag):
    n = min(len(en_list), len(zh_list))
    if len(en_list) != len(zh_list):
        print("  [警告] %s 两侧行数不一致：en=%d zh=%d，按较小值截断"
              % (tag, len(en_list), len(zh_list)))
    return [(norm_en(en_list[i]), norm_zh(zh_list[i])) for i in range(n)]


def filter_pairs(pairs, max_src_words, max_tgt_chars, min_ratio, max_ratio):
    kept, dropped = [], {"空行": 0, "源过长": 0, "目标过长": 0, "长度比异常": 0}
    for en, zh in pairs:
        if not en or not zh:
            dropped["空行"] += 1
            continue
        w = len(en.split())
        c = len(zh)
        if w > max_src_words:
            dropped["源过长"] += 1
            continue
        if c > max_tgt_chars:
            dropped["目标过长"] += 1
            continue
        # 中文按字数、英文按词数，正常比例大致 1.2~2.5
        r = c / max(1, w)
        if r < min_ratio or r > max_ratio:
            dropped["长度比异常"] += 1
            continue
        kept.append([en, zh])
    return kept, dropped


def report(name, pairs, lines):
    if not pairs:
        lines.append("  %s: 空" % name)
        return
    ws = [len(e.split()) for e, _ in pairs]
    cs = [len(z) for _, z in pairs]
    lines.append("  %s: %d 句对 | 英文词数 中位 %d / P95 %d / 最大 %d"
                 % (name, len(pairs), statistics.median(ws), pct(ws, 0.95), max(ws)))
    lines.append("        | 中文字数 中位 %d / P95 %d / 最大 %d"
                 % (statistics.median(cs), pct(cs, 0.95), max(cs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=0, help="训练集最多保留多少句对，0 表示全量")
    ap.add_argument("--sample-seed", type=int, default=42,
                    help="--max-train 生效时按此种子随机采样，避免只取开头造成题材偏斜")
    ap.add_argument("--max-src-words", type=int, default=70)
    ap.add_argument("--max-tgt-chars", type=int, default=120)
    ap.add_argument("--min-ratio", type=float, default=0.5)
    ap.add_argument("--max-ratio", type=float, default=6.0)
    args = ap.parse_args()

    for p in (NC_EN, NC_ZH, DEV_EN, DEV_ZH, TST_EN, TST_ZH):
        if not os.path.exists(p):
            print("缺少输入文件: %s" % p)
            sys.exit(1)

    os.makedirs(OUT, exist_ok=True)
    lines = ["WMT18 zh-en 数据构建报告", "=" * 52]

    print("[1/3] 读取 NC v13 训练集 ...")
    train_raw = build_pairs(read_plain(NC_EN), read_plain(NC_ZH), "NC v13")
    train, drop = filter_pairs(train_raw, args.max_src_words, args.max_tgt_chars,
                               args.min_ratio, args.max_ratio)
    lines.append("训练集（NC v13）：原始 %d 对 -> 过滤后 %d 对" % (len(train_raw), len(train)))
    lines.append("  丢弃明细：" + "，".join("%s %d" % (k, v) for k, v in drop.items()))
    if args.max_train and len(train) > args.max_train:
        rnd = random.Random(args.sample_seed)
        train = rnd.sample(train, args.max_train)
        lines.append("  按 --max-train 随机采样 %d 对（seed=%d，避免只取开头造成题材偏斜）"
                     % (len(train), args.sample_seed))

    print("[2/3] 读取 dev (newsdev2017) ...")
    dev_raw = build_pairs(read_sgm(DEV_EN), read_sgm(DEV_ZH), "newsdev2017")
    dev, ddrop = filter_pairs(dev_raw, 10 ** 9, 10 ** 9, 0.0, 10 ** 9)  # dev 不过滤长度
    lines.append("开发集（newsdev2017）：%d 对（不做过长过滤）" % len(dev))

    print("[3/3] 读取 test (newstest2018) ...")
    tst_raw = build_pairs(read_sgm(TST_EN), read_sgm(TST_ZH), "newstest2018")
    tst, tdrop = filter_pairs(tst_raw, 10 ** 9, 10 ** 9, 0.0, 10 ** 9)
    lines.append("测试集（newstest2018）：%d 对（不做过长过滤）" % len(tst))

    for name, pairs in (("train", train), ("dev", dev), ("test", tst)):
        path = os.path.join(OUT, name + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(pairs, f, ensure_ascii=False)
        print("  写出 %s  (%d 对, %.1f MB)"
              % (path, len(pairs), os.path.getsize(path) / 2 ** 20))

    lines.append("")
    lines.append("句长分布：")
    report("train", train, lines)
    report("dev", dev, lines)
    report("test", tst, lines)
    lines.append("")
    lines.append("样例（前 2 条）：")
    for en, zh in train[:2]:
        lines.append("  EN: " + en)
        lines.append("  ZH: " + zh)

    rpt = os.path.join(OUT, "_build_report.txt")
    with open(rpt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
