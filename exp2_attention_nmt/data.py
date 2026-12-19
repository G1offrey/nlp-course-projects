"""合成平行语料：把「数字串」翻译成「英文单词串」。

例如  input:  1 2 3
       output: one two three <eos>

这是 Luong 2015 注意力的最小可复现场景：源/目标等长且严格对齐，
训练后注意力矩阵应呈现清晰的对角线，可直接打印成热力图验证"对齐"确实学到了。
不依赖任何外部数据，CPU 秒级收敛。
"""

DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

PAD, EOS = "<pad>", "<eos>"


def build_vocab():
    src = {PAD: 0, "<unk>": 1}
    for d in DIGITS:
        src[d] = len(src)
    tgt = {PAD: 0, "<unk>": 1, EOS: 2}
    for w in WORDS:
        tgt[w] = len(tgt)
    return src, tgt


def generate(n, min_len=3, max_len=6, seed=42):
    """生成 n 对 (源 token 列表, 目标 token 列表)，目标末尾附 <eos>。"""
    import random
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        length = rng.randint(min_len, max_len)
        ds = [rng.choice(DIGITS) for _ in range(length)]
        ws = [WORDS[DIGITS.index(d)] for d in ds] + [EOS]
        pairs.append((ds, ws))
    return pairs


def encode(pairs, src_vocab, tgt_vocab):
    x = [[src_vocab[d] for d in src] for src, _ in pairs]
    y = [[tgt_vocab[w] for w in tgt] for _, tgt in pairs]
    return x, y
