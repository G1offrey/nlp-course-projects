"""合成训练数据：消息 / 人名 / 地点 三类实体的序列标注样本。

不依赖任何外部数据集，便于在无网络、无 GPU 的机器上直接运行。
每行 = 一个 token + 一个 BIO 标签，用空行分隔句子。
BIO 标签：B-X 实体开头，I-X 实体内部，O 非实体。
"""

import random

TOKENS = {
    "PER": ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
            "Charlotte", "Benjamin", "Alexander", "Katherine"],
    "LOC": ["Beijing", "Shanghai", "Paris", "London", "Tokyo", "Rome", "Cairo"],
    "ORG": ["Google", "Microsoft", "Apple", "Sony", "Toshiba", "Infosys"],
    "V": ["met", "visited", "joined", "left", "called", "saw"],
    "O": ["today", "yesterday", "recently", "again", "there", "here"],
}

# 每个模板是 (token 列表, 对应实体类型列表)，None 表示非实体
TEMPLATES = [
    (["PER", "V", "PER"], ["PER", None, "PER"]),
    (["PER", "V", "LOC"], ["PER", None, "LOC"]),
    (["PER", "V", "ORG"], ["PER", None, "ORG"]),
    (["PER", "V", "PER", "O"], ["PER", None, "PER", None]),
    (["PER", "V", "LOC", "O"], ["PER", None, "LOC", None]),
]


def make_sentence(rng):
    slots, types = rng.choice(TEMPLATES)
    words, tags = [], []
    for slot, typ in zip(slots, types):
        if typ is None:
            words.append(rng.choice(TOKENS[slot]))
            tags.append("O")
        else:
            word = rng.choice(TOKENS[typ])
            words.append(word)
            tags.append("B-" + typ)
            # 人名/地名按概率拆成 2 段或 3 段，制造 I- 标签（含 I->I 的续接）
            if typ in ("PER", "LOC"):
                r = rng.random()
                if r < 0.30 and len(word) >= 5:
                    cut = rng.randint(2, len(word) - 2)
                    words[-1] = word[:cut]
                    words.append(word[cut:])
                    tags.append("I-" + typ)
                elif r < 0.45 and len(word) >= 6:
                    a = len(word) // 3
                    words[-1] = word[:a]
                    words.append(word[a:2 * a])
                    words.append(word[2 * a:])
                    tags += ["I-" + typ, "I-" + typ]
    return words, tags


def generate(n, seed=42):
    """生成 n 条 (words, tags) 样本，返回列表。"""
    rng = random.Random(seed)
    data = [make_sentence(rng) for _ in range(n)]
    return data


def build_vocab(data):
    """从数据构建词表与标签表。"""
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    tag2idx = {"<START>": 0, "<STOP>": 1, "O": 2}
    for words, tags in data:
        for w in words:
            if w not in word2idx:
                word2idx[w] = len(word2idx)
        for t in tags:
            if t not in tag2idx:
                tag2idx[t] = len(tag2idx)
    return word2idx, tag2idx


def encode(words, tags, word2idx, tag2idx):
    return (
        [word2idx.get(w, word2idx["<UNK>"]) for w in words],
        [tag2idx[t] for t in tags],
    )
