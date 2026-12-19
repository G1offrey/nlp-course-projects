"""实验二增强版：修正 teacher forcing 错位，并提供 beam search 与位置编码开关。

与 train.py 的差异（可用参数逐项关闭，便于对照归因）：
    1. --fix-offset   解码器起始输入改为 <pad>（等价 <sos>），消除 step0 与 step1 输入相同导致的复制错误
    2. --beam N       beam search 解码（默认 1 = 贪心，与原实现一致）
    3. --pos-enc      编码器词向量叠加正弦位置编码

用法：
    python train_v2.py                        # 仅修正错位，其余同基线
    python train_v2.py --no-fix-offset        # 回到基线行为，作对照
    python train_v2.py --beam 5               # 修正 + beam search
    python train_v2.py --pos-enc --beam 5     # 再叠加位置编码
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.optim as optim

from data import build_vocab, generate, PAD, EOS
from model import Encoder, LuongAttnDecoder


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--n-train", type=int, default=300)
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--emb-dim", type=int, default=16)
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--beam", type=int, default=1, help="1 = 贪心解码")
    p.add_argument("--fix-offset", dest="fix_offset", action="store_true", default=True)
    p.add_argument("--no-fix-offset", dest="fix_offset", action="store_false")
    p.add_argument("--pos-enc", action="store_true")
    return p.parse_args(argv)


def sinusoidal_pos(max_len, dim):
    """标准正弦位置编码，(max_len, dim)。"""
    pe = torch.zeros(max_len, dim)
    pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].size(1)])
    return pe


class EncoderPos(Encoder):
    """在词向量上叠加正弦位置编码的编码器，其余与 Encoder 完全一致。"""

    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers=1):
        super().__init__(vocab_size, emb_dim, hidden_dim, num_layers)
        self.register_buffer("pe", sinusoidal_pos(64, emb_dim), persistent=False)

    def forward(self, src, src_len):
        emb = self.emb(src) + self.pe[: src.size(1)].unsqueeze(0)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_len.cpu(), batch_first=True, enforce_sorted=False
        )
        out, (h, c) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        h = torch.cat([h[0::2], h[1::2]], dim=2)
        c = torch.cat([c[0::2], c[1::2]], dim=2)
        return out, (h, c)


def make_batch(pairs, src_v, tgt_v):
    x = [[src_v[d] for d in ds] for ds, _ in pairs]
    y = [[tgt_v[w] for w in ws] for _, ws in pairs]
    xl = torch.tensor([len(s) for s in x], dtype=torch.long)
    yl = torch.tensor([len(s) for s in y], dtype=torch.long)
    xs = torch.zeros(len(x), xl.max().item(), dtype=torch.long)
    ys = torch.zeros(len(y), yl.max().item(), dtype=torch.long)
    for i, (a, b) in enumerate(zip(x, y)):
        xs[i, : len(a)] = torch.tensor(a)
        ys[i, : len(b)] = torch.tensor(b)
    return xs, ys, xl, yl


def fit(args, verbose=True):
    torch.manual_seed(args.seed)
    src_v, tgt_v = build_vocab()
    pairs = generate(args.n_train, seed=args.seed)
    xs, ys, xl, yl = make_batch(pairs, src_v, tgt_v)
    enc_mask = (xs != src_v[PAD]).long()

    EncCls = EncoderPos if args.pos_enc else Encoder
    encoder = EncCls(len(src_v), args.emb_dim, args.hidden_dim)
    decoder = LuongAttnDecoder(len(tgt_v), args.emb_dim, args.hidden_dim)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = optim.Adam(params, lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_v[PAD])

    hist = {"epoch": [], "loss": []}
    for ep in range(1, args.epochs + 1):
        enc_out, enc_h = encoder(xs, xl)
        # 关键修正：起始输入用 <pad> 作 <sos>，与 translate() 的解码起点一致
        # 原实现用 trg[:,0]，会让 step0 与 step1 的输入同为一个 token，模型只能重复它
        y_prev = torch.zeros(xs.size(0), dtype=torch.long) if args.fix_offset else ys[:, 0]

        outputs = []
        hidden, context = enc_h, torch.zeros(xs.size(0), decoder.enc_dim)
        for t in range(ys.size(1)):
            logits, hidden, context, _ = decoder.forward_step(
                y_prev, hidden, context, enc_out, enc_mask
            )
            outputs.append(logits.squeeze(1))
            y_prev = ys[:, t]                      # teacher forcing：下一步喂当前步金标签
        logits = torch.stack(outputs, dim=1)       # (b, T, V)

        loss = criterion(logits.reshape(-1, len(tgt_v)), ys.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

        hist["epoch"].append(ep)
        hist["loss"].append(loss.item())
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"epoch {ep:3d}  loss {loss.item():.4f}")

    return {"encoder": encoder, "decoder": decoder, "src_v": src_v, "tgt_v": tgt_v, "hist": hist}


@torch.no_grad()
def translate(encoder, decoder, src_ids, src_v, tgt_v, beam=1, max_len=12):
    """贪心或 beam search 解码，返回 (token id 列表, 每步注意力)。"""
    encoder.eval()
    decoder.eval()
    enc_out, enc_h = encoder(src_ids.unsqueeze(0), torch.tensor([src_ids.size(0)]))
    enc_mask = (src_ids.unsqueeze(0) != src_v[PAD]).long()

    if beam <= 1:
        hidden, context = enc_h, torch.zeros(1, decoder.enc_dim)
        y_prev = torch.tensor([tgt_v[PAD]])
        out_ids, attns = [], []
        for _ in range(max_len):
            logits, hidden, context, attn = decoder.forward_step(
                y_prev, hidden, context, enc_out, enc_mask
            )
            nxt = logits.argmax(dim=2).item()
            attns.append(attn.squeeze(0).tolist())
            if nxt == tgt_v[EOS]:
                break
            out_ids.append(nxt)
            y_prev = torch.tensor([nxt])
        return out_ids, attns

    # beam search：beams 保存 (已生成序列, 累计对数概率)，hidden 只保留当前 beam 数的副本
    B = beam
    beams = [([], 0.0)]
    finished = []
    y_prev = torch.tensor([tgt_v[PAD]])
    hidden = (enc_h[0].contiguous(), enc_h[1].contiguous())
    context = torch.zeros(1, decoder.enc_dim)

    for _ in range(max_len):
        cur = len(beams)
        logits, hidden, context, _ = decoder.forward_step(
            y_prev, hidden, context,
            enc_out.expand(cur, -1, -1), enc_mask.expand(cur, -1),
        )
        logp = torch.log_softmax(logits.squeeze(1), dim=1)

        cand = []                      # (累计分数, 序列, 来自第几条 beam)
        for i in range(cur):
            topv, topi = logp[i].topk(B)
            for v, idx in zip(topv.tolist(), topi.tolist()):
                cand.append((beams[i][1] + v, beams[i][0] + [idx], i))
        cand.sort(key=lambda x: -x[0])

        new_beams, parents = [], []
        for score, seq, parent in cand:
            if seq[-1] == tgt_v[EOS]:
                finished.append((seq[:-1], score))
            else:
                new_beams.append((seq, score))
                parents.append(parent)
            if len(new_beams) >= B:
                break
        if not new_beams:
            break

        # 按父 beam 索引重排 hidden/context，供下一步使用
        pt = torch.tensor(parents, dtype=torch.long)
        hidden = (hidden[0][:, pt].contiguous(), hidden[1][:, pt].contiguous())
        context = context[pt]
        y_prev = torch.tensor([seq[-1] for seq, _ in new_beams])
        beams = new_beams

    pool = finished + list(beams)
    # 长度归一化后取最优，避免累计分数偏向长序列
    best_seq = max(pool, key=lambda x: x[1] / max(len(x[0]), 1))[0]
    return best_seq, []


def evaluate(encoder, decoder, pairs, src_v, tgt_v, beam=1):
    inv_tgt = {v: k for k, v in tgt_v.items()}
    ok = 0
    for ds, ws in pairs:
        out_ids, _ = translate(encoder, decoder, torch.tensor([src_v[d] for d in ds]), src_v, tgt_v, beam)
        ok += int([inv_tgt[i] for i in out_ids] == ws[:-1])
    return ok / len(pairs)


def main():
    args = parse_args()
    out = fit(args)
    eval_set = generate(args.n_eval, seed=args.seed + 2024)
    acc = evaluate(out["encoder"], out["decoder"], eval_set, out["src_v"], out["tgt_v"], args.beam)
    tag = f"fix_offset={args.fix_offset} beam={args.beam} pos_enc={args.pos_enc}"
    print(f"\n[{tag}]")
    print(f"整句准确率（{args.n_eval} 条留出）: {acc:.4f}")


if __name__ == "__main__":
    main()
