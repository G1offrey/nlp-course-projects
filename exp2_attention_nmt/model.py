"""注意力 seq2seq：对应 Luong et al., EMNLP 2015（DOI 10.18653/v1/D15-1166）。

论文提出多种注意力评分函数，本实现聚焦两个最具代表、也最简单的部件：

  1. global-general attention（论文中的 "general" 打分，实验中综合最好）：
         score(h_t, h_s) = h_t^T · W_a · h_s
     即用一个可学习的线性层把源隐藏态投影后再与目标隐藏态点积。

  2. input-feeding（论文核心贡献之一）：
     把上一步的注意力上下文拼进当前解码输入，让模型知道"上一步看了哪里"。

维度约定（H = hidden_dim）：
    编码器双向 LSTM，每方向 H，输出 enc_out 维度 = 2H，初始 hidden 维度 = 2H；
    解码器 LSTM 隐层维度 = 2H（与编码器拼接维一致，可直接继承初始状态）；
    context 维度 = enc_out 维度 = 2H；解码器输入 = emb_dim + 2H。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """双向 LSTM 编码器：把源序列编码成隐藏态序列。"""

    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            emb_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True,
        )

    def forward(self, src, src_len):
        emb = self.emb(src)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_len.cpu(), batch_first=True, enforce_sorted=False
        )
        out, (h, c) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        # h/c 形状 (num_layers*2, batch, H)：正向与反向交错存放，拼接后为 2H
        h = torch.cat([h[0::2], h[1::2]], dim=2)
        c = torch.cat([c[0::2], c[1::2]], dim=2)
        return out, (h, c)


class LuongAttnDecoder(nn.Module):
    """带 general 注意力与 input-feeding 的单向 LSTM 解码器。"""

    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.enc_dim = 2 * hidden_dim  # 编码器拼接维度 = 解码器隐层维度
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            emb_dim + self.enc_dim, self.enc_dim, num_layers, batch_first=True
        )
        self.W_a = nn.Linear(self.enc_dim, self.enc_dim, bias=False)  # general 打分投影
        self.concat = nn.Linear(2 * self.enc_dim, self.enc_dim)       # [h_t; context]
        self.out = nn.Linear(self.enc_dim, vocab_size)

    def forward_step(self, y_prev, prev_hidden, prev_context, enc_out, enc_mask):
        # y_prev: (b,) 的 token id；prev_context: (b, enc_dim)
        emb = self.emb(y_prev).unsqueeze(1)                       # (b, 1, emb_dim)
        dec_input = torch.cat([emb, prev_context.unsqueeze(1)], dim=2)
        out, hidden = self.lstm(dec_input, prev_hidden)           # out: (b, 1, enc_dim)

        # general attention: score = (W_a · enc_out) · h_t
        proj = self.W_a(enc_out)                                  # (b, src_len, enc_dim)
        scores = torch.bmm(proj, out.transpose(1, 2)).squeeze(2)  # (b, src_len)
        scores = scores.masked_fill(enc_mask == 0, -1e9)
        attn = F.softmax(scores, dim=1)                           # (b, src_len)
        context = torch.bmm(attn.unsqueeze(1), enc_out)           # (b, 1, enc_dim)

        combined = torch.cat([out, context], dim=2)               # (b, 1, 2*enc_dim)
        h_tilde = torch.tanh(self.concat(combined))
        logits = self.out(h_tilde)                                # (b, 1, vocab_size)
        return logits, hidden, context.squeeze(1), attn

    def forward(self, trg, enc_out, enc_mask, enc_hidden, teacher_forcing=1.0):
        bsz, tgt_len = trg.size()
        vocab_size = self.out.out_features
        hidden = enc_hidden
        context = torch.zeros(bsz, self.enc_dim, device=trg.device)
        outputs = torch.zeros(bsz, tgt_len, vocab_size, device=trg.device)
        attns = torch.zeros(bsz, tgt_len, enc_out.size(1), device=trg.device)

        y_prev = trg[:, 0]  # 用 <pad> 作起始符（简化，等价于 <sos>）
        for t in range(tgt_len):
            logits, hidden, context, attn = self.forward_step(
                y_prev, hidden, context, enc_out, enc_mask
            )
            outputs[:, t, :] = logits.squeeze(1)
            attns[:, t, :] = attn
            top = logits.argmax(dim=2).squeeze(1)
            y_prev = trg[:, t] if torch.rand(1).item() < teacher_forcing else top
        return outputs, attns
