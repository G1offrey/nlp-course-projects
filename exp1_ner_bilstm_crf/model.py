"""BiLSTM-CRF 模型：对应 Lample et al., NAACL 2016。

论文做法（完整版）：字符级 LSTM 学拼写特征 + 词级双向 LSTM + CRF 解码。
本实现聚焦论文最关键的两个部件：词级 BiLSTM（逐位置打分）与 CRF（整句约束解码）。

为什么需要 CRF？
    BiLSTM 逐个位置独立打分，可能出现 "B-PER 后面直接接 I-LOC" 这类非法转移。
    CRF 用一张转移矩阵学习标签之间的合法顺序，用 Viterbi 在整句层面选最优路径。

实现说明：
    为处理 batch 内句子不等长，用 mask 标记有效位置。CRF 的打分只在有效位置上累加，
    PAD 位置不参与转移与发射，保证 loss = logZ - gold_score 始终 >= 0。
"""

import torch
import torch.nn as nn


class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag2idx, emb_dim=32, hidden_dim=64):
        super().__init__()
        self.tag2idx = tag2idx
        self.idx2tag = {v: k for k, v in tag2idx.items()}
        self.n_tags = len(tag2idx)
        self.START = tag2idx["<START>"]
        self.STOP = tag2idx["<STOP>"]

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            emb_dim, hidden_dim // 2, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.hidden2tag = nn.Linear(hidden_dim, self.n_tags)

        # trans[from, to] = 从标签 from 转到标签 to 的得分
        self.trans = nn.Parameter(torch.randn(self.n_tags, self.n_tags) * 0.1)
        with torch.no_grad():
            self.trans[:, self.START] = -1e4   # 没有任何标签能转到 START
            self.trans[self.STOP, :] = -1e4    # STOP 之后不再转移

    def _emissions(self, x):
        return self.hidden2tag(self.lstm(self.emb(x))[0])  # (b, L, n_tags)

    def _forward_alg(self, feats, mask):
        """前向算法：整句所有标签路径的 log-sum-exp 得分 logZ。"""
        bsz, seq_len, n = feats.shape
        alpha = torch.full((bsz, n), -1e4, device=feats.device)
        alpha[:, self.START] = 0.0
        for t in range(seq_len):
            # (b, n_from, n_to) -> (b, n_to)
            scores = torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0), dim=1)
            new_alpha = scores + feats[:, t, :]
            m = mask[:, t].unsqueeze(1).bool()
            alpha = torch.where(m, new_alpha, alpha)
        return torch.logsumexp(alpha + self.trans[:, self.STOP].unsqueeze(0), dim=1)

    def _score_sentence(self, feats, tags, mask):
        """金标签路径的得分。"""
        bsz, seq_len, _ = feats.shape
        score = self.trans[self.START, tags[:, 0]].clone()
        for t in range(seq_len - 1):
            # 只在 t 与 t+1 都有效时计转移；发射分在有效位置累加
            valid = mask[:, t].bool() & mask[:, t + 1].bool()
            emit = feats[:, t, :].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)
            tr = self.trans[tags[:, t], tags[:, t + 1]]
            score = score + torch.where(valid, emit + tr, torch.zeros_like(score))
        # 补最后一个有效位置的发射分 + 到 STOP 的转移
        last = mask.sum(dim=1) - 1
        last_tag = tags.gather(1, last.unsqueeze(1)).squeeze(1)
        last_emit = feats.gather(1, last.unsqueeze(1).unsqueeze(2).expand(bsz, 1, self.n_tags))
        last_emit = last_emit.squeeze(1).gather(1, last_tag.unsqueeze(1)).squeeze(1)
        score = score + last_emit + self.trans[last_tag, self.STOP]
        return score

    def neg_log_likelihood(self, x, tags, mask):
        feats = self._emissions(x)
        return (self._forward_alg(feats, mask) - self._score_sentence(feats, tags, mask)).mean()

    def _viterbi_decode(self, feats, valid_len):
        """Viterbi：为单条句子求最优标签路径。"""
        seq_len, n = feats.shape
        back = torch.zeros(seq_len, n, dtype=torch.long, device=feats.device)
        dp = torch.full((n,), -1e4, device=feats.device)
        dp[self.START] = 0.0
        for t in range(valid_len):
            best, argmax = (dp.unsqueeze(1) + self.trans).max(dim=0)
            back[t] = argmax
            dp = best + feats[t]
        best_tag = (dp + self.trans[:, self.STOP]).argmax().item()
        path = [best_tag]
        for t in range(valid_len - 1, 0, -1):
            path.append(back[t, path[-1]].item())
        path.reverse()
        return path

    def forward(self, x, lengths=None):
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)
        feats = self._emissions(x)
        return [self._viterbi_decode(feats[i], lengths[i].item()) for i in range(x.shape[0])]
