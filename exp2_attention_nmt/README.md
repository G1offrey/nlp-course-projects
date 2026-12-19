# 实验二：带全局注意力的神经机器翻译

**对应论文**：Thang Luong, Hieu Pham, Christopher D. Manning. *Effective Approaches to Attention-based Neural Machine Translation*, EMNLP 2015.
DOI `10.18653/v1/D15-1166` ｜ ACL Anthology https://aclanthology.org/D15-1166/ ｜ CCF B
获 **ACL 2025 Test of Time Award**（十年验证）。
**官方代码**：https://github.com/harvardnlp/seq2seq-attn （MIT）

## 先跑哪个（重要）

| 脚本 | 用途 | 整句准确率 |
|---|---|---|
| **`train_v2.py`** | **推荐入口**，修正输入错位 + 位置编码 | **0.994** |
| `train.py` | 原始版本，保留作对照 | 0.912 |
| `diag.py` | 诊断：按句长/重复/错误位置拆错误率 | 复用 `train.py` 的 `fit()` |
| `make_figures_v2.py` | 生成报告用图（含位置编码对照图） | 4 张 PNG |
| `check_offset.py` | 打印 teacher forcing 的输入—目标对应关系 | 不训练 |

## 原始实现有一个真实缺陷（已定位并修正）

`train.py` 第 87 行：

```python
y_prev = trg[:, 0]      # 原实现：解码器起始输入用第一个目标词
for t in range(tgt_len):
    ...
    y_prev = trg[:, t]  # teacher forcing：下一步喂当前步金标签
```

展开后每一步的输入与目标是：

| step | 输入 | 目标 |
|---|---|---|
| 0 | `nine` | `nine` ← 输入即答案，标签泄漏 |
| 1 | `nine` | `one` ← 与 step0 输入相同，目标却不同 |
| 2 | `one` | `four` |

step0 与 step1 的输入完全一样，解码器隐状态也几乎一样，模型无从区分，只能把 step0 的输出再抄一遍。
后果就是**第 2 位系统性复制第 1 位**。诊断实测：500 条留出样本中 19 条出错，14 条错在第 2 位。

修正：起始输入改为 `<pad>`（充当 `<sos>`），使每一步输入都比目标慢一格。

```python
y_prev = torch.zeros(xs.size(0), dtype=torch.long)   # train_v2.py
```

## 怎么跑（PowerShell）

```powershell
# 推荐：修正错位 + 位置编码，约 12 秒
& "D:\anaconda\envs\d2l\python.exe" "D:\日常文件\论文\课程报告代码\exp2_attention_nmt\train_v2.py" --pos-enc

# 逐项消融（用于归因）
& "...\train_v2.py" --no-fix-offset      # 回到原行为，0.912
& "...\train_v2.py"                      # 仅修错位，0.940
& "...\train_v2.py" --pos-enc            # 修错位 + 位置编码，0.994
& "...\train_v2.py" --pos-enc --beam 5   # 再叠 beam search，0.994

# 生成报告用图
& "D:\anaconda\envs\d2l\python.exe" "D:\日常文件\论文\课程报告代码\exp2_attention_nmt\make_figures_v2.py"
```

常用参数：`--epochs 120 --n-train 300 --n-eval 500 --hidden-dim 32 --lr 0.01 --beam 1 --pos-enc`。

## 本实现做了什么

1. **global-general attention**：`score(h_t, h_s) = h_tᵀ W_a h_s`，线性层投影源隐藏态后与目标隐藏态点积。
2. **input-feeding**：把上一步的 context 拼进当前解码输入。
3. **正弦位置编码**（`--pos-enc`）：叠加在编码器词向量上。
4. **beam search**（`--beam N`）：长度归一化的候选重排。

## 实测结果（seed=42，500 条留出样本）

| 配置 | 整句准确率 | 相对基线的错误率变化 |
|---|---|---|
| 原实现（`--no-fix-offset`） | 0.912 | — |
| 修正输入错位 | 0.940 | 错误率 8.8% → 6.0%（降 32%） |
| 修正 + 位置编码 | **0.994** | 错误率 8.8% → 0.6%（降 93%） |
| 修正 + 位置编码 + beam=5 | 0.994 | 无额外收益 |
| 仅 beam=5（无位置编码） | 0.942 | 仅 +0.2 个百分点 |

**归因结论**：位置编码贡献最大（+5.4 个百分点），修正错位次之（+2.8），beam search 几乎无效。
beam 无效的原因是这个任务本身是逐位确定性映射，贪心解已是搜索空间里的最优路径，搜索宽度不解决问题。

## 报告里可讲的观察点

1. **位置编码为什么必要**（`figures\exp2_posenc_compare.png`）：
   源句 `7 7 3 1` 含两个相同数字。无位置编码时，第二个 `seven` 把权重摊成 0.26/0.74 给两个 `7`；
   加位置编码后变成 0.02/0.97，几乎完全对齐到第二个位置。**纯内容注意力无法区分同内容的不同位置。**
2. **注意力是对齐的证据，不是解释**：多数目标词把 0.9 以上权重给对应源词，但存在相邻泄漏，
   说明注意力权重不能直接当"模型决策依据"读。
3. **损失陡降对应"学会对齐"**（`figures\exp2_curve.png`）：前期只学会输出合法单词，陡降段才学会按位置取词。

## 与原论文的差异（Limitation）

- 用合成玩具语料（数字串→英文单词），非 WMT；**BLEU 不可比**。
- 编码器/解码器各 1 层、隐层 32；论文是 4 层、512 维。
- 只复现 general 打分；未做 dot / concat / local attention 的横向对比。
- 整句准确率 0.994 只说明"逐位查表"这类任务已解决，不代表真实翻译能力。
