# 实验一：BiLSTM-CRF 命名实体识别

**对应论文**：Guillaume Lample et al. *Neural Architectures for Named Entity Recognition*, NAACL 2016.
DOI `10.18653/v1/N16-1030` ｜ ACL Anthology https://aclanthology.org/N16-1030/ ｜ CCF B
**官方代码**：https://github.com/glample/tagger （Apache-2.0）

## 先跑哪个（重要）

| 脚本 | 用途 | 结果 |
|---|---|---|
| **`train_v2.py`** | **推荐入口**，minibatch 训练 + 实体级 F1 | 实体 F1 **1.000**（2000 条语料）/ **0.997**（300 条语料） |
| `train.py` | 原始版本，保留作对照 | 实体 F1 0.934（每轮仅 1 次梯度更新） |
| `diag.py` | 诊断：标签分布、实体 F1、过拟合判断 | 不训练新模型，复用 `train.py` 的 `fit()` |
| `make_figures_v2.py` | 生成报告用图（含更新方式对照图） | 3 张 PNG，统一用 300 条语料，与报告表格同源 |

`train.py` 的 `fit()` 把全部 300 条样本当成一个 batch，每轮只做 1 次梯度更新，300 轮共 300 次。
这不是常规训练设置，也是它到 300 轮时损失仍在下降的原因。`train_v2.py` 把它改成 minibatch。

## 怎么跑（PowerShell）

```powershell
# 推荐：minibatch + 2000 条语料，约 2 分 15 秒
& "D:\anaconda\envs\d2l\python.exe" "D:\日常文件\论文\课程报告代码\exp1_ner_bilstm_crf\train_v2.py"

# 快速版：300 条语料，约 40 秒
& "D:\anaconda\envs\d2l\python.exe" "D:\日常文件\论文\课程报告代码\exp1_ner_bilstm_crf\train_v2.py" --n-train 300

# 复现原始版本（对照用）
& "D:\anaconda\envs\d2l\python.exe" "D:\日常文件\论文\课程报告代码\exp1_ner_bilstm_crf\train.py"

# 生成报告用图
& "D:\anaconda\envs\d2l\python.exe" "D:\日常文件\论文\课程报告代码\exp1_ner_bilstm_crf\make_figures_v2.py"
```

常用参数：`--epochs 300 --n-train 2000 --batch-size 32 --hidden-dim 64 --lr 0.05 --seed 42`。
`--batch-size 1` 会退化成单样本 SGD，实测训崩（F1 0.289），不要用。

## 本实现做了什么

论文完整模型 = 字符级 LSTM（拼写特征）+ 词级 BiLSTM（逐位置打分）+ CRF（整句解码）。
本实现聚焦后两个核心部件，字符特征未启用：

- `model.py`：手写 CRF 的前向算法、Viterbi 解码、转移矩阵约束，不依赖第三方 CRF 库。
- `data.py`：合成"人名/地名/机构名"语料，实体按概率拆成 2–3 个 token，自带 BIO 标签。
- `train_v2.py`：minibatch 训练 + 实体级 P/R/F1 报告。
- `diag.py`：标签分布、token acc 与实体 F1 的差值、训练集/测试集差距。

## 实测结果（seed=42）

### 更新方式的影响（同一 300 条语料、同一 300 轮，测试集 300 句）

| 配置 | 梯度更新次数 | token 准确率 | 实体微平均 F1 | 耗时 |
|---|---|---|---|---|
| 全量单步（原实现） | 300 | 0.957 | 0.934 | 34 s |
| batch=32 | 3 000 | 0.997 | **0.997** | 45 s |
| batch=1 | 90 000 | — | 0.289（训崩） | — |

两者的差距不在总耗时上（34 s vs 45 s），而在**同样的钟点内做了多少有效更新**。

### 语料规模的影响（batch=32）

| 训练语料 | token 准确率 | 实体 F1 | 耗时 |
|---|---|---|---|
| 300 条 | 0.997 | 0.997 | 45 s |
| 2 000 条 | 1.000 | **1.000** | 2 分 15 秒 |

### 按实体类型拆开（300 条语料，batch=32）

| 类型 | P | R | F1 |
|---|---|---|---|
| PER | 0.995 | 1.000 | 0.998 |
| LOC | 1.000 | 0.982 | 0.991 |
| ORG | 1.000 | 1.000 | 1.000 |

原实现最弱的是 LOC（F1 0.775），改 minibatch 后升到 0.991——**欠训练主要伤在小类别上**。

> token 准确率的"免费基线"是 0.344（全部预测 O）。引用本实验数字时必须同时给实体 F1，
> 单看 token acc 会高估模型。

## 报告里可讲的观察点

1. **BIO 约束确实被学到**（`figures\exp1_transition.png`）：`B-PER → I-PER`、`B-LOC → I-LOC` 为正，
   跨类型转移为负，`O → I-*` 为负。这是 CRF 相对逐位置分类的价值。
2. **更新次数比轮数更能解释收敛**（`figures\exp1_batch_compare.png`）：
   同为 300 轮，minibatch 在 50 轮就到 0.99，全量单步到 300 轮才 0.957。轮数是虚指标，更新次数才是实的。
3. **合成任务已饱和**：2000 条语料下 F1=1.000，说明模型容量足够，剩下的是任务难度问题，不是模型问题。

## 与原论文的差异（Limitation，写报告要说明）

- 未实现字符级特征（原论文用它处理未登录词，是 OOV 场景的关键）。
- 用合成数据而非 CoNLL-2003；**F1 不可与论文的 90.94 直接对比**（本任务类别少、模板只有 5 种）。
- 合成语料上 F1=1.000 是任务饱和，不代表真实 NER 能力；换 CoNLL 会显著下降。
- 目的：复现"BiLSTM 打分 + CRF 约束解码"的机理，不是刷指标。
