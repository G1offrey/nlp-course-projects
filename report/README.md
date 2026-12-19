# 自然语言处理课程：四项实验与综合大作业

本仓库收录自然语言处理课程的四项可运行实验与一份综合大作业。四项实验围绕两个问题展开：**模型内部发生了什么**（注意力权重、CRF 转移矩阵、训练曲线）以及**一次分数提升究竟来自哪里**（训练配置还是结构假设）。大作业把四条证据链汇总到同一分析框架，并对应三篇代表论文。

> 作者：郭德孝 · 河南工业大学信息科学与工程学院
> 配套大作业：《表示、对齐与评测：自然语言处理四项课程实验及代表论文的综合分析》

## 目录结构

```
.
├── README.md                       本文件
├── requirements.txt                统一依赖（CPU 版即可跑前三项）
├── exp1_ner_bilstm_crf/            实验一 · BiLSTM-CRF 序列标注
│   ├── data.py                     合成语料与 BIO 编码
│   ├── model.py                    BiLSTM + CRF（前向算法 / Viterbi / 负对数似然）
│   ├── train.py                    初始版本：300 条作一个 batch
│   ├── train_v2.py                 增强版：minibatch + 实体级 P/R/F1
│   ├── diag.py                     转移矩阵诊断
│   ├── make_figures.py             初始版本图表
│   ├── make_figures_v2.py          增强版图表
│   ├── README.md                   运行方式与消融结果
│   └── 实验一_BiLSTM-CRF_实验报告.pdf   报告成品
├── exp2_attention_nmt/             实验二 · 带全局注意力的序列到序列翻译
│   ├── data.py                     数字串→英文词串合成数据
│   ├── model.py                    编码器 / Luong 注意力 / 解码器
│   ├── train.py                    初始版本
│   ├── train_v2.py                 增强版：修正输入错位 + 位置编码开关 + 束搜索
│   ├── check_offset.py             教师强制输入错位验证
│   ├── stats_alignment.py          长度与逐位准确率拆解
│   ├── diag.py make_figures*.py
│   ├── README.md
│   └── 实验二_注意力NMT_实验报告.pdf   报告成品
├── exp3_lenet/                     实验三 · LeNet 激活函数控制变量
│   ├── model.py model_train.py run_exp3.py compare_relu.py
│   ├── model_test.py plot.py
│   ├── exp3_result.json relu_result.json                 两组最终结果
│   ├── exp3_train_log.csv relu_train_log.csv             逐轮曲线数据
│   ├── 实验三报告_源.md
│   └── 实验三_LeNet图像分类_实验报告.pdf   报告成品
├── exp7_transformer/               实验七 · 受限显存下的 Transformer 翻译
│   ├── main.py config.py beam_decoder.py translate.py
│   ├── run_train.py run_translate.py smoke_1step.py build_json.py
│   ├── model/                      tf_model.py, train_utils.py
│   ├── tools/                      data_loader.py, tokenizer_utils.py, create_exp_folder.py
│   ├── tokenizer/                  my_tokenize.py, *.vocab（.model 二进制未上传）
│   ├── requirements.txt            本实验专用依赖
│   ├── 开始这里.md 操作步骤.md 改动记录.md（无 md 源报告）
│   ├── 实验七_Transformer机器翻译_实验报告_最终版.docx   报告成品
│   └── 实验七_Transformer机器翻译_实验报告.pdf           报告成品
└── report/                         综合大作业
    ├── 大作业_源.md                唯一内容源（md）
    ├── build_docx_journal.py       md → 双栏期刊版 Word
    ├── build_tex_journal.py        md → 双栏期刊版 LaTeX/PDF
    ├── 表示对齐与评测_自然语言处理大作业_双栏期刊版.docx   最终交付（双栏期刊版 Word）
    ├── 表示对齐与评测_自然语言处理大作业.docx             初版 Word
    └── README.md                   构建方式与校验口径
```

## 环境

CPU 即可跑完实验一、二、三（各几十秒到两分钟）；实验七需要约 2GB 显存，用宽度压缩后的配置（15.10M 参数，dmodel=128）。

| 项 | 实验一/二 | 实验三 | 实验七 |
|---|---|---|---|
| Python | 3.10 | 3.10 | 3.11+ |
| PyTorch | 2.x CPU | 2.x + torchvision | 2.7+ CUDA（见实验七 requirements） |
| 数据 | 代码内合成 | FashionMNIST（torchvision 自动下载） | WMT18 英中，需自备 |

安装公共依赖：

```powershell
pip install -r requirements.txt
```

torch 需按机器情况单独安装（CPU 版或从 PyTorch 官网选对应 CUDA 版本）。实验七的 `.model` 分词器为二进制未随仓库分发，可用 `tokenizer/*.vocab` 配合 `sentencepiece` 重建，详见 `exp7_transformer/开始这里.md`。

## 复现入口（PowerShell）

不需要先 `cd`，`&` 是 PowerShell 调用运算符，路径含空格或中文时必须写：

```powershell
# 实验一：minibatch 增强版
& "python.exe" "exp1_ner_bilstm_crf\train_v2.py"

# 实验二：修正输入错位并加入位置编码
& "python.exe" "exp2_attention_nmt\train_v2.py" --pos-enc

# 实验三：激活函数对照
& "python.exe" "exp3_lenet\compare_relu.py"

# 实验七：先做单步连通性检查，再训练
& "python.exe" "exp7_transformer\smoke_1step.py"
& "python.exe" "exp7_transformer\run_train.py"
```

Linux/macOS 把 `& "python.exe" "路径"` 换成 `python 路径` 即可。控制台中文乱码时先执行 `chcp 65001`。

## 关键结果

| 实验 | 对照 → 干预 | 结果指标变化 | 中间量证据 |
|---|---|---|---|
| 一 | 全量单步 → minibatch 32 | 实体级 F1 0.934 → 0.997 | 转移矩阵、更新次数 |
| 二 | 修正教师强制错位 → 加位置编码 | 整句准确率 91.20% → 99.40% | 注意力权重 0.26/0.74 → 0.02/0.97 |
| 三 | Sigmoid → ReLU | 测试准确率 87.30% → 89.44% | 第 0 轮验证准确率、损失曲线 |
| 七 | R2 续训 → R3 | BLEU 8.61 → 12.53 | 1-gram/4-gram 精确率、长度比 |

四项实验均为单种子课程实验，规模小、硬件受限，结果用于验证机制与定位实现问题，不外推为方法在真实任务上的性能。

## 数据与二进制文件的说明

- **实验一、二**：语料在 `data.py` 中按模板生成，无需下载。
- **实验三**：FashionMNIST 由 torchvision 首次运行时自动下载。
- **实验七**：WMT18 英中语料（约 25.1 万句对，数百 MB）超出仓库容量限制，未随仓库分发；请自行从 WMT18 官方渠道获取并放入 `data/raw/`，再按 `开始这里.md` 用 `build_json.py` 转成 `data/json/`。训练好的权重、`.model` 分词器、报告用 PNG 同样未上传，可用仓库内脚本重新生成。
- **报告成品**：双栏期刊版 Word（`report/表示对齐与评测_自然语言处理大作业_双栏期刊版.docx`）与初版 Word（`report/表示对齐与评测_自然语言处理大作业.docx`）已随仓库上传；`report/大作业_源.md` 是唯一内容源，配套构建脚本可重新生成双栏排版成品。四项实验的单独报告成品也已放入各自实验目录：实验一/二/三为 PDF，实验七同时提供最终版 Word 与 PDF（该实验报告无 md 源）。综合大作业的 PDF 未随仓库分发，可由脚本生成。

## 论文依据

实验一复现 Lample 等（NAACL 2016，CCF B），实验二复现 Luong 等（EMNLP 2015，CCF B），实验七复现 Vaswani 等（NeurIPS 2017）。均为正式发表且有官方开源代码的工作。论文原文可从 ACL Anthology 与 NeurIPS Proceedings 开放获取。
