# Robust-Multimodal-Sentiment-Analysis

在 CMU-MOSI 和 CMU-MOSEI 上，文本、音频或视觉信息部分缺失时，情感预测会受到多大影响？本项目用 **MDKAT-Plus** 同时预测负面、中性、正面三类情感极性和连续情感强度，并在七种模态组合、十一档缺失率下评估表现。

目标缺失率为 50% 时，MOSI 和 MOSEI 的平均三分类准确率分别为 **66.92%** 和 **62.91%**，较完整输入分别下降 5.82 和 5.56 个百分点。结果来自每个数据集各一次独立训练，随机种子为 46。

[预测复现](#预测复现) · [消融实验](#完整输入消融) · [视频对齐](#视频词级对齐) · [结果文件](results/)

## 快速核验

使用 Python 3.12，在仓库根目录运行下列命令。首次使用可先克隆仓库。

~~~bash
git clone https://github.com/kaifeng-c/Robust-Multimodal-Sentiment-Analysis.git
cd Robust-Multimodal-Sentiment-Analysis
~~~

仅查看和验证已发布结果时，无需下载数据、安装 PyTorch 或重新训练。

~~~bash
python verify.py
~~~

要重新生成表格与五张 SVG 图，可另外运行以下命令。

~~~bash
python -m pip install "matplotlib>=3.8"
python report.py
~~~

`verify.py` 仅使用 Python 3.12 标准库，核对每个数据集的 211 条评估记录、训练日志中的测试指标、BERT 重编码误差、八份消融配置与测试记录及两个数据集的词级覆盖率。重新训练和评估见[预测复现](#预测复现)。

## 从特征准备到鲁棒预测

CMU-MOSI 和 CMU-MOSEI 使用相同的处理流程。两个阶段共用冻结的 BERT-base-uncased 和 50 个 WordPiece 位置。

1. [特征准备与对齐](alignment/README.md) 读取 MMSA 的词元 ID、注意力掩码和分段 ID，重新生成文本向量，并按样本 ID 和词元位置保留公开音视频特征。
2. [鲁棒情感预测](#预测复现) 使用 MDKAT-Plus 对三模态特征建模。模型采用可用性感知门控、缺失感知辅助损失和序数回归头。模拟文本缺失时将选定词元替换为 `[UNK]`，用同一 BERT 重编码。

输入维度按文本、音频、视觉排列分别为 MOSI 的 768/5/20 和 MOSEI 的 768/74/35。标准训练和下表使用 MMSA 缓存特征。特征准备模块提供重新编码和权重兼容性验证，可单独运行。两套数据另有独立的词级时间对齐实验。

## 情感预测结果

<!-- tables -->

| 数据集 | 完整 ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ | 50% ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CMU-MOSI | 72.74 | 0.7161 | 0.9840 | 0.6491 | 66.92 | 0.6575 | 1.1481 | 0.5027 |
| CMU-MOSEI | 68.47 | 0.6689 | 0.5552 | 0.7393 | 62.91 | 0.5818 | 0.6541 | 0.6133 |

### 七种模态缺失下的预测表现

上排包含文本缺失，下排保留完整文本。A、V、T 分别表示被遮蔽的音频、视觉和文本。红色圆点为 MOSI，蓝色三角为 MOSEI。每排共用纵轴范围，上下排刻度不同。

![七种缺失组合下两个数据集的三分类准确率](assets/patterns.svg)

**目标缺失率为 50% 时的三分类准确率**（每项取三组遮蔽种子的均值）

| 被遮蔽模态 | CMU-MOSI | CMU-MOSEI |
|---|---:|---:|
| T | 62.15% | 58.96% |
| AT | 62.15% | 58.86% |
| VT | 63.02% | 58.84% |
| AVT | 63.27% | 58.67% |
| A | 72.35% | 68.38% |
| V | 72.55% | 68.38% |
| AV | 72.93% | 68.25% |

<details><summary>查看平均绝对误差、加权 F1 和 Pearson 相关系数</summary>

![七种缺失组合的 MAE](assets/patterns_mae.svg)

![七种缺失组合的加权 F1](assets/patterns_extra.svg)

![七种缺失组合的 Pearson 相关系数](assets/patterns_corr.svg)

</details>

### 七种组合的平均表现

![两个数据集在各档缺失率下的准确率与平均绝对误差](assets/robustness.svg)

<details><summary>CMU-MOSI 全部缺失率</summary>

训练 / 验证 / 测试样本数为 1284 / 229 / 686。[逐条件记录](results/mosi_benchmark.json)

| 目标缺失率 | ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ |
|---|---:|---:|---:|---:|
| 0% | 72.74 | 0.7161 | 0.9840 | 0.6491 |
| 10% | 73.09 | 0.7184 | 0.9984 | 0.6298 |
| 20% | 70.90 | 0.6966 | 1.0352 | 0.5972 |
| 30% | 69.78 | 0.6856 | 1.0844 | 0.5506 |
| 40% | 68.14 | 0.6695 | 1.1190 | 0.5272 |
| 50% | 66.92 | 0.6575 | 1.1481 | 0.5027 |
| 60% | 64.65 | 0.6350 | 1.1686 | 0.4825 |
| 70% | 64.40 | 0.6321 | 1.1814 | 0.4666 |
| 80% | 64.08 | 0.6281 | 1.1857 | 0.4604 |
| 90% | 64.10 | 0.6284 | 1.1856 | 0.4558 |
| 100% | 63.10 | 0.5807 | 1.2444 | 0.3562 |

</details>

<details><summary>CMU-MOSEI 全部缺失率</summary>

训练 / 验证 / 测试样本数为 16326 / 1871 / 4659。[逐条件记录](results/mosei_benchmark.json)

| 目标缺失率 | ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ |
|---|---:|---:|---:|---:|
| 0% | 68.47 | 0.6689 | 0.5552 | 0.7393 |
| 10% | 67.36 | 0.6532 | 0.5725 | 0.7162 |
| 20% | 66.30 | 0.6380 | 0.5921 | 0.6956 |
| 30% | 65.27 | 0.6194 | 0.6110 | 0.6710 |
| 40% | 64.07 | 0.5997 | 0.6330 | 0.6456 |
| 50% | 62.91 | 0.5818 | 0.6541 | 0.6133 |
| 60% | 61.77 | 0.5664 | 0.6709 | 0.5800 |
| 70% | 61.09 | 0.5576 | 0.6819 | 0.5558 |
| 80% | 60.48 | 0.5516 | 0.6890 | 0.5281 |
| 90% | 60.00 | 0.5459 | 0.6926 | 0.5110 |
| 100% | 56.43 | 0.4972 | 0.7293 | 0.4187 |

</details>

ACC 是负面、中性、正面三分类准确率，单位为百分比。F1 按各类样本数加权。MAE 越低越好，Corr 是 Pearson 相关系数。A、V、T 分别代表音频、视觉和文本。每个非零缺失率对 A、V、T、AV、AT、VT、AVT 和三组遮蔽种子 0、1、2 的 21 次测试等权平均。缺失率指内容词槽的目标遮蔽比例。同一样本内的受损模态共享被选中的词槽。低于 100% 时尽量保留至少三个内容词槽，100% 时覆盖所有内容词槽。音视频置零，文本替换成 [UNK] 后由冻结 BERT 重编码，保留序列长度和特殊标记。

## 预测复现

训练只更新 MDKAT-Plus 的参数，包括模态投影、跨模态交互、门控融合和分类、回归预测头。训练时随机遮蔽部分输入，用原始情感标签监督预测。BERT 仅在文本遮蔽后重新编码，不参与参数更新。两个数据集各自训练一个模型，七种缺失组合共用本数据集的同一份权重。

在项目根目录执行。实测环境为 Windows、Python 3.12 和 PyTorch 2.8.0+cu128。建议使用独立虚拟环境，并按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择匹配的 GPU 构建。

```bash
python -m pip install -r requirements-prediction.txt
python -m unittest discover -s tests -v
python reproduce.py MOSI
python reproduce.py MOSEI
python verify.py
python -m pip install "matplotlib>=3.8"
python report.py
```

可只运行其中一个数据集。每条 `reproduce.py` 命令会下载并校验特征和冻结 BERT，训练 MDKAT-Plus，再评估各档缺失率。首次训练前建议保留一份原始结果，运行会覆盖同名文件。

| 任务 | 用法 |
|---|---|
| 查看训练配置和逐轮记录 | [MOSI](results/mosi_plus.json) · [MOSEI](results/mosei_plus.json) |
| 加载本地训练生成的权重 | `python reproduce.py MOSI --eval-only` |
| 继续中断的扫描 | `python benchmark.py --dataset MOSEI --resume`，限数据、权重和缺失率列表均未改变时 |
| 重新生成本页表格和曲线（需 Matplotlib ≥ 3.8） | `python report.py` |

模型权重写入 `runs/`，结果写入 `results/`。发布包包含实验记录和下载清单，不包含数据集、第三方程序或模型权重。

- 使用 [MMSA 发布的对齐特征](https://github.com/thuiar/MMSA#2-datasets)，每段 50 个词元位置。下载镜像和 SHA-256 见 [sources.json](sources.json)。数据与预训练权重需按原发布方条款获取，仓库不分发。仅对可信且已验证的 pickle 文件执行加载。
- MDKAT-Plus 使用在线增强、AdamW、学习率 0.0003、batch 32、最多 26 轮、早停耐心 12 轮。每轮增强比例在 10% 到 30% 间采样，每条增强样本的缺失率在 0 到 1 间采样。按验证集类别平均召回率距最佳不超过 0.05 的条件筛选，再选验证 MAE 最低轮次并在验证集校准。
- 模型主干参考 [MDKAT](https://ir.pku.edu.cn/handle/20.500.11897/751684)。
- 本项目只报告单次训练结果。不同数据版本、分类阈值或缺失规则下的数字不可直接比较。

## 完整输入消融

固定训练种子 46 和在线缺失增强，分别替换序数回归头、关闭门控、关闭辅助损失中的缺失感知，再同时撤去三项改动。下表为完整输入下的三分类准确率。[全部指标与训练记录](results/ablation/)

| 数据集 | 完整模型 | 线性回归头 | 无门控 | 辅助损失不感知缺失 | 同时撤去三项 |
|---|---:|---:|---:|---:|---:|
| MOSI | 72.74% | 74.78% | 74.64% | 73.03% | 73.62% |
| MOSEI | 68.47% | 66.86% | 67.33% | 66.90% | 68.15% |

完整模型在 MOSEI 上比同时撤去三项改动高 0.32 个百分点，在 MOSI 上低 0.88 个百分点。单次训练无法判断统计显著性。这里没有评估各消融版本在缺失输入下的表现。

安装预测依赖后，每条命令独立训练一次。将 MOSEI 替换为 MOSI 即可复现另一组。权重与结果写入 `runs/ablation/`，参考记录保留在 `results/ablation/`。

~~~bash
python download.py MOSEI
python ablate_clean.py MOSEI linear
python ablate_clean.py MOSEI nogate
python ablate_clean.py MOSEI noauxmask
python ablate_clean.py MOSEI base
~~~

## 视频词级对齐

使用 Whisper small.en 转录测试视频，WhisperX 计算词时间戳，再通过 Needleman–Wunsch 匹配参考词。覆盖率统计有有效时间区间的参考词占比，无法反映时间边界误差。此实验独立于预测训练。仅复现情感指标时无需下载视频。

| 测试集 | 视频数 | 匹配词数 / 参考词数 | 覆盖率 |
|---|---:|---:|---:|
| [MOSI](results/mosi_alignment.json) | 686 | 8,447 / 9,510 | 88.82% |
| [MOSEI](results/mosei_alignment.json) | 4,659 | 80,974 / 92,488 | 87.55% |

[视频下载、环境安装及对齐命令](alignment/README.md) · MOSEI 原始视频压缩包约 27.3 GB。
