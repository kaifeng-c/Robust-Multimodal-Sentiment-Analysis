# BERT 特征准备与对齐

在仓库根目录运行。两个基准共用预测模块的 text_bert 格式和 data_online.make_text_encoder。每个样本有 50 个词元位置，保留特殊标记，填充位置按注意力掩码清零。音频和视觉读取对应样本的 MMSA 已对齐特征，未从视频重新估算。

~~~bash
python -m pip install -r requirements-prediction.txt
python download.py MOSI
python download.py MOSEI
python alignment/extract.py MOSI
python alignment/extract.py MOSEI
~~~

默认导出测试集到 data/aligned。可通过 --split train 或 --split valid 更换划分，--limit 32 可用于快速检查。NPZ 包含 id、text_bert、text、audio、vision 和两类标签。特征准备不需要训练。

## 验证与预测权重的兼容性

已有对应的 runs/*_plus_seed46.pt 时执行以下命令。权重可通过根目录的 reproduce.py 生成。

~~~bash
python alignment/extract.py MOSI --check
python alignment/extract.py MOSEI --check
~~~

脚本回读导出的 NPZ，沿用训练集归一化参数，分别对原始特征和重建特征推理，比较 ACC、加权 F1、MAE 和 Pearson。报告写在 NPZ 同目录。比较只针对有效词元的文本向量，音视频沿用相同输入。

本地完整测试集重编码核验如下。两次推理使用同一份 seed 46 权重。

| 数据集 | 测试样本 | 文本向量平均绝对差 | 原始 / 重编码 ACC | 原始 / 重编码 MAE |
|---|---:|---:|---:|---:|
| [MOSI](../results/mosi_encoding.json) | 686 | 7.21e-7 | 72.74% / 72.74% | 0.984027 / 0.983989 |
| [MOSEI](../results/mosei_encoding.json) | 4659 | 6.47e-7 | 68.47% / 68.47% | 0.555207 / 0.555203 |

## 附加示例 · MOSI 原始视频时间锚点

以下示例用来观察词级时间区间。按词聚合的 WavLM 和 OpenFace 特征与 MMSA 的音视频通道定义不同，不会传给现有预测权重。

MOSI 测试集 686 条原始视频中，9,510 个参考词有 8,447 个匹配到有效时间区间，[覆盖率为 88.82%](../results/mosi_alignment.json)。

```bash
python -m pip install -r alignment/requirements.txt
python download.py MOSI --raw
python alignment/test_mosi.py
```

下载脚本会获取 small.en、wav2vec2 和 NLTK punkt_tab 分句资源。独立检查 MOSI 全部测试视频的参考词匹配覆盖率。使用 faster-whisper small.en 生成转写、WhisperX 与 wav2vec2 做 CTC 强制对齐，再用 Needleman–Wunsch 匹配参考词。匹配成功要求时长为正且规范化词形相同或相似度至少为 0.70。覆盖率按全体参考词汇总，不能衡量边界时间误差。此流程只评估时间锚点，预测表使用 MMSA 预提取特征。

## MOSEI 词级时间对齐

使用与 MOSI 相同的匹配规则。原始视频压缩包约 27.3 GB，需安装本目录依赖中的 inflate64。首次运行会核对整个压缩包的 SHA-256。每条结果缓存在 data/mosei_anchors，重跑会继续处理未完成的视频。修改模型、数据或匹配规则后请改用新的缓存目录。

~~~bash
python -m pip install -r alignment/requirements.txt
python download.py MOSEI --raw
python alignment/test_mosei.py
~~~

## 三模态编码器离线检查

特征提取使用已有权重，无需训练。以下命令适用于 Windows x64。OpenFace 2.2 的[许可证](https://github.com/TadasBaltrusaitis/OpenFace/blob/master/OpenFace-license.txt)限制使用范围，请先阅读并确认适用。仅在需要本地面部特征提取时使用 --openface-win。已安装的用户可以设置 OPENFACE_EXE 指向 FeatureExtraction.exe 并省略该选项。

~~~bash
python download.py MOSI --encoders --openface-win
python alignment/check_models.py
~~~

检查脚本使用一条 MOSI 测试视频，验证 BERT-base-uncased 和 WavLM Base+ 的 768 维隐藏状态、OpenFace 的 35 维 AU 特征，并加载 small.en 和 wav2vec2。WavLM 使用 Microsoft 发布的 Transformers 版本。此检查只验证单条视频的特征提取。预训练文件只存放于本地 data 目录。预测实验只需要公开对齐特征和 BERT，无需安装 OpenFace。

## 导出词级向量

先完成上面的锚点生成与编码器下载，然后运行以下命令检查前两条视频。去掉 --limit 2 可处理全部测试视频。

~~~bash
python alignment/raw_mosi.py --limit 2
~~~

每条视频在 data/bert_word_features 生成一个 NPZ。以参考词为行，保存 words、spans（秒）、text（768 维）、audio（768 维）、vision（35 维）及 au_names。文本取字符区间重叠的 BERT 子词均值。语音和视觉取词时间窗内的有效帧均值，空窗使用离中心最近的有效帧并标记 fallback。未匹配词保留文本，时间为 [-1, -1]，音视频补零，audio_mask 与 vision_mask 为假。

每条视频的导出长度由参考词数决定。覆盖率只使用时间锚点计算。完整的词级三模态导出已用两条视频检查。
