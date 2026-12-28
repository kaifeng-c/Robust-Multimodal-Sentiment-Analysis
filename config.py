"""MDKAT 复现配置（论文 III 节 + IV.B 实现细节）。

论文给出的超参（CMU-MOSEI 口径）：
    * Adam，lr = 1e-4，batch = 16，weight decay = 5e-3，60 epochs，早停 patience = 10
    * 1D 卷积核：language / acoustic / visual = 5 / 2 / 3
    * 特征维 d = 5（原文如此），AMSA 头数 h = 4
    * KT 模块 dropout：language 0.5 / acoustic 0.3 / visual 0.5
    * 损失权重（Fig.4 最优）：alpha = 0.7, beta = 0.6, gamma = 0.3

注意：原文 "d = 5 for the MOSEI dataset" 与 "h = 4" 矛盾（5 不能被 4 整除，
且 d=5 时模型参数量远小于论文报告的 3.6M），因此 d_model 默认取 50 并做成可调项，
`--d-model 5` 可跑原文数值（AMSA 内部做补零分头，见 mdkat.py）。
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent

# 模态顺序固定为 text / audio / vision，与全仓库一致
MODALITIES: Tuple[str, ...] = ("text", "audio", "vision")
# 各模态输入维度：text = BERT 768 维词向量，audio = COVAREP 74，vision = FACET 35
INPUT_DIMS: Tuple[int, ...] = (768, 74, 35)
# 论文 IV.B：MOSEI 上 language / acoustic / visual 的 1D 卷积核
CONV_KERNELS_MOSEI: Tuple[int, ...] = (5, 2, 3)
CONV_KERNELS_MOSI: Tuple[int, ...] = (5, 5, 5)


def resolve_data_path():
    return os.getenv("MDKAT_DATA", "data/MOSI.pkl")


def resolve_bert_dir():
    local = PROJECT_ROOT / "data" / "bert"
    default = str(local) if (local / "model.safetensors").is_file() else "google-bert/bert-base-uncased"
    return os.getenv("MDKAT_BERT_DIR", default)


DEFAULT_DATA = resolve_data_path()


@dataclass
class MDKATConfig:
    # ---------------- 数据 ----------------
    data: str = field(default_factory=resolve_data_path)
    modalities: Tuple[str, ...] = MODALITIES
    input_dims: Tuple[int, ...] = INPUT_DIMS
    seq_len: int = 50
    num_classes: int = 3

    # ---------------- 模型结构 ----------------
    d_model: int = 50                  # 论文：MOSI 50 / MOSEI 5（见文件头说明）
    conv_kernels: Tuple[int, ...] = CONV_KERNELS_MOSEI
    n_heads: int = 4                   # AMSA 注意力头数
    shared_encoder: str = "mlp"        # phi_com 结构：mlp / transformer（论文未指定）
    n_shared_layers: int = 1
    ffn_mult: int = 4
    dropout: float = 0.3               # 通用 dropout
    kt_dropout: Tuple[float, ...] = (0.5, 0.3, 0.5)   # text / audio / vision（论文 L/A/V）
    amsa_learned_mask: bool = True     # AMSA 的可学习掩码窗口（Eq.15）

    # ---------------- 消融开关（论文 TABLE V）----------------
    use_cff: bool = True               # 关掉：三模态直接拼接得到 F^dom（论文 ablation 口径）
    use_amsa: bool = True              # 关掉：AMSA 退化为恒等，直接进 FC
    use_ka: bool = True                # 关掉：不计 L_KA
    use_kt: bool = True                # 关掉：不计 L_KT

    # ---------------- MDKAT_v2 扩展开关（全部默认关闭 = 与论文复现版逐位等价）----
    # A 可用性感知门控聚合
    use_avail_gate: bool = False
    gate_hidden: int = 16
    # B 注意力共有域 / 私有域
    use_common_attn: bool = False
    n_latents: int = 8                 # 共有域的 latent token 数
    ka_with_common: bool = False       # 开了共有域后是否还保留论文的 L_KA（默认关，避免重复对齐）
    # C 缺失感知的辅助损失（L_uni / L_KT 按模态可用性加权）
    use_miss_aware_aux: bool = False
    # D 层级 极性/中性 解耦头
    use_hier_head: bool = False
    hier_weight: float = 0.3
    # E 不确定性自动损失加权（替代固定 α/β/γ）
    use_uncertainty: bool = False
    # F 强度回归头：linear = 论文口径（一个标量）；ordinal = 预测 7 档分数分布取期望
    reg_head: str = "linear"
    n_bins: int = 7
    ord_ce_weight: float = 1.0

    # ---------------- 损失权重（Eq.32）----------------
    alpha: float = 0.7                 # L_MI = L_KA + L_com
    beta: float = 0.6                  # L_MS = L_uni + L_KT
    gamma: float = 0.3                 # L_dec = L_rec + L_cyc + L_sep
    cls_weight: float = 1.0            # 项目适配：三分类 CE 权重（论文 L_task 只有 MSE）
    reg_weight: float = 1.0            # 主任务里回归 MSE 的权重（调参用）
    reg_loss: str = "mse"              # 主任务回归损失：mse（论文）/ l1（直接优化 MAE）/ huber
    use_class_weight: bool = False     # 是否用逆频率类权重平衡三分类

    # ---------------- 强度回归的后处理校准（只在 valid 上拟合）----------------
    # MDKAT 的强度预测存在系统性过离散（pred = 0.63 * y 更贴合），
    # 用 (scale, shift) 做单调线性校准，不改变 Pearson，只压低 MAE。
    reg_calib_scale: float = 1.0
    reg_calib_shift: float = 0.0

    # ---------------- 训练 ----------------
    epochs: int = 60
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 5e-3
    grad_clip: float = 1.0
    patience: int = 10
    monitor: str = "wacc"              # acc / weighted_f1 / macro_f1 / wacc / mae
    amp: bool = True
    scheduler: str = "none"           # none / cosine（论文未提调度器，默认恒定 lr）
    warmup_ratio: float = 0.1
    seeds: Tuple[int, ...] = (46,)
    num_workers: int = 0
    max_train: int = 0                 # >0 时只用前 N 条（冒烟自检）
    tag: str = "mdkat"

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def dim_of(self) -> dict:
        return dict(zip(self.modalities, self.input_dims))

    @property
    def kernel_of(self) -> dict:
        return dict(zip(self.modalities, self.conv_kernels))

    @property
    def kt_dropout_of(self) -> dict:
        return dict(zip(self.modalities, self.kt_dropout))
