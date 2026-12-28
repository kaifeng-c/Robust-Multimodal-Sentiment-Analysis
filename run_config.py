"""Shared training settings."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from config import MDKATConfig, resolve_data_path

ROOT = Path(__file__).resolve().parent


@dataclass
class RunConfig:
    # ---------------- 数据 ----------------
    data: str = resolve_data_path()
    input_dims: tuple = (768, 74, 35)
    modalities: tuple = ("text", "audio", "vision")

    # ---------------- 在线缺失注入（与既有流程完全一致）----------------
    frac_range: tuple = (0.10, 0.30)      # 每个 epoch 被注入样本的比例区间
    rate_range: tuple = (0.10, 0.30)      # 每条被注入样本的缺失率区间
    min_keep: int = 3                     # 每个被抹模态至少保留的帧数

    # ---------------- 模型（MDKAT）----------------
    model: str = "mdkat"                  # mdkat / tav（tav 需另外准备骨干副本）
    d_model: int = 50                     # 论文：MOSI 50 / MOSEI 5（见 config.py 说明）
    n_heads: int = 4
    conv_kernels: tuple = (5, 2, 3)       # text / audio / vision（论文 MOSEI 口径）
    shared_encoder: str = "mlp"           # phi_com：mlp / transformer
    dropout: float = 0.3
    kt_dropout: tuple = (0.5, 0.3, 0.5)   # text / audio / vision
    alpha: float = 0.7                    # L_MI 权重
    beta: float = 0.6                     # L_MS 权重
    gamma: float = 0.3                    # L_dec 权重
    cls_weight: float = 1.0               # 三分类 CE 权重（项目适配项）
    reg_weight: float = 1.0               # 主任务里回归 MSE 的权重
    reg_loss: str = "mse"                 # 主任务回归损失：mse / l1 / huber
    num_classes: int = 3
    regression: bool = True               # 并联情感强度回归头
    reg_loss_w: float = 0.5               # 仅在用非 MDKAT 骨干时生效（MDKAT 自带损失）
    use_cff: bool = True                  # 消融开关
    use_amsa: bool = True
    use_ka: bool = True
    use_kt: bool = True

    # ---------------- MDKAT_v2 扩展开关 ----------------
    use_avail_gate: bool = True          # A 可用性感知门控聚合
    use_common_attn: bool = False         # B 注意力共有域/私有域
    n_latents: int = 8
    ka_with_common: bool = False
    use_miss_aware_aux: bool = True      # C 缺失感知辅助损失
    use_hier_head: bool = False           # D 层级极性/中性头
    hier_weight: float = 0.3
    use_uncertainty: bool = False         # E 不确定性自动损失加权
    reg_head: str = "ordinal"              # F 回归头：linear / ordinal
    ord_ce_weight: float = 1.0

    # ---------------- 训练 ----------------
    epochs: int = 40
    patience: int = 15
    monitor: str = "wacc"                 # acc / weighted_f1 / macro_f1 / wacc / mae
    select: str = "monitor"               # monitor = 按 monitor 选轮次；mae_cw = MAE 优先且 WACC 不降
    wacc_tol: float = 0.02                # mae_cw 允许的 WACC 相对最优值的下降幅度
    calibrate: bool = False               # 训练后在 valid 上拟合强度回归的线性校准
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    amp: bool = True
    scaler: bool = True                   # fp16 反传的梯度缩放（新增的数值保护）
    seeds: tuple = (46,)
    tag: str = "mdkat_online"
    max_train: int = 0                    # >0 时只用前 N 条（自检）

    def to_dict(self) -> dict:
        return asdict(self)

    def mdkat_config(self) -> MDKATConfig:
        """桥接到模型配置：模型代码只认 MDKATConfig。"""
        return MDKATConfig(
            data=self.data, modalities=tuple(self.modalities),
            input_dims=self.input_dims, seq_len=50, num_classes=self.num_classes,
            d_model=self.d_model, n_heads=self.n_heads,
            conv_kernels=tuple(self.conv_kernels),
            shared_encoder=self.shared_encoder, dropout=self.dropout,
            kt_dropout=tuple(self.kt_dropout),
            alpha=self.alpha, beta=self.beta, gamma=self.gamma,
            cls_weight=self.cls_weight, reg_weight=self.reg_weight,
            reg_loss=self.reg_loss,
            use_cff=self.use_cff, use_amsa=self.use_amsa,
            use_ka=self.use_ka, use_kt=self.use_kt,
            use_avail_gate=self.use_avail_gate, use_common_attn=self.use_common_attn,
            n_latents=self.n_latents, ka_with_common=self.ka_with_common,
            use_miss_aware_aux=self.use_miss_aware_aux,
            use_hier_head=self.use_hier_head, hier_weight=self.hier_weight,
            use_uncertainty=self.use_uncertainty,
            reg_head=self.reg_head, ord_ce_weight=self.ord_ce_weight,
            epochs=self.epochs, batch_size=self.batch_size, lr=self.lr,
            weight_decay=self.weight_decay, patience=self.patience,
            monitor=self.monitor, amp=self.amp, seeds=tuple(self.seeds),
            tag=self.tag, max_train=self.max_train,
        )
