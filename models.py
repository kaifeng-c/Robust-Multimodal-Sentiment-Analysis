"""MDKAT adapter."""
from __future__ import annotations

import torch.nn as nn

from config import MDKATConfig
from mdkat_v2 import MDKATv2


class MDKATModel(nn.Module):
    """把 MDKAT 包成 trainer 认识的形状（只补一个 ``fused`` 别名，便于解释/复用）。"""

    def __init__(self, cfg: MDKATConfig):
        super().__init__()
        self.net = MDKATv2(cfg)

    def forward(self, batch: dict) -> dict:
        out = self.net(batch)
        return out


def build_model(run_cfg, regression: bool = True) -> nn.Module:
    """返回本轮训练用的模型。

    ``run_cfg`` 是 run_config.RunConfig；``regression`` 沿用 trainer 的调用签名，
    MDKAT 始终同时输出分类与回归，因此这里不做分支。
    """
    return MDKATModel(run_cfg.mdkat_config())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
