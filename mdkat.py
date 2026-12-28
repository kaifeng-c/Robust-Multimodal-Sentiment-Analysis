"""MDKAT 模型复现（论文 III. PROPOSED METHOD）。

论文模块 -> 代码对照：

    Eq.(1)        ModalityEncoder      1D Conv + Linear，三模态统一到 d
    Eq.(2)-(4)    CFF                  成对跨模态注意力融合（query=目标模态，key/value=源模态）
    Eq.(5)        -                    concat + 线性投影 -> 模态主导特征 F^dom_m
    Eq.(6)        SharedEncoder        φ_com（三模态共享权重）-> 模态无关特征 F^com_m
    Eq.(7)        PrivateEncoder       φ^uni_m（每模态私有）-> 模态特有特征 F^uni_m
    Eq.(8)-(14)   CrossUniAttention    交叉注意力 + 拼接 -> 模态增强特征 R^uni_m
    Eq.(15)-(18)  AMSA                 自适应掩码自注意力
    Eq.(19)-(25)  -                    L_com / L_KA / L_uni / L_KT
    Eq.(26)-(29)  Decoder              L_rec / L_cyc / L_sep
    Eq.(30)       MDKAT.forward        F^com_m ⊕ R^uni_m -> AMSA -> 预测头
    Eq.(32)       MDKAT.forward        L_total = L_task + αL_MI + βL_MS + γL_dec

论文没有写明的部分（README「实现选择与论文差异」一节逐条列出）：
    1. φ_com 的具体结构：默认共享 MLP，可切共享 Transformer（--shared-encoder transformer）；
    2. 三模态最终预测的聚合方式：每个模态各出一个 2d 表示后取均值（KT 式均衡）；
    3. 掩码：论文假设输入完整，本仓库的数据有真实缺失，因此每个模块都带有效性掩码；
    4. L_uni 里的 FC(AMSA(R^uni_m)) 采用「先掩码池化再 FC」，得到每条样本一个标量 logit。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MDKATConfig

NEG_INF = float("-inf")
EPS = 1e-8


# --------------------------------------------------------------------------- #
# 基础算子
# --------------------------------------------------------------------------- #
def masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """带掩码的 softmax。

    scores: (..., Q, K)；mask: 可广播到 scores 的 0/1 掩码（1 = 允许）。
    整行都被掩掉时回退为均匀分布，避免 softmax 出 NaN。
    """
    scores = scores.masked_fill(~mask.bool(), NEG_INF)
    all_masked = torch.isinf(scores).all(dim=-1, keepdim=True)
    scores = torch.where(all_masked, torch.zeros_like(scores), scores)
    return scores.softmax(dim=-1)


def masked_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """掩码均值池化：(B,T,D) + (B,T) -> (B,D)。"""
    m = mask.unsqueeze(-1)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """只在有效位置上计算 MSE：(B,T,D) + (B,T) -> 标量。"""
    m = mask.unsqueeze(-1)
    num = ((pred - target) ** 2 * m).sum()
    den = m.sum().clamp(min=1.0) * pred.shape[-1]
    return num / den


# --------------------------------------------------------------------------- #
# Eq.(1) 模态表示学习
# --------------------------------------------------------------------------- #
class ModalityEncoder(nn.Module):
    """F_m = Linear(Conv1D(U_m))，核长按论文 IV.B 逐模态设置。"""

    def __init__(self, in_dim: int, d_model: int, kernel: int, dropout: float):
        super().__init__()
        # 偶数核长时用非对称 padding，保证输出时间长度仍为 T
        self.pad_left = (kernel - 1) // 2
        self.pad_right = kernel - 1 - self.pad_left
        self.conv = nn.Conv1d(in_dim, d_model, kernel_size=kernel)
        self.proj = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        if self.pad_left or self.pad_right:
            h = F.pad(h, (self.pad_left, self.pad_right))
        h = self.conv(h).transpose(1, 2)                        # (B,T,d)
        h = self.proj(self.act(h))
        return self.drop(self.norm(h)) * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Eq.(2)-(4) Cross-modal Feature Fusion
# --------------------------------------------------------------------------- #
class CFF(nn.Module):
    """跨模态特征融合：目标模态做 query，源模态同时做 key 与 value。

    S = softmax(F_t W1 (F_s W2)^T / sqrt(d))
    I = Norm(S (F_s W2) + F_t W1)             （论文写成 S(F_L W1)' + F_L W1，
                                               原式量纲不自洽，此处按"残差挂在 query 上"实现）
    F_t<-s = I + LayerNorm(MLP(I))
    """

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_kv = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.scale = d_model ** -0.5

    def forward(self, f_t, m_t, f_s, m_s):
        q = self.w_q(f_t)
        kv = self.w_kv(f_s)
        s = masked_softmax(q @ kv.transpose(1, 2) * self.scale, m_s.unsqueeze(1))
        i = self.norm(s @ kv + q)
        return (i + self.norm2(self.mlp(i))) * m_t.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Eq.(6) 共享编码器 φ_com
# --------------------------------------------------------------------------- #
class SharedEncoder(nn.Module):
    """φ_com：三模态共享权重。论文只给了名字，没给结构（默认共享 MLP）。"""

    def __init__(self, d_model: int, kind: str = "mlp", layers: int = 1,
                 n_heads: int = 4, ffn_mult: int = 4, dropout: float = 0.3):
        super().__init__()
        self.kind = kind
        if kind == "transformer":
            heads = math.gcd(d_model, max(1, n_heads))          # 保证 d 能整分头
            layer = nn.TransformerEncoderLayer(
                d_model, heads, d_model * ffn_mult, dropout,
                activation="gelu", batch_first=True, norm_first=True)
            self.net: nn.Module = nn.TransformerEncoder(layer, layers)
        else:
            self.net = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.kind == "transformer":
            h = self.net(x, src_key_padding_mask=~mask.bool())
        else:
            h = self.net(x)
        return h * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Eq.(7) 私有编码器 φ^uni_m
# --------------------------------------------------------------------------- #
class PrivateEncoder(nn.Module):
    """每模态一个私有编码器，同时用于 Eq.(27) 的循环一致性损失。"""

    def __init__(self, d_model: int, hidden_mult: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * hidden_mult), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * hidden_mult, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x)) * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Eq.(8)-(11) 模态特有分支的交叉注意力
# --------------------------------------------------------------------------- #
class CrossUniAttention(nn.Module):
    """R_{s->t} = softmax(Q_t K_s^T / sqrt(p)) V_s（论文用单头）。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

    def forward(self, f_t, m_t, f_s, m_s):
        q, k, v = self.w_q(f_t), self.w_k(f_s), self.w_v(f_s)
        a = masked_softmax(q @ k.transpose(1, 2) * self.scale, m_s.unsqueeze(1))
        return (a @ v) * m_t.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Eq.(15)-(18) Adaptive Masked Self-Attention
# --------------------------------------------------------------------------- #
class AMSA(nn.Module):
    """自适应掩码自注意力。

    Mask = Transform(Linear(X))：线性层把 X 映射到 (T, T) 掩码空间，
    掩码值 >= 0 置 0、< 0 置 -inf（Eq.15 原文）。
    多头切分对 d 不做整除要求（内部补零到 h * ceil(d/h)，输出再切回 d）。
    """

    def __init__(self, dim: int, n_heads: int, seq_len: int, dropout: float = 0.1,
                 learned_mask: bool = True):
        super().__init__()
        self.n_heads = max(1, int(n_heads))
        self.head_dim = math.ceil(dim / self.n_heads)
        self.inner = self.head_dim * self.n_heads
        self.pad = self.inner - dim
        self.qkv = nn.Linear(dim, 3 * self.inner)
        self.out = nn.Linear(self.inner, dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.mask_proj = nn.Linear(dim, seq_len) if learned_mask else None
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.qkv(x)                                           # (B,T,3*inner)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) * self.scale               # (B,H,T,T)

        if self.mask_proj is not None:                              # Eq.(15)
            m = self.mask_proj(x)                                   # (B,T,T)
            m = torch.where(m >= 0, torch.zeros_like(m),
                            torch.full_like(m, NEG_INF))
            scores = scores + m.unsqueeze(1)

        key_mask = mask[:, None, None, :].expand_as(scores)
        attn = masked_softmax(scores, key_mask)
        h = (attn @ v).transpose(1, 2).reshape(B, T, self.inner)
        h = self.out(h)
        return self.norm(self.drop(h) + x) * mask.unsqueeze(-1)     # 残差 + 掩码


# --------------------------------------------------------------------------- #
# Eq.(26) 私有解码器
# --------------------------------------------------------------------------- #
class Decoder(nn.Module):
    """F_rec = D_m(F^com_m ⊕ F^uni_m)。"""

    def __init__(self, d_in: int, d_out: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_out * 2, d_out))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(x) * mask.unsqueeze(-1)


class NoAMSA(nn.Module):
    """消融用：AMSA 退化为恒等（论文 TABLE V 的 "without AMSA"）。"""

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return x * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# 完整模型
# --------------------------------------------------------------------------- #
class MDKAT(nn.Module):
    """MDKAT 主模型。

    forward(batch) 返回
        {"logits": (B,3), "reg": (B,), "losses": {...}, "total": 标量}
    其中 losses 里逐项对应论文 Eq.(19)-(32)。
    """

    def __init__(self, cfg: MDKATConfig):
        super().__init__()
        self.cfg = cfg
        mods = tuple(cfg.modalities)
        d = cfg.d_model
        dim_of, ker_of = cfg.dim_of, cfg.kernel_of
        drp = cfg.dropout

        self.enc = nn.ModuleDict({m: ModalityEncoder(dim_of[m], d, ker_of[m], drp)
                                  for m in mods})
        if cfg.use_cff:
            self.cff = nn.ModuleDict({
                f"{t}|{s}": CFF(d, drp) for t in mods for s in mods if s != t})
            self.proj_dom = nn.ModuleDict({m: nn.Linear(2 * d, d) for m in mods})
        else:                                   # 消融：三模态直接拼接
            self.cff = nn.ModuleDict()
            self.proj_dom = nn.ModuleDict({m: nn.Linear(3 * d, d) for m in mods})
        self.shared = SharedEncoder(d, cfg.shared_encoder, cfg.n_shared_layers,
                                    cfg.n_heads, cfg.ffn_mult, drp)
        self.private = nn.ModuleDict({m: PrivateEncoder(d, 2, drp) for m in mods})
        self.cross = nn.ModuleDict({
            f"{t}|{s}": CrossUniAttention(d) for t in mods for s in mods if s != t})
        self.uni_proj = nn.ModuleDict({m: nn.Linear(2 * d, d) for m in mods})
        self.uni_drop = nn.ModuleDict({
            m: nn.Dropout(cfg.kt_dropout_of[m]) for m in mods})

        # 模态特有分支的 AMSA + 单模态 logit 头（Eq.23 的 FC）
        amsa = (lambda dim: AMSA(dim, cfg.n_heads, cfg.seq_len, drp, cfg.amsa_learned_mask)
                if cfg.use_amsa else NoAMSA())
        self.amsa_uni = nn.ModuleDict({m: amsa(d) for m in mods})
        self.uni_logit = nn.ModuleDict({m: nn.Linear(d, 1) for m in mods})

        # 模态无关分支的 AMSA（Eq.19）
        self.amsa_com = nn.ModuleDict({m: amsa(d) for m in mods})
        self.com_logit = nn.Linear(3 * d, 1)

        # 融合分支（Eq.30）
        self.amsa_final = nn.ModuleDict({m: amsa(2 * d) for m in mods})
        self.cls_head = nn.Linear(2 * d, cfg.num_classes)
        self.reg_head = nn.Linear(2 * d, 1)

        # 解码器（Eq.26）
        self.decoder = nn.ModuleDict({m: Decoder(2 * d, d, drp) for m in mods})

        self.register_buffer("cls_weight", torch.ones(cfg.num_classes))
        self.register_buffer("reg_calib_scale", torch.tensor(float(cfg.reg_calib_scale)))
        self.register_buffer("reg_calib_shift", torch.tensor(float(cfg.reg_calib_shift)))
        self.modalities = mods

    # ------------------------------------------------------------------ #
    def set_class_weight(self, weight: torch.Tensor) -> None:
        self.cls_weight = weight.to(self.cls_weight.device)

    def set_reg_calibration(self, scale: float, shift: float) -> None:
        """设置强度回归的线性校准参数（训练结束后在 valid 上拟合）。"""
        with torch.no_grad():
            self.reg_calib_scale.fill_(float(scale))
            self.reg_calib_shift.fill_(float(shift))

    def features(self, batch: dict) -> dict:
        """走到融合表示 z（Eq.30 之前），方便复用/解释。"""
        mods = self.modalities
        masks = {m: batch[f"{m}_mask"].float() for m in mods}

        Fm = {m: self.enc[m](batch[m].float(), masks[m]) for m in mods}          # Eq.(1)

        Fdom = {}                                                                # Eq.(2)-(5)
        for t in mods:
            if not self.cfg.use_cff:            # 消融：三模态直接拼接
                parts = [Fm[m] for m in mods]
            else:
                parts = [self.cff[f"{t}|{s}"](Fm[t], masks[t], Fm[s], masks[s])
                         for s in mods if s != t]
            Fdom[t] = self.proj_dom[t](torch.cat(parts, -1)) * masks[t].unsqueeze(-1)

        Fcom = {m: self.shared(Fdom[m], masks[m]) for m in mods}                  # Eq.(6)
        Funi = {m: self.private[m](Fm[m], masks[m]) for m in mods}                # Eq.(7)

        Runi = {}                                                                # Eq.(8)-(14)
        for t in mods:
            parts = [self.cross[f"{t}|{s}"](Funi[t], masks[t], Funi[s], masks[s])
                     for s in mods if s != t]
            r = self.uni_proj[t](torch.cat(parts, -1)) * masks[t].unsqueeze(-1)
            Runi[t] = self.uni_drop[t](r)                                        # KT dropout

        Zcom = {m: self.amsa_com[m](Fcom[m], masks[m]) for m in mods}             # Eq.(19)
        Zm = {m: masked_pool(self.amsa_final[m](
            torch.cat([Fcom[m], Runi[m]], -1), masks[m]), masks[m]) for m in mods}  # Eq.(30)
        z = torch.stack([Zm[m] for m in mods], 0).mean(0)
        return dict(masks=masks, Fm=Fm, Fdom=Fdom, Fcom=Fcom, Funi=Funi,
                    Runi=Runi, Zcom=Zcom, Zm=Zm, z=z)

    # ------------------------------------------------------------------ #
    def forward(self, batch: dict) -> dict:
        feat = self.features(batch)
        masks, Fm, Fdom = feat["masks"], feat["Fm"], feat["Fdom"]
        Fcom, Funi, Runi, Zcom, z = (feat["Fcom"], feat["Funi"], feat["Runi"],
                                     feat["Zcom"], feat["z"])
        mods = self.modalities

        logits = self.cls_head(z)
        reg = self.reg_head(z).squeeze(-1) * self.reg_calib_scale + self.reg_calib_shift
        out = {"logits": logits, "reg": reg, "feat": feat}

        if "label" not in batch:
            return out

        y_cls = batch["label"].long()
        y_reg = batch["regression"].float()
        losses: dict = {}

        # ---------------- Eq.(31) 主任务的预测损失 ----------------
        if self.cfg.reg_loss == "l1":
            l_reg = F.l1_loss(reg, y_reg)
        elif self.cfg.reg_loss == "huber":
            l_reg = F.smooth_l1_loss(reg, y_reg, beta=0.5)
        else:
            l_reg = F.mse_loss(reg, y_reg)
        l_cls = F.cross_entropy(logits, y_cls, weight=self.cls_weight.to(logits.device))
        losses["task_reg"] = l_reg
        losses["task_cls"] = l_cls
        losses["task"] = self.cfg.reg_weight * l_reg + self.cfg.cls_weight * l_cls

        # ---------------- Eq.(19)-(22) 模态无关损失 L_MI ----------------
        com_pred = self.com_logit(torch.cat(
            [masked_pool(Zcom[m], masks[m]) for m in mods], -1)).squeeze(-1)
        losses["com"] = F.mse_loss(com_pred, y_reg)
        zero = torch.zeros((), device=logits.device)
        losses["ka"] = self.ka_loss(Fdom, masks) if self.cfg.use_ka else zero
        losses["mi"] = losses["ka"] + losses["com"]

        # ---------------- Eq.(23)-(25) 模态特有损失 L_MS ----------------
        uni_logits = {m: self.uni_logit[m](
            masked_pool(self.amsa_uni[m](Runi[m], masks[m]), masks[m])).squeeze(-1)
            for m in mods}
        losses["uni"] = torch.stack(
            [F.mse_loss(uni_logits[m], y_reg) for m in mods]).mean()
        losses["kt"] = (torch.stack([
            F.mse_loss(uni_logits[a], uni_logits[b])
            for i, a in enumerate(mods) for b in mods[i + 1:]]).mean()
            if self.cfg.use_kt else zero)
        losses["ms"] = losses["uni"] + losses["kt"]

        # ---------------- Eq.(26)-(29) 解耦损失 L_dec ----------------
        Frec = {m: self.decoder[m](torch.cat([Fcom[m], Funi[m]], -1), masks[m])
                for m in mods}
        losses["rec"] = torch.stack(
            [masked_mse(Frec[m], Fm[m], masks[m]) for m in mods]).mean()
        losses["cyc"] = torch.stack(
            [masked_mse(self.private[m](Frec[m], masks[m]), Funi[m], masks[m])
             for m in mods]).mean()
        losses["sep"] = torch.stack([
            (F.cosine_similarity(Funi[m], Fcom[m], dim=-1) * masks[m]).sum()
            / masks[m].sum().clamp(min=1.0) for m in mods]).mean()
        losses["dec"] = losses["rec"] + losses["cyc"] + losses["sep"]

        # ---------------- Eq.(32) 总损失 ----------------
        cfg = self.cfg
        losses["total"] = (losses["task"] + cfg.alpha * losses["mi"]
                           + cfg.beta * losses["ms"] + cfg.gamma * losses["dec"])
        out["losses"] = losses
        out["uni_logits"] = uni_logits
        out["com_pred"] = com_pred
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def ka_loss(Fdom: dict, masks: dict) -> torch.Tensor:
        """Eq.(20)-(21)：跨模态交叉相关矩阵对角线趋近 1。

        C_{m1,m2} = F_m1 (F_m2)^T / (||F_m1||_F ||F_m2||_F + eps)，取对角线 i，
        L_KA = mean (1 - C_ii)^2（三组无序模态对，与原文按有序对求平均等价）。
        """
        mods = list(Fdom)
        terms = []
        for i, m1 in enumerate(mods):
            for m2 in mods[i + 1:]:
                a, b = Fdom[m1], Fdom[m2]
                na = a.flatten(1).norm(dim=1).clamp(min=EPS)
                nb = b.flatten(1).norm(dim=1).clamp(min=EPS)
                c = (a @ b.transpose(1, 2)) / (na * nb)[:, None, None]
                diag = c.diagonal(dim1=1, dim2=2)                    # (B,T)
                valid = masks[m1] * masks[m2]
                terms.append((((1.0 - diag) ** 2) * valid).sum()
                             / valid.sum().clamp(min=1.0))
        return torch.stack(terms).mean()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg: MDKATConfig) -> MDKAT:
    return MDKAT(cfg)
