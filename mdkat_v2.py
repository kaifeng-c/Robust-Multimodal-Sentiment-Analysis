"""MDKAT variants with optional gating, missing-aware losses and ordinal regression."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MDKATConfig
from mdkat import (EPS, NEG_INF, MDKAT, masked_mse, masked_pool)   # 复用论文版积木


# --------------------------------------------------------------------------- #
# A. 可用性感知门控
# --------------------------------------------------------------------------- #
class AvailabilityGate(nn.Module):
    """按模态可用性给三模态打分并加权聚合；整模态缺失时权重强制为 0。"""

    def __init__(self, n_mods: int, hidden: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.bias = nn.Parameter(torch.zeros(n_mods))       # 模态先验（语言通常更强）

    def forward(self, reps: dict, masks: dict, Fdom: dict):
        mods = list(reps)
        feats = []
        for m in mods:
            r = masks[m].mean(dim=1)                                     # (B,) 有效比例
            mag = ((Fdom[m].abs().sum(-1) * masks[m]).sum(1)
                   / masks[m].sum(1).clamp(min=1.0))                     # (B,) 平均幅度
            feats.append(torch.stack([r, torch.log1p(mag), r * torch.log1p(mag)], -1))
        f = torch.stack(feats, dim=1)                                    # (B, M, 3)
        logits = self.mlp(f).squeeze(-1) + self.bias                     # (B, M)
        logits = logits.masked_fill(f[..., 0] <= 0, NEG_INF)             # 全缺 -> 0 权重
        all_neg = torch.isinf(logits).all(dim=1, keepdim=True)
        logits = torch.where(all_neg, torch.zeros_like(logits), logits)  # 全缺时退回均匀
        w = torch.softmax(logits, dim=1)
        z = sum(w[:, i:i + 1] * reps[m] for i, m in enumerate(mods))
        return z, w


# --------------------------------------------------------------------------- #
# B. 注意力共有域
# --------------------------------------------------------------------------- #
class CommonAttentionSpace(nn.Module):
    """K 个可学习 latent 把三模态 F^dom 聚合到共享子空间，再回读给每个模态。

    C = Norm(Latent + MHA(Q=Latent, K=V=concat_m(F^dom_m + 模态嵌入)))     (B,K,d)
    F^sh_m = F^dom_m + Norm(MHA(Q=F^dom_m, K=V=C))                        (B,T,d)
    """

    def __init__(self, d_model: int, n_heads: int, n_latents: int, dropout: float):
        super().__init__()
        heads = math.gcd(d_model, max(1, n_heads))       # MHA 要求 d 能被头数整除
        self.latents = nn.Parameter(torch.zeros(1, n_latents, d_model))
        nn.init.normal_(self.latents, std=0.02)
        self.mod_emb = nn.Parameter(torch.zeros(3, d_model))
        nn.init.normal_(self.mod_emb, std=0.02)
        self.to_common = nn.MultiheadAttention(d_model, heads, dropout=dropout,
                                               batch_first=True)
        self.from_common = nn.MultiheadAttention(d_model, heads, dropout=dropout,
                                                 batch_first=True)
        self.norm_c = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)

    def forward(self, Fdom: dict, masks: dict):
        mods = list(Fdom)
        kv = torch.cat([Fdom[m] + self.mod_emb[i] for i, m in enumerate(mods)], dim=1)
        pad = torch.cat([masks[m] < 0.5 for m in mods], dim=1)           # True = 忽略
        all_pad = pad.all(dim=1, keepdim=True)
        pad = torch.where(all_pad, torch.zeros_like(pad), pad)           # 避免全 -inf
        q = self.latents.expand(kv.size(0), -1, -1)
        c, _ = self.to_common(q, kv, kv, key_padding_mask=pad)
        common = self.norm_c(q + c)                                      # (B,K,d)
        shared = {}
        for i, m in enumerate(mods):
            h, _ = self.from_common(Fdom[m], common, common)
            shared[m] = (Fdom[m] + self.norm_m(h)) * masks[m].unsqueeze(-1)
        return common, shared


# --------------------------------------------------------------------------- #
# D. 层级极性/中性解耦头
# --------------------------------------------------------------------------- #
class HierarchicalHead(nn.Module):
    """三分类 = 「中性 vs 非中性」+「非中性里 正 vs 负」，在对数域合成。

    logP(neu) = logσ(l_neu)
    logP(pos) = logσ(-l_neu) + logσ(l_pos)
    logP(neg) = logσ(-l_neu) + logσ(-l_pos)
    """

    def __init__(self, d_in: int, num_classes: int = 3):
        super().__init__()
        assert num_classes == 3, "层级头按三分类设计（负/中/正）"
        self.neu = nn.Linear(d_in, 1)
        self.pol = nn.Linear(d_in, 1)

    def forward(self, z: torch.Tensor):
        l_neu = self.neu(z).squeeze(-1)
        l_pos = self.pol(z).squeeze(-1)
        lp_neu = F.logsigmoid(l_neu)
        lp_non = F.logsigmoid(-l_neu)
        logits = torch.stack([lp_non + F.logsigmoid(-l_pos), lp_neu,
                              lp_non + F.logsigmoid(l_pos)], dim=-1)
        return logits, l_neu, l_pos


# --------------------------------------------------------------------------- #
# 主模型
# --------------------------------------------------------------------------- #
class MDKATv2(MDKAT):
    """在论文版基础上加开关；所有开关关闭时与 MDKAT 逐位等价。"""

    def __init__(self, cfg: MDKATConfig):
        super().__init__(cfg)
        self.cfg = cfg
        mods = tuple(cfg.modalities)
        d = cfg.d_model
        if self._flag("use_avail_gate"):
            self.avail_gate = AvailabilityGate(len(mods), cfg.gate_hidden)
        if self._flag("use_common_attn"):
            self.common = CommonAttentionSpace(d, cfg.n_heads, cfg.n_latents, cfg.dropout)
        if self._flag("use_hier_head"):
            self.hier_head = HierarchicalHead(2 * d, cfg.num_classes)
        if self._flag("use_uncertainty"):
            self.log_sigma = nn.Parameter(torch.zeros(4))    # task / mi / ms / dec
        if getattr(cfg, "reg_head", "linear") == "ordinal":
            # 7 档情感强度分词：中心点 -3..3，序数回归（预测分布再取期望）
            self.ord_head = nn.Linear(2 * d, cfg.n_bins)
            self.register_buffer("bin_centers", torch.linspace(-3.0, 3.0, cfg.n_bins))

    def _flag(self, name: str) -> bool:
        return bool(getattr(self.cfg, name, False))

    # ------------------------------------------------------------------ #
    def features(self, batch: dict) -> dict:
        mods = self.modalities
        cfg = self.cfg
        masks = {m: batch[f"{m}_mask"].float() for m in mods}
        Fm = {m: self.enc[m](batch[m].float(), masks[m]) for m in mods}      # Eq.(1)

        Fdom = {}                                                            # Eq.(2)-(5)
        for t in mods:
            if not cfg.use_cff:
                parts = [Fm[m] for m in mods]
            else:
                parts = [self.cff[f"{t}|{s}"](Fm[t], masks[t], Fm[s], masks[s])
                         for s in mods if s != t]
            Fdom[t] = self.proj_dom[t](torch.cat(parts, -1)) * masks[t].unsqueeze(-1)

        common_tokens = None
        if self._flag("use_common_attn"):                                    # B：注意力共有域
            common_tokens, Fcom = self.common(Fdom, masks)
        else:
            Fcom = {m: self.shared(Fdom[m], masks[m]) for m in mods}         # Eq.(6)
        Funi = {m: self.private[m](Fm[m], masks[m]) for m in mods}           # Eq.(7)

        Runi = {}                                                            # Eq.(8)-(14)
        for t in mods:
            parts = [self.cross[f"{t}|{s}"](Funi[t], masks[t], Funi[s], masks[s])
                     for s in mods if s != t]
            r = self.uni_proj[t](torch.cat(parts, -1)) * masks[t].unsqueeze(-1)
            Runi[t] = self.uni_drop[t](r)

        Zcom = {m: self.amsa_com[m](Fcom[m], masks[m]) for m in mods}         # Eq.(19)
        Zm = {m: masked_pool(self.amsa_final[m](
            torch.cat([Fcom[m], Runi[m]], -1), masks[m]), masks[m]) for m in mods}
        if self._flag("use_avail_gate"):                                     # A：门控聚合
            z, gate_w = self.avail_gate(Zm, masks, Fdom)
        else:
            z = torch.stack([Zm[m] for m in mods], 0).mean(0)
            gate_w = None
        return dict(masks=masks, Fm=Fm, Fdom=Fdom, Fcom=Fcom, Funi=Funi, Runi=Runi,
                    Zcom=Zcom, Zm=Zm, z=z, gate_w=gate_w, common_tokens=common_tokens)

    # ------------------------------------------------------------------ #
    def forward(self, batch: dict) -> dict:
        feat = self.features(batch)
        masks, Fm, Fdom = feat["masks"], feat["Fm"], feat["Fdom"]
        Fcom, Funi, Runi, Zcom, z = (feat["Fcom"], feat["Funi"], feat["Runi"],
                                     feat["Zcom"], feat["z"])
        mods = self.modalities
        cfg = self.cfg
        zero = torch.zeros((), device=z.device)

        if self._flag("use_hier_head"):                                      # D：层级头
            logits, l_neu, l_pos = self.hier_head(z)
        else:
            logits, l_neu, l_pos = self.cls_head(z), None, None
        if getattr(cfg, "reg_head", "linear") == "ordinal":
            self._ord_logits = self.ord_head(z)
            reg_raw = (self._ord_logits.softmax(-1) * self.bin_centers).sum(-1)
        else:
            self._ord_logits = None
            reg_raw = self.reg_head(z).squeeze(-1)
        reg = reg_raw * self.reg_calib_scale + self.reg_calib_shift
        out = {"logits": logits, "reg": reg, "feat": feat}
        if "label" not in batch:
            return out

        y_cls = batch["label"].long()
        y_reg = batch["regression"].float()
        losses: dict = {}

        # ---------------- Eq.(31) 主任务 ----------------
        if cfg.reg_loss == "l1":
            l_reg = F.l1_loss(reg, y_reg)
        elif cfg.reg_loss == "huber":
            l_reg = F.smooth_l1_loss(reg, y_reg, beta=0.5)
        else:
            l_reg = F.mse_loss(reg, y_reg)
        l_cls = F.cross_entropy(logits, y_cls, weight=self.cls_weight.to(logits.device))
        losses["task_reg"], losses["task_cls"] = l_reg, l_cls
        l_task = cfg.reg_weight * l_reg + cfg.cls_weight * l_cls
        if getattr(cfg, "reg_head", "linear") == "ordinal":
            centers = self.bin_centers
            bins = (y_reg.unsqueeze(1) - centers.unsqueeze(0)).abs().argmin(dim=1)
            l_ord = F.cross_entropy(self._ord_logits, bins)
            losses["ord_ce"] = l_ord
            l_task = l_task + cfg.ord_ce_weight * l_ord
        if l_neu is not None:                                                # D 的辅助 BCE
            bce_neu = F.binary_cross_entropy_with_logits(l_neu, (y_cls == 1).float())
            keep = y_cls != 1
            bce_pol = (F.binary_cross_entropy_with_logits(
                l_pos[keep], (y_cls[keep] == 2).float()) if bool(keep.any()) else zero)
            losses["hier_neu"], losses["hier_pol"] = bce_neu, bce_pol
            l_task = l_task + cfg.hier_weight * (bce_neu + bce_pol)
        losses["task"] = l_task

        # ---------------- Eq.(19)-(22) L_MI ----------------
        com_pred = self.com_logit(torch.cat(
            [masked_pool(Zcom[m], masks[m]) for m in mods], -1)).squeeze(-1)
        losses["com"] = F.mse_loss(com_pred, y_reg)
        ka_on = cfg.use_ka and (not self._flag("use_common_attn") or cfg.ka_with_common)
        losses["ka"] = self.ka_loss(Fdom, masks) if ka_on else zero
        if self._flag("use_common_attn"):                                    # B 的两个损失
            losses["common"] = self.common_loss(Fcom, masks)
            losses["orth"] = self.orth_loss(Fcom, Funi, masks)
        else:
            losses["common"] = losses["orth"] = zero
        losses["mi"] = losses["ka"] + losses["com"] + losses["common"]

        # ---------------- Eq.(23)-(25) L_MS ----------------
        uni_logits = {m: self.uni_logit[m](
            masked_pool(self.amsa_uni[m](Runi[m], masks[m]), masks[m])).squeeze(-1)
            for m in mods}
        avail = {m: masks[m].mean(dim=1) for m in mods}
        if self._flag("use_miss_aware_aux"):                                 # C：缺失感知
            num = sum((((uni_logits[m] - y_reg) ** 2) * avail[m]).sum() for m in mods)
            den = sum(avail[m].sum() for m in mods).clamp(min=1.0) * len(mods)
            losses["uni"] = num / den
            terms = []
            for i, a in enumerate(mods):
                for b in mods[i + 1:]:
                    w = avail[a] * avail[b]
                    terms.append((((uni_logits[a] - uni_logits[b]) ** 2) * w).sum()
                                 / w.sum().clamp(min=1.0))
            losses["kt"] = torch.stack(terms).mean()
        else:
            losses["uni"] = torch.stack(
                [F.mse_loss(uni_logits[m], y_reg) for m in mods]).mean()
            losses["kt"] = (torch.stack([
                F.mse_loss(uni_logits[a], uni_logits[b])
                for i, a in enumerate(mods) for b in mods[i + 1:]]).mean()
                if cfg.use_kt else zero)
        losses["ms"] = losses["uni"] + losses["kt"]

        # ---------------- Eq.(26)-(29) L_dec ----------------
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
        losses["dec"] = losses["rec"] + losses["cyc"] + losses["sep"] + losses["orth"]

        # ---------------- Eq.(32) 总损失（E：不确定性自动加权）----------------
        if self._flag("use_uncertainty"):
            parts = torch.stack([losses["task"], losses["mi"], losses["ms"], losses["dec"]])
            losses["total"] = (torch.exp(-self.log_sigma) * parts + self.log_sigma).sum()
            losses["sigma"] = torch.exp(self.log_sigma).detach().mean()
        else:
            losses["total"] = (losses["task"] + cfg.alpha * losses["mi"]
                               + cfg.beta * losses["ms"] + cfg.gamma * losses["dec"])
        out["losses"] = losses
        out["uni_logits"] = uni_logits
        out["com_pred"] = com_pred
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def common_loss(Fcom: dict, masks: dict) -> torch.Tensor:
        """共有域跨模态对齐：不同模态读回的共享成分应落在同一位置语义上。"""
        mods = list(Fcom)
        terms = [masked_mse(Fcom[a], Fcom[b], masks[a] * masks[b])
                 for i, a in enumerate(mods) for b in mods[i + 1:]]
        return torch.stack(terms).mean()

    @staticmethod
    def orth_loss(Fcom: dict, Funi: dict, masks: dict) -> torch.Tensor:
        """共有域与私有域正交：|cos(F^sh_m, F^uni_m)| 越小越好。"""
        terms = []
        for m in Fcom:
            cs = F.cosine_similarity(Fcom[m], Funi[m], dim=-1).abs()
            terms.append((cs * masks[m]).sum() / masks[m].sum().clamp(min=1.0))
        return torch.stack(terms).mean()


def build_model(cfg: MDKATConfig) -> MDKATv2:
    return MDKATv2(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
