"""Train MDKAT with online missing-modality augmentation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_config import RunConfig                                      # noqa: E402
from data_online import (MODALITIES, OnlineAugmenter, OnlineTrainSource,   # noqa: E402
                         build_eval_loader, compute_stats, load_splits, make_text_encoder)
from models import build_model                                        # noqa: E402
from trainer import train_one_seed                                    # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RunConfig.data))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(RunConfig.seeds))
    ap.add_argument("--frac-range", type=float, nargs=2, default=list(RunConfig.frac_range),
                    help="每个 epoch 被注入样本的比例区间")
    ap.add_argument("--rate-range", type=float, nargs=2, default=list(RunConfig.rate_range),
                    help="每条被注入样本的缺失率区间")
    ap.add_argument("--d-model", type=int, default=RunConfig.d_model)
    ap.add_argument("--n-heads", type=int, default=RunConfig.n_heads)
    ap.add_argument("--dropout", type=float, default=RunConfig.dropout)
    ap.add_argument("--shared-encoder", default=RunConfig.shared_encoder,
                    choices=["mlp", "transformer"])
    ap.add_argument("--alpha", type=float, default=RunConfig.alpha)
    ap.add_argument("--beta", type=float, default=RunConfig.beta)
    ap.add_argument("--gamma", type=float, default=RunConfig.gamma)
    ap.add_argument("--cls-weight", type=float, default=RunConfig.cls_weight)
    ap.add_argument("--reg-weight", type=float, default=RunConfig.reg_weight,
                    help="主任务里回归 MSE 的权重（默认 1.0）")
    ap.add_argument("--reg-loss", default=RunConfig.reg_loss,
                    choices=["mse", "l1", "huber"],
                    help="主任务回归损失：mse=论文口径；l1=直接优化 MAE")
    ap.add_argument("--select", default=RunConfig.select,
                    choices=["monitor", "mae_cw"],
                    help="选轮次规则：monitor=按监控指标；mae_cw=WACC 不降的前提下 MAE 最小")
    ap.add_argument("--wacc-tol", type=float, default=RunConfig.wacc_tol,
                    help="mae_cw 允许的 WACC 下降幅度（默认 0.01）")
    ap.add_argument("--calibrate", action="store_true",
                    help="训练后在 valid 上拟合强度回归的线性校准（只动 scale/shift）")
    ap.add_argument("--epochs", type=int, default=RunConfig.epochs)
    ap.add_argument("--patience", type=int, default=RunConfig.patience)
    ap.add_argument("--monitor", default=RunConfig.monitor,
                    help="选模型/早停用的验证指标：acc / weighted_f1 / macro_f1 / wacc / mae")
    ap.add_argument("--batch-size", type=int, default=RunConfig.batch_size)
    ap.add_argument("--lr", type=float, default=RunConfig.lr)
    ap.add_argument("--weight-decay", type=float, default=RunConfig.weight_decay)
    ap.add_argument("--no-regression", action="store_true",
                    help="关闭情感强度回归（默认开启，用于报告 MAE/Pearson）")
    ap.add_argument("--reg-loss-w", type=float, default=RunConfig.reg_loss_w)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-scaler", action="store_true")
    ap.add_argument("--no-cff", action="store_true", help="消融：去掉 CFF")
    ap.add_argument("--no-amsa", action="store_true", help="消融：去掉 AMSA")
    ap.add_argument("--no-ka", action="store_true", help="消融：去掉 L_KA")
    ap.add_argument("--no-kt", action="store_true", help="消融：去掉 L_KT")
    # ---------------- MDKAT_v2 扩展开关（默认全关 = 论文复现版）----------------
    ap.add_argument("--common-attn", action="store_true",
                    help="B 注意力共有域：latent 跨模态注意力 + 共享/私有正交")
    ap.add_argument("--n-latents", type=int, default=RunConfig.n_latents)
    ap.add_argument("--ka-with-common", action="store_true",
                    help="开了共有域后仍保留论文的 L_KA（默认关闭以避免重复对齐）")
    ap.add_argument("--hier-head", action="store_true",
                    help="D 层级极性/中性解耦头（提升中性召回）")
    ap.add_argument("--hier-weight", type=float, default=RunConfig.hier_weight)
    ap.add_argument("--uncertainty", action="store_true",
                    help="E 不确定性自动损失加权（替代固定 α/β/γ）")
    ap.add_argument("--ord-ce-weight", type=float, default=RunConfig.ord_ce_weight)
    ap.add_argument("--tag", default=RunConfig.tag)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    cfg = RunConfig(
        data=args.data, frac_range=tuple(args.frac_range),
        rate_range=tuple(args.rate_range), d_model=args.d_model,
        n_heads=args.n_heads, dropout=args.dropout,
        shared_encoder=args.shared_encoder, alpha=args.alpha, beta=args.beta,
        gamma=args.gamma, cls_weight=args.cls_weight, epochs=args.epochs,
        reg_weight=args.reg_weight, select=args.select, wacc_tol=args.wacc_tol,
        calibrate=args.calibrate, reg_loss=args.reg_loss,
        patience=args.patience, monitor=args.monitor, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay, regression=not args.no_regression,
        reg_loss_w=args.reg_loss_w, amp=not args.no_amp, scaler=not args.no_scaler,
        use_cff=not args.no_cff, use_amsa=not args.no_amsa,
        use_ka=not args.no_ka, use_kt=not args.no_kt,
        use_common_attn=args.common_attn,
        n_latents=args.n_latents, ka_with_common=args.ka_with_common,
        use_hier_head=args.hier_head,
        hier_weight=args.hier_weight, use_uncertainty=args.uncertainty,
        ord_ce_weight=args.ord_ce_weight,
        seeds=tuple(args.seeds), tag=args.tag, max_train=args.max_train,
    )
    if args.smoke:
        cfg.epochs, cfg.patience, cfg.max_train = 2, 99, 400

    train_config(cfg, device, ROOT)


def train_config(cfg, device, root):
    print(f"device={device}\n  数据={cfg.data}\n  模型={cfg.model}  d_model={cfg.d_model}  "
          f"回归头={'开' if cfg.regression else '关'}  注入比例∈{cfg.frac_range}  "
          f"缺失率∈{cfg.rate_range}  epochs={cfg.epochs}  监控指标={cfg.monitor}", flush=True)
    v2 = [name for name, on in (("门控聚合", cfg.use_avail_gate),
                                ("注意力共有域", cfg.use_common_attn),
                                ("缺失感知辅助损失", cfg.use_miss_aware_aux),
                                ("层级极性头", cfg.use_hier_head),
                                ("不确定性加权", cfg.use_uncertainty)) if on]
    print("  MDKAT_v2 开关：" + ("、".join(v2) if v2 else "全部关闭（= 论文复现版）"),
          flush=True)

    splits = load_splits(cfg.data)
    cfg.input_dims = tuple(splits["train"][m].shape[-1] for m in MODALITIES)
    stats = compute_stats(splits["train"], MODALITIES)
    encode_text = make_text_encoder(device)
    aug = OnlineAugmenter(cfg.rate_range, cfg.min_keep, encode_text)
    train_src = OnlineTrainSource(splits["train"], stats, aug, MODALITIES,
                                  cfg.max_train, cfg.regression)
    eval_loaders = {
        name: build_eval_loader(splits[name], stats, cfg.batch_size, MODALITIES,
                                cfg.regression)
        for name in ("valid", "test")
    }
    model_factory = lambda: build_model(cfg, cfg.regression)     # noqa: E731

    runs = [train_one_seed(cfg, seed, train_src, eval_loaders, device, model_factory,
                           root / "runs") for seed in cfg.seeds]

    keys = ["acc", "weighted_f1", "macro_f1", "wacc", "recall_neutral", "acc2"] + (
        ["mae", "pearson", "recall_negative", "recall_positive"] if cfg.regression else [])
    agg = {k: dict(mean=float(np.mean([r["test"][k] for r in runs])),
                   std=float(np.std([r["test"][k] for r in runs])),
                   values=[r["test"][k] for r in runs]) for k in keys}
    payload = dict(config=cfg.to_dict(), runs=runs, aggregate=agg,
                   data_info=dict(path=cfg.data, n_train=train_src.n,
                                  n_valid=len(splits["valid"]["id"]),
                                  n_test=len(splits["test"]["id"])))
    out = root / "results" / f"{cfg.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[{cfg.tag}] test 指标（{len(runs)} 个种子，mean±std）")
    print(f"  分类：ACC={agg['acc']['mean']:.4f}±{agg['acc']['std']:.4f}  "
          f"weighted-F1={agg['weighted_f1']['mean']:.4f}±{agg['weighted_f1']['std']:.4f}  "
          f"macro-F1={agg['macro_f1']['mean']:.4f}±{agg['macro_f1']['std']:.4f}  "
          f"中性召回={agg['recall_neutral']['mean']:.4f}±{agg['recall_neutral']['std']:.4f}")
    print(f"  二分类口径 ACC2={agg['acc2']['mean']:.4f}±{agg['acc2']['std']:.4f}"
          f"（正分与非正分）")
    if cfg.regression:
        print(f"  回归：MAE={agg['mae']['mean']:.4f}±{agg['mae']['std']:.4f}  "
              f"Pearson={agg['pearson']['mean']:.4f}±{agg['pearson']['std']:.4f}")
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()


