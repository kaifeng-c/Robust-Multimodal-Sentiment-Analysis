"""Training, validation selection and affine calibration."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from engine import build_optimizer, build_scheduler, set_seed
from metrics_full import full_metrics

try:
    from tqdm.auto import tqdm as _tqdm

    def progress(it, **kw):
        kw.setdefault("disable", None)
        kw.setdefault("ncols", 100)
        return _tqdm(it, **kw)
except ImportError:
    def progress(it, **kw):
        return it


@torch.no_grad()
def evaluate(model, loader, cfg, device, has_reg: bool) -> dict:
    """一次前向给出全部分类/回归指标。"""
    model.eval()
    use_amp = cfg.amp and device.type == "cuda"
    P, Y, R, RP = [], [], [], []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(batch)
        P.append(out["logits"].float().cpu().numpy())
        Y.append(batch["label"].cpu().numpy())
        if has_reg:
            R.append(batch["regression"].cpu().numpy())
            RP.append(out["reg"].float().cpu().numpy().reshape(-1))
    y_pred = np.concatenate(P).argmax(1)
    y_true = np.concatenate(Y)
    m = full_metrics(y_true, y_pred, cfg.num_classes,
                     np.concatenate(R) if has_reg else None,
                     np.concatenate(RP) if has_reg else None)
    return {"metrics": m, "preds": y_pred, "labels": y_true}


def make_logger(path: Path):
    fh = path.open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        fh.write(msg + "\n")
        fh.flush()
    return log, fh


def _mdkat(model):
    """取到被包装的 MDKAT 本体（online 流程用的是 MDKATModel 包装层）。"""
    return model.net if hasattr(model, "net") else model


@torch.no_grad()
def fit_reg_calibration(model, loader, cfg, device,
                        n_scale: int = 61, n_shift: int = 31):
    """在 valid 上拟合强度回归的线性校准 y ≈ scale*pred + shift，使 MAE 最小。

    只动 2 个参数、只用 valid（不碰 test），是单调变换，因此 Pearson 不变；
    MDKAT 的强度预测存在系统性过离散，这一步在现有实验里能拿回 ~0.05 MAE。
    """
    net = _mdkat(model)
    model.eval()
    use_amp = cfg.amp and device.type == "cuda"
    old = (float(net.reg_calib_scale), float(net.reg_calib_shift))
    net.set_reg_calibration(1.0, 0.0)          # 先取未校准的原始输出
    P, Y = [], []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(batch)
        P.append(out["reg"].float().cpu().numpy().reshape(-1))
        Y.append(batch["regression"].cpu().numpy())
    net.set_reg_calibration(*old)
    p, y = np.concatenate(P), np.concatenate(Y)
    best = (1.0, 0.0, float(np.abs(p - y).mean()))
    for a in np.linspace(0.4, 1.6, n_scale):
        for b in np.linspace(-0.3, 0.3, n_shift):
            v = float(np.abs(a * p + b - y).mean())
            if v < best[2]:
                best = (float(a), float(b), v)
    return best[0], best[1], best[2]


def train_one_seed(cfg, seed: int, train_src, eval_loaders: dict, device,
                   model_factory, out_dir: Path) -> dict:
    """训练一个种子，返回 best checkpoint 的 valid/test 指标与训练历史。"""
    set_seed(seed)
    rng = random.Random(1000 + seed)
    has_reg = bool(cfg.regression)

    out_dir.mkdir(parents=True, exist_ok=True)
    log, log_fh = make_logger(out_dir / f"{cfg.tag}_seed{seed}.log")
    model = model_factory().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss()
    mse = nn.functional.mse_loss
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = max(1, train_src.n // cfg.batch_size)
    scheduler = build_scheduler(optimizer, steps_per_epoch * cfg.epochs, cfg.warmup_ratio)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and cfg.scaler)
    log(f"[{cfg.tag} seed{seed}] 模型={cfg.model} params={n_params/1e6:.3f}M  "
        f"train={train_src.n}  steps/epoch={steps_per_epoch}  "
        f"注入比例∈{cfg.frac_range}  缺失率∈{cfg.rate_range}")
    if cfg.model == "mdkat":
        log(f"  MDKAT: d_model={cfg.d_model} heads={cfg.n_heads} "
            f"卷积核={cfg.conv_kernels} φcom={cfg.shared_encoder} dropout={cfg.dropout} "
            f"KT-dropout={cfg.kt_dropout}  α={cfg.alpha} β={cfg.beta} γ={cfg.gamma} "
            f"cls_w={cfg.cls_weight}")

    best = {"score": -1e9, "epoch": -1, "valid": None}
    history, states, bad = [], [], 0
    ckpt = out_dir / f"{cfg.tag}_seed{seed}.pt"
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        frac = rng.uniform(*cfg.frac_range)            # 本 epoch 的注入样本比例
        order = rng.sample(range(train_src.n), train_src.n)
        model.train()
        tot, n = 0.0, 0
        parts: dict = {}
        for start in progress(range(0, train_src.n, cfg.batch_size),
                              desc=f"epoch {epoch}/{cfg.epochs} inj={frac:.0%}", leave=False):
            idx = order[start:start + cfg.batch_size]
            if len(idx) < 2:
                continue
            batch = train_src.batch(idx, frac, rng, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(batch)
                if "losses" in out and "total" in out["losses"]:
                    loss = out["losses"]["total"]              # MDKAT 自带总损失
                    for k in ("task", "mi", "ms", "dec", "ka", "com", "uni", "kt",
                              "rec", "cyc", "sep"):
                        if k in out["losses"]:
                            parts[k] = parts.get(k, 0.0) + float(out["losses"][k].detach()) * len(idx)
                else:                                          # 原骨干分支，行为不变
                    loss = criterion(out["logits"], batch["label"])
                    if has_reg:
                        loss = loss + cfg.reg_loss_w * mse(out["reg"], batch["regression"])
            if scaler.is_enabled():
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                if cfg.grad_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before      # 被跳过时不推进调度器
            else:
                loss.backward()
                if cfg.grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                stepped = True
            if stepped:
                scheduler.step()
            tot += float(loss.detach()) * len(idx)
            n += len(idx)

        va = evaluate(model, eval_loaders["valid"], cfg, device, has_reg)
        m = va["metrics"]
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "inj_frac": frac,
                        **{f"L_{k}": v / max(n, 1) for k, v in parts.items()}, **m})
        states.append((epoch, {k: v for k, v in m.items() if isinstance(v, (int, float))},
                       {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
        reg_txt = (f" mae={m['mae']:.4f} pearson={m['pearson']:.4f}" if "mae" in m else "")
        aux = " ".join(f"{k}={parts[k]/max(n,1):.3f}" for k in ("task", "mi", "ms", "dec"))
        log(f"  epoch {epoch:3d} loss={tot/max(n,1):.4f} inj={frac:.0%} "
            f"valid acc={m['acc']:.4f} wF1={m['weighted_f1']:.4f} mF1={m['macro_f1']:.4f}"
            f" neuR={m['recall_neutral']:.4f} acc2={m['acc2']:.4f}{reg_txt}"
            f" lr={optimizer.param_groups[0]['lr']:.2e} | {aux}")

        score = -float(m[cfg.monitor]) if cfg.monitor == "mae" else float(m[cfg.monitor])
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "valid": m}
            bad = 0
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                        "mdkat_config": cfg.mdkat_config().to_dict(),
                        "model_name": cfg.model, "epoch": epoch, "valid": m,
                        "multi_task_regression": has_reg, "data": cfg.data,
                        "online_inject": dict(frac_range=list(cfg.frac_range),
                                              rate_range=list(cfg.rate_range))}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"  early stop @ epoch {epoch}（best epoch {best['epoch']}）")
                break

    # ---------------- 选轮次：mae_cw = WACC 不降的前提下 MAE 最小 ----------------
    if cfg.select == "mae_cw" and states:
        wmax = max(s[1]["wacc"] for s in states)
        elig = [s for s in states if s[1]["wacc"] >= wmax - cfg.wacc_tol]
        epoch_sel, m_sel, sd_sel = min(elig, key=lambda s: s[1]["mae"])
        log(f"  选轮次 mae_cw：WACC 最优 {wmax:.4f}，容差 {cfg.wacc_tol}，"
            f"共 {len(elig)} 个候选 -> epoch {epoch_sel}"
            f"（valid wacc={m_sel['wacc']:.4f} mae={m_sel['mae']:.4f}）")
    else:
        epoch_sel = best["epoch"]
        sd_sel = next(s[2] for s in states if s[0] == epoch_sel)
    model.load_state_dict(sd_sel)

    # ---------------- 强度回归校准（只用 valid）----------------
    calib = (1.0, 0.0, float("nan"))
    if cfg.calibrate:
        calib = fit_reg_calibration(model, eval_loaders["valid"], cfg, device)
        _mdkat(model).set_reg_calibration(calib[0], calib[1])
        log(f"  强度校准（valid 拟合）：scale={calib[0]:.3f} shift={calib[1]:+.3f}"
            f" -> valid MAE={calib[2]:.4f}")

    valid = evaluate(model, eval_loaders["valid"], cfg, device, has_reg)["metrics"]
    test = evaluate(model, eval_loaders["test"], cfg, device, has_reg)["metrics"]
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                "mdkat_config": cfg.mdkat_config().to_dict(),
                "model_name": cfg.model, "epoch": epoch_sel, "valid": valid,
                "multi_task_regression": has_reg, "data": cfg.data,
                "select": cfg.select, "wacc_tol": cfg.wacc_tol,
                "reg_calib": dict(scale=calib[0], shift=calib[1]),
                "online_inject": dict(frac_range=list(cfg.frac_range),
                                      rate_range=list(cfg.rate_range))}, ckpt)
    log(f"  [选中 epoch {epoch_sel}] valid acc={valid['acc']:.4f} "
        f"wF1={valid['weighted_f1']:.4f} neuR={valid['recall_neutral']:.4f}"
        + (f" mae={valid['mae']:.4f} r={valid['pearson']:.4f}" if has_reg else "")
        + f" | test acc={test['acc']:.4f} wF1={test['weighted_f1']:.4f} "
        f"mF1={test['macro_f1']:.4f} neuR={test['recall_neutral']:.4f} "
        f"acc2={test['acc2']:.4f}"
        + (f" mae={test['mae']:.4f} pearson={test['pearson']:.4f}" if has_reg else ""))
    log_fh.close()
    return dict(seed=seed, best_epoch=epoch_sel, valid=valid, test=test,
                history=history, seconds=time.time() - t0, n_train=train_src.n,
                n_params=n_params, reg_calib=dict(scale=calib[0], shift=calib[1]))
