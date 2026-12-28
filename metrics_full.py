"""统一评价指标（项目口径）—— 自 online_aug/metrics_full.py 原样复制。

分类任务（情感极性）：Accuracy、macro-F1、**weighted-F1**、逐类 precision/recall
回归任务（情感强度）：MAE、Pearson 相关系数
"""
from __future__ import annotations

import numpy as np


def classification_metrics(y_true, y_pred, num_classes: int = 3) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    eps = 1e-12
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)   # cm[true, pred]
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    acc = float((y_true == y_pred).mean())
    recalls, precisions, f1s, support = [], [], [], []
    for c in range(num_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        rec = tp / (tp + fn + eps)
        prec = tp / (tp + fp + eps)
        f1s.append(2 * prec * rec / (prec + rec + eps))
        recalls.append(float(rec))
        precisions.append(float(prec))
        support.append(int(cm[c, :].sum()))
    w = np.asarray(support, dtype=np.float64) / max(1, len(y_true))
    return {
        "n": int(len(y_true)),
        "acc": acc,                                   # 总体准确率
        "macro_f1": float(np.mean(f1s)),              # 宏平均 F1
        "weighted_f1": float(np.sum(np.asarray(f1s) * w)),   # 加权 F1（按类样本数加权）
        "wacc": float(np.mean(recalls)),              # = 类均值召回（UAR）
        "recall": recalls,
        # 单列出来的逐类召回：中性类是最模糊的一类，单独跟踪
        "recall_negative": recalls[0] if num_classes > 0 else float("nan"),
        "recall_neutral": recalls[1] if num_classes > 1 else float("nan"),
        "recall_positive": recalls[2] if num_classes > 2 else float("nan"),
        "precision": precisions,
        "f1_per_class": [float(x) for x in f1s],
        "support": support,
        "confusion": cm.tolist(),
    }


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    if len(y_true) > 1 and y_true.std() > 0 and y_pred.std() > 0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = float("nan")
    return {"mae": mae, "pearson": pearson}


def paper_metrics(y_true_reg, y_pred_reg) -> dict:
    """论文口径补充指标：ACC2（正负）与 ACC7（情感分数四舍五入到 [-3,3] 的 7 档）。"""
    y_true_reg = np.asarray(y_true_reg, dtype=np.float64).reshape(-1)
    y_pred_reg = np.asarray(y_pred_reg, dtype=np.float64).reshape(-1)
    acc2 = float(((y_true_reg > 0).astype(int) == (y_pred_reg > 0).astype(int)).mean())
    true7 = np.clip(np.rint(y_true_reg), -3, 3).astype(int)
    pred7 = np.clip(np.rint(y_pred_reg), -3, 3).astype(int)
    return {"acc2": acc2, "acc7": float((true7 == pred7).mean())}


def full_metrics(y_true_cls, y_pred_cls, num_classes: int = 3,
                 y_true_reg=None, y_pred_reg=None) -> dict:
    m = classification_metrics(y_true_cls, y_pred_cls, num_classes)
    # 二分类口径（文献常用）：正 vs 非正。这里给两种算法：
    #   acc2_cls = 用三分类头判出的极性；acc2 = 用强度回归预测的符号
    yt = np.asarray(y_true_cls).astype(int)
    yp = np.asarray(y_pred_cls).astype(int)
    m["acc2_cls"] = float(((yt == 2).astype(int) == (yp == 2).astype(int)).mean())
    if y_true_reg is not None and y_pred_reg is not None:
        m.update(regression_metrics(y_true_reg, y_pred_reg))
        m.update(paper_metrics(y_true_reg, y_pred_reg))
    return m
