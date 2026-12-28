"""Shared content-token masking for robustness evaluation."""
from __future__ import annotations

import numpy as np

UNK_ID = 100
MIN_KEEP = 3


def text_len(text_bert) -> int:
    return int((np.asarray(text_bert)[1] != 0).sum())


def candidate_slots(L: int) -> np.ndarray:
    """词槽 1 … L-2"""
    return np.arange(1, max(L - 1, 1))


def sample_slots(split: dict, rate: float, seed: int, min_keep: int = MIN_KEEP):
    """为每条样本抽一组缺失槽位；返回 list[np.ndarray]。"""
    rng = np.random.default_rng(seed)
    tb = np.asarray(split["text_bert"])
    out = []
    for i in range(len(tb)):
        cand = candidate_slots(text_len(tb[i]))
        w = len(cand)
        if w == 0 or rate <= 0:
            out.append(np.array([], dtype=int))
            continue
        if rate >= 1.0:
            k = w
        else:
            k = int(round(rate * w))
            k = max(0, min(k, w - min_keep))
        out.append(rng.choice(cand, size=k, replace=False) if k > 0 else np.array([], dtype=int))
    return out


def inject(split: dict, drop_mods, rate: float, seed: int, encode_text_fn=None,
           min_keep: int = MIN_KEEP) -> dict:
    """返回注入缺失后的新 split（不改原对象）。

    drop_mods : {'text','audio','vision'} 的任意子集
    encode_text_fn : text_bert(N,3,50) -> text(N,50,768)；只在需要抹文本时调用
    """
    drop_mods = set(drop_mods)
    S = sample_slots(split, rate, seed, min_keep)
    out = dict(split)

    if "audio" in drop_mods:
        a = np.array(split["audio"], dtype=np.float32, copy=True)
        for i, s in enumerate(S):
            if len(s):
                a[i, s] = 0.0
        out["audio"] = a

    if "vision" in drop_mods:
        v = np.array(split["vision"], dtype=np.float32, copy=True)
        for i, s in enumerate(S):
            if len(s):
                v[i, s] = 0.0
        out["vision"] = v

    if "text" in drop_mods:
        tb = np.array(split["text_bert"], copy=True)
        touched = 0
        for i, s in enumerate(S):
            if len(s):
                tb[i, 0, s] = UNK_ID
                touched += int(len(s))
        out["text_bert"] = tb
        if touched and encode_text_fn is not None:
            out["text"] = encode_text_fn(tb)
        else:
            out["text"] = np.asarray(split["text"], dtype=np.float32)

    out["_injected"] = dict(drop_mods=sorted(drop_mods), rate=float(rate), seed=int(seed),
                            n_frames=int(sum(len(s) for s in S)))
    return out

