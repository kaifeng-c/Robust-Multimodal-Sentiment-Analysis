from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import resolve_bert_dir

MODALITIES = ("text", "audio", "vision")
TYPE_MODS = [("audio",), ("vision",), ("text",), ("audio", "vision"),
             ("audio", "text"), ("vision", "text"), ("audio", "vision", "text")]
UNK_ID = 100
BERT_DIR = resolve_bert_dir()


# --------------------------------------------------------------------------- 读取与标准化
def load_splits(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        splits = pickle.load(fh)
    for split in splits.values():
        for key in MODALITIES:
            x = np.asarray(split[key], dtype=np.float32)
            np.nan_to_num(x, copy=False, posinf=0, neginf=0)
            split[key] = x
    return splits


def modality_mask(split: dict, modality: str) -> np.ndarray:
    """(N, L) 有效性掩码，1 = 该时间步可用。

    text 必须用 text_bert 的 attention_mask：MMSA 的 text 在填充位留的是非零
    padding 向量，按"整行是否为零"判断会把 padding 也算成有效词。
    """
    if modality == "text" and "text_bert" in split:
        return (np.asarray(split["text_bert"])[:, 1, :] != 0).astype(np.float32)
    x = np.asarray(split[modality], dtype=np.float32)
    return (np.abs(x).sum(axis=-1) > 1e-8).astype(np.float32)


def compute_norm_stats(split: dict, modalities=MODALITIES) -> dict:
    """只在 train 的有效位置上统计逐维 mean/std（与仓库口径一致）。"""
    stats: dict = {}
    for m in modalities:
        x = np.asarray(split[m], dtype=np.float32)
        mask = modality_mask(split, m)
        flat = x[mask.astype(bool)]
        if flat.size == 0:
            continue
        stats[m] = (flat.mean(axis=0).astype(np.float32),
                    (flat.std(axis=0) + 1e-6).astype(np.float32))
    return stats


def compute_stats(train_split: dict, modalities=MODALITIES) -> dict:
    return compute_norm_stats(train_split, modalities)


def standardize(x: np.ndarray, mask: np.ndarray, stat) -> np.ndarray:
    mu, sd = stat
    return (((x - mu) / sd) * mask[..., None]).astype(np.float32)


# --------------------------------------------------------------------------- 文本重编码
def make_text_encoder(device):
    """返回 encode(text_bert:(B,3,50)) -> (B,50,768)，用于 [UNK] 注入后重编码。"""
    from transformers import BertModel, logging as hf_logging
    hf_logging.set_verbosity_error()
    local_only = Path(BERT_DIR).exists()
    bert = BertModel.from_pretrained(BERT_DIR, local_files_only=local_only).to(device).eval()

    def encode(tb):
        tb64 = np.asarray(tb).astype(np.int64)
        ids = torch.tensor(tb64[:, 0], dtype=torch.long, device=device)
        am = torch.tensor(tb64[:, 1], dtype=torch.long, device=device)
        tt = torch.tensor(tb64[:, 2], dtype=torch.long, device=device)
        with torch.no_grad():
            h = bert(input_ids=ids, attention_mask=am, token_type_ids=tt).last_hidden_state
        h = h.float().cpu().numpy()
        h[tb64[:, 1] == 0] = 0.0
        return h
    return encode


# --------------------------------------------------------------------------- 在线注入
class OnlineAugmenter:
    """按 (被注入比例, 缺失率区间, 类型随机) 对一个 batch 现场注入缺失。"""

    def __init__(self, rate_range=(0.10, 0.30), min_keep: int = 3, encode_text=None):
        self.rate_range = tuple(rate_range)
        self.min_keep = int(min_keep)
        self.encode_text = encode_text

    def inject(self, raw: dict, masks: dict, tb: np.ndarray, frac: float,
               rng: random.Random):
        """就地修改 raw / masks / tb；返回是否重编码过文本。"""
        B = tb.shape[0]
        n_inj = int(round(frac * B))
        if n_inj <= 0:
            return False
        touched_text = False
        for b in rng.sample(range(B), n_inj):
            L = int((tb[b, 1] != 0).sum())
            cand = np.arange(1, max(L - 1, 1))
            w = len(cand)
            if w == 0:
                continue
            rate = rng.uniform(*self.rate_range)
            k = max(0, min(int(round(rate * w)), w - self.min_keep))
            if k <= 0:
                continue
            slots = rng.sample(list(cand), k)
            mods = TYPE_MODS[rng.randrange(len(TYPE_MODS))]
            if "audio" in mods:
                raw["audio"][b, slots] = 0.0
                masks["audio"][b, slots] = 0.0
            if "vision" in mods:
                raw["vision"][b, slots] = 0.0
                masks["vision"][b, slots] = 0.0
            if "text" in mods:
                tb[b, 0, slots] = UNK_ID          # attention_mask 保持 1（受损输入 口径）
                touched_text = True
        if touched_text and self.encode_text is not None:
            raw["text"] = self.encode_text(tb)
        return touched_text


# --------------------------------------------------------------------------- 评估用数据集
class EvalDataset(Dataset):
    """已标准化的 split（valid / test），供 DataLoader 评估。"""

    def __init__(self, split: dict, stats: dict, modalities=MODALITIES,
                 with_regression: bool = False):
        self.modalities = tuple(modalities)
        self.feats, self.masks = {}, {}
        for m in self.modalities:
            mask = modality_mask(split, m)
            self.feats[m] = standardize(np.asarray(split[m], np.float32), mask, stats[m])
            self.masks[m] = mask
        self.labels = np.asarray(split["classification_labels"], dtype=np.int64)
        self.regression = (np.asarray(split["regression_labels"], dtype=np.float32)
                           if with_regression and "regression_labels" in split else None)
        self.ids = list(split["id"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {"label": self.labels[i], "id": self.ids[i]}
        for m in self.modalities:
            item[m] = self.feats[m][i]
            item[f"{m}_mask"] = self.masks[m][i]
        if self.regression is not None:
            item["regression"] = self.regression[i]
        return item


def collate(samples: list[dict]) -> dict:
    batch = {}
    for k in samples[0]:
        if k == "id":
            batch[k] = [s[k] for s in samples]
        else:
            batch[k] = torch.as_tensor(np.stack([s[k] for s in samples]))
    return batch


def build_eval_loader(split: dict, stats: dict, batch_size: int,
                      modalities=MODALITIES, with_regression: bool = False,
                      num_workers: int = 0) -> DataLoader:
    ds = EvalDataset(split, stats, modalities, with_regression)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
                      num_workers=num_workers)


# --------------------------------------------------------------------------- 训练用批数据源
class OnlineTrainSource:
    """训练批数据源：raw 特征 + 掩码 + token id，按 batch 现场注入并标准化。"""

    def __init__(self, train_split: dict, stats: dict, aug: OnlineAugmenter,
                 modalities=MODALITIES, max_train: int = 0, with_regression: bool = True):
        n = len(train_split["id"])
        self.n = n if max_train <= 0 else min(max_train, n)
        self.stats = stats
        self.aug = aug
        self.modalities = tuple(modalities)
        self.raw = {m: np.asarray(train_split[m], dtype=np.float32)[: self.n]
                    for m in self.modalities}
        self.masks = {m: modality_mask(train_split, m)[: self.n] for m in self.modalities}
        self.tb = np.asarray(train_split["text_bert"]).astype(np.int64)[: self.n]
        self.labels = np.asarray(train_split["classification_labels"], dtype=np.int64)[: self.n]
        self.regression = (np.asarray(train_split["regression_labels"], dtype=np.float32)[: self.n]
                           if with_regression and "regression_labels" in train_split else None)

    def batch(self, idx, frac: float, rng: random.Random, device=None) -> dict:
        """取一个 batch：复制 -> 注入 -> 标准化 -> torch 张量。"""
        raw = {m: self.raw[m][idx].copy() for m in self.modalities}
        msk = {m: self.masks[m][idx].copy() for m in self.modalities}
        tb = self.tb[idx].copy()
        self.aug.inject(raw, msk, tb, frac, rng)
        feats = {m: standardize(raw[m], msk[m], self.stats[m]) for m in self.modalities}
        batch = {}
        for m in self.modalities:
            batch[m] = torch.from_numpy(feats[m])
            batch[f"{m}_mask"] = torch.from_numpy(msk[m])
        batch["label"] = torch.from_numpy(self.labels[idx])
        if self.regression is not None:
            batch["regression"] = torch.from_numpy(self.regression[idx])
        if device is not None:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        return batch
