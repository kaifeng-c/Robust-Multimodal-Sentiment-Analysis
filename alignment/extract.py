"""Rebuild BERT features on MMSA's aligned axis and test frozen checkpoints."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_online import load_splits, compute_stats, make_text_encoder, build_eval_loader
from benchmark import restore
from trainer import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("MOSI", "MOSEI"))
    parser.add_argument("--split", choices=("train", "valid", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check", action="store_true", help="Compare predictions with the original feature path")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.dataset.lower()
    data = load_splits(ROOT / "data" / (args.dataset + ".pkl"))
    original = data[args.split]
    stats = compute_stats(data["train"]) if args.check else None
    del data
    n = min(args.limit or len(original["id"]), len(original["id"]))
    keys = ("text_bert", "audio", "vision", "classification_labels", "regression_labels")
    result = {k: np.asarray(original[k][:n]) for k in keys}
    result["id"] = np.asarray(original["id"][:n], dtype=str)
    tb = result["text_bert"]
    if tb.shape != (n, 3, 50):
        raise ValueError(tb.shape)
    encode = make_text_encoder(device)
    result["text"] = np.empty((n, 50, 768), dtype=np.float32)
    error = count = 0
    for i in range(0, n, 32):
        idx = slice(i, i + 32)
        hidden = encode(tb[idx])
        result["text"][idx] = hidden
        mask = tb[idx, 1] != 0
        diff = abs(hidden[mask] - original["text"][:n][idx][mask])
        error += diff.sum(dtype=np.float64)
        count += diff.size
    del encode
    path = ROOT / "data" / "aligned" / f"{tag}_{args.split}_{n}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **result)
    print(path, flush=True)
    report = dict(dataset=args.dataset, split=args.split, samples=n, text_mae=float(error/count))
    if args.check:
        model, cfg = restore(ROOT / "runs" / f"{tag}_plus_seed46.pt", device)
        def score(split):
            loader = build_eval_loader(split, stats, 32, with_regression=True)
            metrics = evaluate(model, loader, cfg, device, True)["metrics"]
            return {k: metrics[k] for k in ("acc", "weighted_f1", "mae", "pearson") if np.isfinite(metrics[k])}
        reference = score({k: original[k][:n] for k in result})
        del result, original
        with np.load(path, allow_pickle=False) as exported:
            actual = score(dict(exported))
        report.update(reference=reference, rebuilt=actual)
        if report["text_mae"] > 1e-4 or actual.keys() != reference.keys() or any(
                abs(actual[k] - reference[k]) > 0.001 for k in reference):
            raise ValueError(report)
        path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
