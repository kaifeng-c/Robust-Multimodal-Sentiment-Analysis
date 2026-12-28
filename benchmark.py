"""Evaluate MDKAT-Plus under seven missing-modality patterns."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_online import (MODALITIES, TYPE_MODS, build_eval_loader, compute_stats,
                         load_splits, make_text_encoder)
from inject import inject
from metrics_full import full_metrics
from models import build_model
from run_config import RunConfig
from trainer import evaluate


def restore(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = RunConfig(**ck["config"])
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["MOSI","MOSEI"], default="MOSI")
    parser.add_argument("--rates", nargs="+", type=float, default=[i/10 for i in range(1,11)])
    parser.add_argument("--resume", action="store_true", help="Reuse interrupted evaluation with the same inputs")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.dataset.lower()
    data = load_splits(f"data/{args.dataset}.pkl")
    stats = compute_stats(data["train"])
    test = data["test"]
    del data
    model, cfg = restore(f"runs/{tag}_plus_seed46.pt", device)
    Path("runs").mkdir(exist_ok=True)
    partial = Path(f"runs/{tag}_plus.partial.json")
    records = json.loads(partial.read_text()) if args.resume and partial.exists() else []
    completed = {(r["rate"], r["kind"], r["seed"]) for r in records}
    if any(rate not in [0] + args.rates for rate, _, _ in completed):
        parser.error("Resume requires matching rates")

    def score(split, rate, kind, seed):
        batch = 128 if tag == "mosei" else 32
        loader = build_eval_loader(split, stats, batch, MODALITIES, True)
        metrics = {"plus": evaluate(model, loader, cfg, device, True)["metrics"]}
        records.append(dict(rate=rate, kind=kind, seed=seed, metrics=metrics))
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, allow_nan=False))
        tmp.replace(partial)
        print(rate, kind, seed, [round(v["acc"],4) for v in metrics.values()], flush=True)

    if not records:
        score(test, 0, "clean", None)
    encode = make_text_encoder(device)
    for rate in args.rates:
        if not 0 < rate <= 1:
            parser.error("Expected rates in (0,1]")
        for seed in range(3):
            # Identical token slots across T, AT, VT and AVT. Encode only once.
            cached = None

            def encode_once(tb):
                nonlocal cached
                if cached is None:
                    cached = np.concatenate([encode(tb[i:i+32]) for i in range(0,len(tb),32)])
                return cached

            for mods in TYPE_MODS:
                if (rate, "".join(m[0].upper() for m in mods), seed) in completed:
                    continue
                split = inject(test, mods, rate, seed, encode_once)
                score(split, rate, "".join(m[0].upper() for m in mods), seed)
                del split

    summary = {}
    for rate in [0] + args.rates:
        group = [r["metrics"] for r in records if r["rate"] == rate]
        summary[rate] = {model: {key: float(np.mean([item[model][key] for item in group]))
                                 for key in ("acc","weighted_f1","macro_f1","acc2","acc7","mae","pearson")}
                         for model in group[0]}
    print(json.dumps(summary, indent=2))
    suffix = "benchmark"
    if args.rates != [i/10 for i in range(1,11)]:
        suffix += "_custom"
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{tag}_{suffix}.json").write_text(
        json.dumps(dict(summary=summary, records=records), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
