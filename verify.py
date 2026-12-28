"""Check the published experiment records with the Python standard library."""
import json
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
MODES = ("A", "V", "T", "AV", "AT", "VT", "AVT")
SIZES = {"mosi": (1284, 229, 686), "mosei": (16326, 1871, 4659)}
METRICS = ("acc", "weighted_f1", "macro_f1", "acc2", "acc7", "mae", "pearson")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def check(tag):
    result = read(f"{tag}_benchmark.json")
    records = result["records"]
    summary = result["summary"]
    grid = {"0"} | {str(i/10) for i in range(1, 11)}
    require(set(summary) == grid and len(records) == 211, f"{tag}: incomplete grid")
    for rate, rows in summary.items():
        group = [r for r in records if r["rate"] == float(rate)]
        expected = {("clean", None)} if rate == "0" else {
            (kind, seed) for kind in MODES for seed in range(3)}
        require(len(group) == len(expected) and {(r["kind"], r["seed"]) for r in group} == expected,
                f"{tag} rate {rate}: duplicate or missing condition")
        require(set(rows) == {"plus"} and all(set(r["metrics"]) == {"plus"} for r in group),
                f"{tag} rate {rate}: unexpected model")
        require(set(rows["plus"]) == set(METRICS), f"{tag}: missing summary metric")
        for metric in METRICS:
            values = [r["metrics"]["plus"][metric] for r in group]
            low, high = {"mae": (0, math.inf), "pearson": (-1, 1)}.get(metric, (0, 1))
            require(all(math.isfinite(v) and low <= v <= high for v in values),
                    f"{tag} rate {rate}: invalid {metric}")
            require(math.isclose(rows["plus"][metric], mean(values), abs_tol=1e-9),
                    f"{tag} rate {rate}: incorrect {metric} mean")
    training = read(f"{tag}_plus.json")
    run, = training["runs"]
    info = training["data_info"]
    require(tuple(info[k] for k in ("n_train", "n_valid", "n_test")) == SIZES[tag],
            f"{tag}: split counts differ")
    require(run["seed"] == 46, f"{tag}: unexpected training seed")
    clean = summary["0"]["plus"]
    for metric in ("acc", "weighted_f1", "mae", "pearson"):
        require(math.isclose(clean[metric], run["test"][metric], abs_tol=0.001),
                f"{tag}: clean {metric} differs from training log")
    masked = summary["0.5"]["plus"]
    print(f"{tag.upper()}  {len(records)} conditions  "
          f"ACC {clean['acc']:.2%}  MAE {clean['mae']:.4f}  ACC@50% {masked['acc']:.2%}")


def check_alignment():
    for tag, sizes in SIZES.items():
        comparison = read(f"{tag}_encoding.json")
        require(comparison["dataset"] == tag.upper() and comparison["split"] == "test"
                and comparison["samples"] == sizes[2] and 0 <= comparison["text_mae"] <= 1e-4,
                f"{tag}: invalid encoding report")
        for metric in ("acc", "weighted_f1", "mae", "pearson"):
            require(abs(comparison["rebuilt"][metric] - comparison["reference"][metric]) <= 0.001,
                    f"{tag}: encoding mismatch for {metric}")
        anchors = read(f"{tag}_alignment.json")
        require(anchors["clips"] == sizes[2] and anchors["split"] == "test"
                and 0 <= anchors["matched"] <= anchors["words"] and anchors["words"] > 0
                and math.isclose(anchors["coverage"], anchors["matched"] / anchors["words"]),
                f"{tag}: inconsistent alignment counts")
        print(f"{tag} word coverage {anchors['coverage']:.2%}")


def check_ablations():
    from ablate_clean import VARIANTS
    for tag, sizes in SIZES.items():
        original = read(f"{tag}_plus.json")["config"]
        for name, changes in VARIANTS.items():
            key = f"{tag}_{name}"
            data = read(f"ablation/{key}.json")
            require(data["config"] == dict(original, **changes, tag=key), key)
            run, = data["runs"]
            scores = run["test"]
            require(run["seed"] == 46 and scores["n"] == sizes[2]
                    and all(math.isfinite(scores[k]) for k in METRICS), key)
    print("Eight ablation configurations and test records OK")


if __name__ == "__main__":
    for dataset in SIZES:
        check(dataset)
    check_alignment()
    check_ablations()
