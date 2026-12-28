"""Reproduce clean test-set ablations using the released training configurations."""
import argparse
import json
from pathlib import Path

VARIANTS = {
    "linear": {"reg_head": "linear"},
    "nogate": {"use_avail_gate": False},
    "noauxmask": {"use_miss_aware_aux": False},
}
VARIANTS["base"] = {k: v for change in VARIANTS.values() for k, v in change.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["MOSI", "MOSEI"])
    parser.add_argument("variant", choices=VARIANTS)
    args = parser.parse_args()
    import torch
    from online_train import train_config
    from run_config import RunConfig

    tag = args.dataset.lower()
    cfg = json.loads(Path(f"results/{tag}_plus.json").read_text("utf8"))["config"]
    cfg.update(VARIANTS[args.variant], tag=f"{tag}_{args.variant}")
    root = Path("runs/ablation")
    (root / "runs").mkdir(exist_ok=True, parents=True)
    train_config(RunConfig(**cfg), torch.device("cuda" if torch.cuda.is_available() else "cpu"), root)


if __name__ == "__main__":
    main()
