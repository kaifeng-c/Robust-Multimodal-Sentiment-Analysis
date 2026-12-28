"""Train and evaluate one MDKAT-Plus model per dataset."""
import argparse
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["MOSI", "MOSEI"])
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    dataset = args.dataset
    tag = dataset.lower()
    subprocess.run([sys.executable, "download.py", dataset], check=True)
    if not args.eval_only:
        schedule = "--epochs 26 --patience 12 --batch-size 32"
        subprocess.run([
            sys.executable, "online_train.py", "--tag", f"{tag}_plus",
            "--data", f"data/{dataset}.pkl", "--seeds", "46",
            "--rate-range", "0", "1", "--frac-range", "0.1", "0.3",
            "--reg-loss", "huber", "--select", "mae_cw", "--wacc-tol", "0.05",
            "--calibrate", *schedule.split(),
        ], check=True)
    subprocess.run([sys.executable, "benchmark.py", "--dataset", dataset,
                    "--rates", *[str(i/10) for i in range(1,11)]], check=True)


if __name__ == "__main__":
    main()
