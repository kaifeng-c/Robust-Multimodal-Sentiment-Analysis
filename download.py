"""Download public files and verify SHA-256 before use. Python 3.11+."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
from zipfile import ZipFile


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["MOSI", "MOSEI"])
    parser.add_argument("--raw", action="store_true", help="Download clips and ASR model")
    parser.add_argument("--encoders", action="store_true", help="Include raw data, BERT and WavLM")
    parser.add_argument("--openface-win", action="store_true", help="Include OpenFace 2.2 for Windows x64. Read its license first.")
    args = parser.parse_args()
    args.raw = args.raw or args.encoders or args.openface_win
    if args.encoders and args.dataset != "MOSI":
        parser.error("Optional WavLM/OpenFace export is configured for MOSI only")
    for name, (url, expected) in json.loads(Path("sources.json").read_text()).items():
        if not args.encoders and name in {"bert/vocab.txt", "bert/tokenizer.json", "bert/tokenizer_config.json"}:
            continue
        if args.raw:
            if name.endswith(".csv") or name.startswith("raw_"):
                if name not in {args.dataset + ".csv", "raw_" + args.dataset.lower() + ".zip"}:
                    continue
            if name.endswith(".pkl") or (name.startswith("bert/") and not args.encoders):
                continue
        elif name != args.dataset + ".pkl" and not name.startswith("bert/"):
            continue
        if name.startswith("wavlm/") and not args.encoders:
            continue
        if name.startswith(("OpenFace.zip", "patches/")) and not args.openface_win:
            continue
        target = Path("data") / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            partial = target.with_suffix(target.suffix + ".partial")
            print("Downloading", name, flush=True)
            with urllib.request.urlopen(url, timeout=180) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
            if digest(partial) != expected:
                raise ValueError(f"SHA-256 mismatch for {partial}")
            partial.replace(target)
        elif digest(target) != expected:
            raise ValueError(f"Unexpected existing file {target}. Check it before retrying.")
        print("Verified", name)
    if args.raw:
        with ZipFile("data/punkt_tab.zip") as archive:
            archive.extractall("data/nltk/tokenizers")
    if args.openface_win:
        folder = Path("data/openface/OpenFace_2.2.0_win_x64")
        if not (folder / "FeatureExtraction.exe").exists():
            with ZipFile("data/OpenFace.zip") as archive:
                archive.extractall(folder.parent)
        for patch in Path("data/patches").glob("cen_patches_*_of.dat"):
            dest = folder / "model/patch_experts" / patch.name
            if not dest.exists():
                shutil.copyfile(patch, dest)
            elif digest(dest) != digest(patch):
                raise ValueError(f"Unexpected OpenFace patch: {dest}")


if __name__ == "__main__":
    main()
