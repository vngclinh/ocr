"""Optional: download official Paddle weights for a local synthetic smoke test."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="models")
    parser.add_argument("--with-rec", action="store_true")
    args = parser.parse_args()
    for component in (["det", "rec"] if args.with_rec else ["det"]):
        name = f"PP-OCRv6_small_{component}"
        path = snapshot_download("PaddlePaddle/" + name, local_dir=str(Path(args.out) / name),
                                 allow_patterns=["inference.json", "inference.pdiparams", "inference.yml", "README.md"])
        print(path)
