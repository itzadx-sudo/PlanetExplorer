"""
app.py — run Lumina end to end.

1. Downloads and splits the Kepler KOI dataset if data/processed/ is missing.
2. Uses the newest checkpoint in artifacts/ if one exists; otherwise trains one.
3. Starts the Flask server (API + Lumina frontend) and opens the browser.

Usage:
    python app.py                      # reuse checkpoint if present, else train
    python app.py --retrain            # always train a fresh model first
    python app.py --port 9000 --no-browser
    python app.py --device cpu         # force training device (auto|mlx|cuda|cpu)
"""

import argparse
import glob
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
ARTIFACTS_DIR = ROOT / "artifacts"


def ensure_dataset(force: bool = False) -> None:
    if TRAIN_PATH.exists() and TEST_PATH.exists() and not force:
        print(f"[data] Using existing dataset in {TRAIN_PATH.parent}")
        return
    print("[data] Downloading Kepler KOI table from the NASA Exoplanet Archive...")
    from data.download import download_data, preprocess_data
    download_data(force=force, base_dir=ROOT)
    preprocess_data(base_dir=ROOT)


def latest_checkpoint() -> Path | None:
    files = glob.glob(str(ARTIFACTS_DIR / "mlp_*_min.pt"))
    return Path(max(files, key=os.path.getmtime)) if files else None


def ensure_checkpoint(retrain: bool, device: str, epochs: int | None) -> Path:
    ckpt = latest_checkpoint()
    if ckpt and not retrain:
        print(f"[model] Using existing checkpoint: {ckpt.relative_to(ROOT)}")
        return ckpt

    print("[model] No checkpoint found, training a new model..." if not ckpt
          else "[model] --retrain set, training a new model...")
    from model import train

    argv = ["train.py", "--train-file", str(TRAIN_PATH), "--device", device]
    if epochs:
        argv += ["--epochs", str(epochs)]

    # train.py writes to the relative path artifacts/, so run it from the repo root.
    old_argv, old_cwd = sys.argv, os.getcwd()
    try:
        sys.argv = argv
        os.chdir(ROOT)
        train.main()
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)

    ckpt = latest_checkpoint()
    if ckpt is None:
        sys.exit("[model] Training finished but no checkpoint was written to artifacts/.")
    return ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lumina end to end")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--retrain", action="store_true", help="train a new model even if a checkpoint exists")
    parser.add_argument("--redownload", action="store_true", help="re-download and re-split the dataset")
    parser.add_argument("--device", choices=["auto", "mlx", "cuda", "cpu"], default="auto")
    parser.add_argument("--epochs", type=int, default=None, help="max training epochs (default from ModelConfig)")
    args = parser.parse_args()

    ensure_dataset(force=args.redownload)
    ckpt = ensure_checkpoint(args.retrain, args.device, args.epochs)

    # backend.app reads these at import time.
    os.environ["MODEL_PATH"] = str(ckpt)
    os.environ["DATASET_PATH"] = str(TEST_PATH)
    print("[app] Loading libraries and model (the first run in a new environment can take a minute)...")
    from backend.app import app

    url = f"http://localhost:{args.port}"
    print("=" * 45)
    print("  Lumina")
    print(f"  {url}")
    print("  Press Ctrl+C to stop")
    print("=" * 45)

    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    app.run(host="0.0.0.0", port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
