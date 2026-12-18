import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import configs, features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None,
                    help=f"one of {list(features.BACKBONES)}")
    args = ap.parse_args()

    cfg = configs.load()
    configs.set_seed(cfg.seed)
    backbone = args.backbone or cfg.features.backbone

    manifest = pd.read_csv(Path(cfg.paths.runs_dir) / "manifest" / "manifest.csv")
    print(f"backbone: {backbone} (dim {features.feature_dim(backbone)})")

    features.extract(
        manifest,
        backbone=backbone,
        out_dir=cfg.features.out_dir,
        batch_size=cfg.features.batch_size,
        stain_norm=cfg.data.stain_norm,
        seed=cfg.seed,
    )
    print("done")


if __name__ == "__main__":
    main()
