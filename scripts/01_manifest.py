"""
Build the manifest and perform the patient-level split.

    python scripts/01_manifest.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import configs, data  # noqa: E402


def main():
    cfg = configs.load()
    configs.set_seed(cfg.seed)

    df = data.build_manifest(cfg.data.tiles_dir)
    print(f"found {len(df)} tiles, {df.patient.nunique()} patients, "
          f"{df.label.nunique()} classes")

    df = data.patient_level_split(df, tuple(cfg.data.split), seed=cfg.seed)

    run = configs.new_run_dir(cfg, "manifest")
    out = run / "manifest.csv"
    df.to_csv(out, index=False)

    print("\npatient-level split (no patient spans two sets):")
    print(data.summarise(df).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
