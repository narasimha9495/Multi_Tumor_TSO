import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import configs  # noqa: E402

CLASSES = ["BRCA", "LUAD", "LGG", "KIRC"]
PATIENTS_PER_CLASS = 12
TILES_PER_PATIENT = 8


def main():
    cfg = configs.load()
    configs.set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    out = Path(cfg.data.tiles_dir)

    for ci, cls in enumerate(CLASSES):
        d = out / cls
        d.mkdir(parents=True, exist_ok=True)
        for p in range(PATIENTS_PER_CLASS):
            pid = f"TCGA-{chr(65 + ci)}{chr(65 + p % 26)}-{1000 + p:04d}"
            base = rng.normal(150 + ci * 18, 8, 3)
            for t in range(TILES_PER_PATIENT):
                px = rng.normal(base, 22, (cfg.data.tile_size, cfg.data.tile_size, 3))
                img = np.clip(px, 0, 255).astype(np.uint8)
                Image.fromarray(img).save(d / f"{pid}-01Z-00-DX1_tile_{t:04d}.png")

    n = len(CLASSES) * PATIENTS_PER_CLASS * TILES_PER_PATIENT
    print(f"wrote {n} dummy tiles to {out}")
    print(f"  {len(CLASSES)} classes x {PATIENTS_PER_CLASS} patients x {TILES_PER_PATIENT} tiles")


if __name__ == "__main__":
    main()
