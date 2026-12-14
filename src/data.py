"""
Manifest building and the patient-level split.

The split is the single most important correctness property in this project.
Tiles cut from one patient's slide look nearly identical, so a patient
appearing in both train and test inflates accuracy into meaninglessness.
assert_patient_disjoint() is called after every split and raises rather
than warns.

Expected tile layout:
    data/tiles/<class_name>/<patient_id>_<tile_index>.png
"""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


BARCODE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)


def patient_id_from(filename):
    """
    TCGA barcodes identify a patient in their first three hyphen groups:
        TCGA-BH-A0B3-01Z-00-DX1_tile_0042.png  ->  TCGA-BH-A0B3
    Anything else falls back to the part before the first underscore.
    """
    stem = Path(filename).stem
    m = BARCODE.match(stem)
    if m:
        return m.group(1).upper()
    return stem.split("_")[0]


def patient_id_from_path(path, class_dir):
    """
    Find the patient anywhere between the class folder and the file.

    Layouts differ. A flat export puts the barcode in the filename:
        BRCA/TCGA-BH-A0B3-01Z_tile_0042.png
    TCGA-UT puts it in a folder, two levels down, with the filename
    carrying only a region index:
        Breast_invasive_carcinoma/0/TCGA-BH-A0B3/region-1-256.jpg

    Parsing only the filename on the second layout gives every tile the
    id "region", which looks grouped and is meaningless. So check the
    folders first, nearest to the file, and fall back to the filename.
    """
    path = Path(path)
    for part in reversed(path.relative_to(class_dir).parts[:-1]):
        m = BARCODE.match(part)
        if m:
            return m.group(1).upper()
    return patient_id_from(path.name)


def build_manifest(tiles_dir, resolution=None):
    """
    Walk <tiles_dir>/<class>/**/* into a DataFrame, at any nesting depth.

    resolution: for TCGA-UT, the magnification subfolder to keep ("0" is
    0.5 um/pixel, roughly 20x, which is what the pathology foundation
    models expect). Leave as None for a flat layout.
    """
    tiles_dir = Path(tiles_dir)
    if not tiles_dir.exists():
        raise FileNotFoundError(
            f"{tiles_dir} does not exist. Run scripts/00_dummy_data.py first, "
            f"or point config.data.tiles_dir at your tiles."
        )

    rows = []
    for class_dir in sorted(p for p in tiles_dir.iterdir() if p.is_dir()):
        root = class_dir / str(resolution) if resolution is not None else class_dir
        if resolution is not None and not root.exists():
            raise FileNotFoundError(
                f"{root} not found. config.data.resolution is set to "
                f"{resolution!r}, but {class_dir.name} has no such subfolder. "
                f"Found: {[p.name for p in class_dir.iterdir() if p.is_dir()][:6]}"
            )

        for img in sorted(root.rglob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            rows.append({
                "path": str(img),
                "label": class_dir.name,
                "patient": patient_id_from_path(img, class_dir),
            })

    if not rows:
        raise ValueError(f"No images found under {tiles_dir}")

    df = pd.DataFrame(rows)
    df["label_id"] = pd.Categorical(df["label"]).codes
    return df


def patient_level_split(df, fractions=(0.7, 0.15, 0.15), seed=42):
    """
    Split BY PATIENT, not by tile. Patients are assigned to the split that
    is currently furthest below its target share, which keeps class balance
    reasonable without ever splitting one patient across two sets.
    """
    assert abs(sum(fractions) - 1.0) < 1e-9, "fractions must sum to 1"
    rng = np.random.default_rng(seed)

    # a patient's label is whichever class most of their tiles carry
    plabel = df.groupby("patient")["label"].agg(lambda s: s.value_counts().idxmax())
    pcount = df.groupby("patient").size()

    names = ["train", "val", "test"]
    assignment = {}

    for label in sorted(plabel.unique()):
        # np.array() copies; .to_numpy() can hand back a read-only view
        # on newer pandas, and rng.shuffle() refuses to write into that.
        patients = np.array(plabel[plabel == label].index)
        rng.shuffle(patients)

        totals = pcount[patients].sum()
        targets = {n: f * totals for n, f in zip(names, fractions)}
        current = {n: 0 for n in names}

        # largest patients first, so the big ones land before quotas fill
        ordered = sorted(patients, key=lambda p: -pcount[p])
        for p in ordered:
            deficit = {n: targets[n] - current[n] for n in names}
            pick = max(names, key=lambda n: deficit[n])
            assignment[p] = pick
            current[pick] += pcount[p]

        # A small class can round to zero patients in val or test, which
        # silently produces an empty split that only surfaces at evaluation.
        # If the class has enough patients to go round, give every split one.
        if len(ordered) >= len(names):
            for target_split in names:
                if any(assignment[p] == target_split for p in ordered):
                    continue
                donors = [p for p in reversed(ordered)
                          if sum(1 for q in ordered
                                 if assignment[q] == assignment[p]) > 1]
                if donors:
                    assignment[donors[0]] = target_split

    df = df.copy()
    df["split"] = df["patient"].map(assignment)
    assert_patient_disjoint(df)
    assert_splits_populated(df)
    return df


def assert_splits_populated(df, names=("train", "val", "test")):
    """Raise if a split ended up empty, rather than failing at evaluation."""
    missing = [n for n in names if (df["split"] == n).sum() == 0]
    if missing:
        raise AssertionError(
            f"EMPTY SPLIT(S): {missing}. Too few patients for the requested "
            f"fractions ({df['patient'].nunique()} patients across "
            f"{df['label'].nunique()} classes). Collect more patients or "
            f"widen the split fractions in config.yaml."
        )
    return True


def assert_patient_disjoint(df):
    """Raise if any patient appears in more than one split."""
    seen = defaultdict(set)
    for split, group in df.groupby("split"):
        for p in group["patient"].unique():
            seen[p].add(split)

    leaked = {p: s for p, s in seen.items() if len(s) > 1}
    if leaked:
        sample = list(leaked.items())[:5]
        raise AssertionError(
            f"PATIENT LEAKAGE: {len(leaked)} patient(s) span multiple splits. "
            f"Examples: {sample}. Every number downstream would be invalid."
        )
    return True


def summarise(df):
    """Counts per split and per class, plus patient counts."""
    tiles = df.pivot_table(index="split", columns="label",
                           values="path", aggfunc="count", fill_value=0)
    patients = df.groupby("split")["patient"].nunique().rename("patients")
    return tiles.join(patients)