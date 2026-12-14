"""
Audit a candidate dataset BEFORE adopting it.

The decisive question is whether patient identity survives in the
filenames. If it does not, the patient-level split is impossible, every
accuracy number the project produces is inflated, and no amount of later
work repairs it. A pre-tiled mirror that names files img_00001.png is
unusable for this study however convenient it looks.

This script answers that first, then reports class balance, tiles per
patient, image geometry and background content, and ends with a verdict.

    python scripts/audit_dataset.py data/tiles
    python scripts/audit_dataset.py data/tiles --sample 500
"""

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_manifest  # noqa: E402
from src.stain import tissue_fraction  # noqa: E402

WSI_EXT = {".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn"}


def scan(root, resolution=None):
    """
    Collect every image under <root>/<class>/**/ with its parsed patient.

    This deliberately calls the pipeline's own build_manifest rather than
    walking the tree itself. An audit that scans differently from the
    pipeline can pass a dataset the pipeline then chokes on, which defeats
    the point of auditing.
    """
    df = build_manifest(root, resolution=resolution)
    if df.empty:
        raise ValueError(f"No images found under {root}")
    return [(r.path, r.label, r.patient, Path(r.path).name)
            for r in df.itertuples()]


def check_patient_ids(records):
    """
    The gate, and it fails in two opposite directions.

    Too many patients: every tile parsed to its own id, so the filenames
    carry no patient identity at all.

    Too few: the parse collapsed, and hundreds of tiles share one bogus id
    such as "img". This one is sneakier, because the ids look like they
    group - they just group the wrong thing.

    The check that cannot be fooled either way is cross-class contamination.
    A patient has one tumour type. An id appearing under two class folders
    proves the parse is wrong, whatever the counts look like.
    """
    patients = [r[2] for r in records]
    n_tiles, n_patients = len(records), len(set(patients))
    per_patient = Counter(patients)
    singletons = sum(1 for v in per_patient.values() if v == 1)

    classes_of = defaultdict(set)
    for _, cls, pat, _ in records:
        classes_of[pat].add(cls)
    cross = {p: sorted(c) for p, c in classes_of.items() if len(c) > 1}

    n_classes = len({r[1] for r in records})
    tcga = sum(1 for p in patients if p.upper().startswith("TCGA-"))
    tcga_frac = tcga / max(n_tiles, 1)

    ok = True
    notes = []

    if cross:
        ok = False
        sample = list(cross.items())[:3]
        notes.append(
            f"{len(cross)} parsed id(s) appear under more than one class, e.g. "
            f"{sample} - one patient cannot have two tumour types, so the "
            "filename parse is wrong"
        )

    if n_patients == n_tiles:
        ok = False
        notes.append(
            "every tile parsed to a unique patient - the filenames carry no "
            "patient identity, so a patient-level split is IMPOSSIBLE"
        )
    elif n_patients < n_classes * 3:
        ok = False
        notes.append(
            f"only {n_patients} distinct id(s) for {n_classes} classes - the "
            "parse has collapsed; a patient-level split needs at least a few "
            "patients per class"
        )
    elif singletons / max(n_patients, 1) > 0.5:
        ok = False
        notes.append(
            f"{singletons}/{n_patients} patients have exactly one tile - "
            "the filename pattern is probably not grouping correctly"
        )

    if 0 < tcga_frac < 1.0:
        notes.append(f"only {tcga_frac:.0%} of files match a TCGA barcode - mixed naming")
    elif tcga_frac == 0:
        notes.append("no TCGA barcodes; falling back to text before the first underscore")

    return {
        "ok": ok,
        "n_tiles": n_tiles,
        "n_patients": n_patients,
        "tiles_per_patient": per_patient,
        "singleton_patients": singletons,
        "cross_class": cross,
        "tcga_fraction": tcga_frac,
        "notes": notes,
        "examples": [(r[3], r[2]) for r in records[:3]],
    }


def check_classes(records, min_patients=10):
    """Patients per class, not tiles per class. Patients are the sample size."""
    by_class = defaultdict(set)
    tiles_by_class = Counter()
    for _, cls, pat, _ in records:
        by_class[cls].add(pat)
        tiles_by_class[cls] += 1

    rows, ok = [], True
    for cls in sorted(by_class):
        n_pat = len(by_class[cls])
        if n_pat < min_patients:
            ok = False
        rows.append({"class": cls, "patients": n_pat, "tiles": tiles_by_class[cls]})

    counts = [r["patients"] for r in rows]
    if not counts:
        return {"ok": False, "rows": [], "imbalance_ratio": 0.0,
                "min_patients_required": min_patients}
    imbalance = max(counts) / max(min(counts), 1)
    return {"ok": ok, "rows": rows, "imbalance_ratio": imbalance,
            "min_patients_required": min_patients}


def check_images(records, sample=200, seed=0):
    """Geometry, background content and duplicates, on a random sample."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(records), min(sample, len(records)), replace=False)

    sizes, modes, tissue, hashes = Counter(), Counter(), [], Counter()
    unreadable = []

    for i in idx:
        path = records[i][0]
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                sizes[im.size] += 1
                modes[im.mode] += 1
                arr = np.asarray(im)
            tissue.append(tissue_fraction(arr))
            hashes[hashlib.md5(arr.tobytes()).hexdigest()] += 1
        except Exception as e:
            unreadable.append((path, str(e)[:60]))

    tissue = np.array(tissue) if tissue else np.array([0.0])
    dupes = sum(v - 1 for v in hashes.values() if v > 1)

    return {
        "sampled": len(idx),
        "sizes": sizes.most_common(4),
        "uniform_size": len(sizes) == 1,
        "tissue_mean": float(tissue.mean()),
        "tissue_below_25pct": float((tissue < 0.25).mean()),
        "duplicates_in_sample": dupes,
        "unreadable": unreadable,
    }


def report(root, sample=200, resolution=None):
    records = scan(root, resolution=resolution)
    pid = check_patient_ids(records)
    cls = check_classes(records)
    img = check_images(records, sample=sample)

    w = 62
    print("=" * w)
    print(f"DATASET AUDIT  {root}")
    print("=" * w)

    print(f"\n1. PATIENT IDENTITY  {'PASS' if pid['ok'] else 'FAIL'}")
    print(f"   {pid['n_tiles']} tiles across {pid['n_patients']} patients")
    tpp = list(pid["tiles_per_patient"].values())
    print(f"   tiles per patient: min {min(tpp)}, median {int(np.median(tpp))}, max {max(tpp)}")
    for fname, parsed in pid["examples"]:
        print(f"     {fname}  ->  {parsed}")
    for n in pid["notes"]:
        print(f"   ! {n}")

    print(f"\n2. CLASS BALANCE  {'PASS' if cls['ok'] else 'WARN'}")
    width = max([len(r["class"]) for r in cls["rows"]] + [5]) + 2
    print(f"   {'class':<{width}}{'patients':>10}{'tiles':>10}")
    for r in cls["rows"]:
        flag = "" if r["patients"] >= cls["min_patients_required"] else "  <- too few"
        print(f"   {r['class']:<{width}}{r['patients']:>10}{r['tiles']:>10}{flag}")
    print(f"   imbalance ratio (largest/smallest): {cls['imbalance_ratio']:.1f}x")

    print(f"\n3. IMAGES  (sample of {img['sampled']})")
    print(f"   sizes: {img['sizes']}")
    print(f"   mean tissue content: {img['tissue_mean']:.1%}")
    print(f"   tiles under 25% tissue: {img['tissue_below_25pct']:.1%}")
    print(f"   exact duplicates in sample: {img['duplicates_in_sample']}")
    if img["unreadable"]:
        print(f"   unreadable: {len(img['unreadable'])}")
        for p, e in img["unreadable"][:3]:
            print(f"     {p}: {e}")

    print("\n" + "=" * w)
    blockers, warnings = [], []

    if not pid["ok"]:
        blockers.append("patient identity cannot be recovered from filenames")
    if not cls["ok"]:
        warnings.append(
            f"a class has fewer than {cls['min_patients_required']} patients; "
            "the split may not populate every set")
    if cls["imbalance_ratio"] > 5:
        warnings.append(f"class imbalance {cls['imbalance_ratio']:.1f}x - "
                        "report per-class metrics, never overall accuracy")
    if img["tissue_below_25pct"] > 0.3:
        warnings.append(f"{img['tissue_below_25pct']:.0%} of tiles are mostly "
                        "background - filter them before extraction")
    if not img["uniform_size"]:
        warnings.append("tile sizes vary - resizing will change effective magnification")
    if img["duplicates_in_sample"] > 0:
        warnings.append(f"{img['duplicates_in_sample']} duplicate tiles in the sample")

    if blockers:
        print("VERDICT: DO NOT USE")
        for b in blockers:
            print(f"  BLOCKER: {b}")
        print("\n  Without patient identity the split cannot be patient-level.")
        print("  Find a mirror that preserves barcodes, or tile the WSIs yourself.")
    elif warnings:
        print("VERDICT: USABLE, with caveats")
        for x in warnings:
            print(f"  - {x}")
    else:
        print("VERDICT: USABLE")
    print("=" * w)

    return {"patient_ids": pid, "classes": cls, "images": img,
            "blockers": blockers, "warnings": warnings}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder holding <class_name>/ subfolders of tiles")
    ap.add_argument("--sample", type=int, default=200,
                    help="how many images to open for the geometry checks")
    ap.add_argument("--resolution", default=None,
                    help="TCGA-UT magnification subfolder, e.g. 0 for 0.5 um/px")
    args = ap.parse_args()

    result = report(args.root, sample=args.sample, resolution=args.resolution)
    sys.exit(1 if result["blockers"] else 0)


if __name__ == "__main__":
    main()