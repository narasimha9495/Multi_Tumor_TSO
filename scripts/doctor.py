import importlib
import sys
import time
from pathlib import Path
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "ok  ", "warn", "FAIL"


TTY = sys.stdout.isatty()


def progress(msg):
    """Transient status, console only - \\r garbles a piped log file."""
    if TTY:
        print(f"      {msg} ...", end="\r", flush=True)


def clear_progress():
    if TTY:
        print(" " * 44, end="\r")


def line(status, label, detail=""):
    print(f"  [{status}] {label}" + (f" - {detail}" if detail else ""))
    return status


def check_python():
    v = sys.version_info
    detail = f"{v.major}.{v.minor}.{v.micro}"
    in_venv = sys.prefix != sys.base_prefix
    line(OK if v >= (3, 9) else FAIL, "python", detail)
    return line(OK if in_venv else WARN, "virtualenv",
                "active" if in_venv else "NOT active - run .\\venv\\Scripts\\Activate.ps1")


def check_packages():
    need = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "PIL", "yaml", "tqdm"]
    optional = {"torch": "needed for real feature extraction (stage 02)",
                "timm": "needed for UNI2 / Virchow2 backbones",
                "cv2": "needed for tiling and some preprocessing"}
    missing, slow = [], []
    for m in need:
        progress(f"importing {m}")
        t0 = time.time()
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
        dt = time.time() - t0
        if dt > 3.0:
            slow.append((m, dt))
    clear_progress()

    line(OK if not missing else FAIL, "required packages",
         "all present" if not missing else f"missing {missing}")
    if slow:
        worst = ", ".join(f"{m} {dt:.0f}s" for m, dt in slow)
        line(WARN, "slow imports", f"{worst} - see the Defender note in the README")

    for m, why in optional.items():
        progress(f"importing {m}")
        try:
            mod = importlib.import_module(m)
            ver = getattr(mod, "__version__", "?")
            extra = ""
            if m == "torch":
                extra = " (CUDA available)" if mod.cuda.is_available() else " (CPU only)"
            clear_progress()
            line(OK, f"optional: {m}", f"{ver}{extra}")
        except ImportError:
            clear_progress()
            line(WARN, f"optional: {m}", f"not installed - {why}")
    return not missing


def check_code():
    from src import data
    has_nested = hasattr(data, "patient_id_from_path")
    has_guard = hasattr(data, "assert_splits_populated")
    line(OK if has_nested else FAIL, "src/data.py nested-layout support",
         "present" if has_nested else "OLD VERSION - cannot read TCGA-UT folders")
    line(OK if has_guard else FAIL, "src/data.py empty-split guard",
         "present" if has_guard else "OLD VERSION - empty splits will pass silently")
    line(OK if (ROOT / "scripts/audit_dataset.py").exists() else WARN,
         "scripts/audit_dataset.py",
         "present" if (ROOT / "scripts/audit_dataset.py").exists() else "missing")
    return has_nested and has_guard


def check_config():
    from src import configs
    try:
        cfg = configs.load(ROOT / "config.yaml")
    except Exception as e:
        return line(FAIL, "config.yaml", str(e)[:60])

    res = cfg.data.get("resolution", "MISSING")
    if res == "MISSING":
        line(WARN, "config resolution key", "absent - add 'resolution: \"0\"' for TCGA-UT")
    elif res is None:
        line(WARN, "config resolution", "null - set to \"0\" before reading TCGA-UT")
    else:
        line(OK, "config resolution", repr(res))
    line(OK, "config backbone", cfg.features.backbone)
    line(OK, "config runs x iters x pop",
         f"{cfg.search.n_runs} x {cfg.search.n_iter} x {cfg.search.n_pop}")
    return cfg


def check_data(cfg):
    tiles = ROOT / cfg.data.tiles_dir
    if not tiles.exists():
        line(WARN, "tile data", f"{cfg.data.tiles_dir} does not exist - nothing downloaded yet")
        return 0

    classes = sorted(p for p in tiles.iterdir() if p.is_dir())
    if not classes:
        line(WARN, "tile data", "folder exists but holds no class subfolders")
        return 0

    total = 0
    print(f"  [{OK}] tile data - {len(classes)} class folder(s):")
    for c in classes:
        n = sum(1 for f in c.rglob("*") if f.suffix.lower() in
                {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
        total += n
        nested = [d.name for d in c.iterdir() if d.is_dir()][:6]
        shape = f"subfolders {nested}" if nested else "flat"
        print(f"           {c.name:<46} {n:>7} images   {shape}")
    return total


def check_features(cfg):
    fdir = ROOT / cfg.features.out_dir
    if not fdir.exists():
        line(WARN, "features", "none extracted yet (stage 02)")
        return False
    found = False
    for backbone_dir in sorted(p for p in fdir.iterdir() if p.is_dir()):
        parts = [f.name for f in backbone_dir.glob("*_features.npy")]
        if parts:
            found = True
            import numpy as np
            shapes = {}
            for f in sorted(backbone_dir.glob("*_features.npy")):
                shapes[f.stem.split("_")[0]] = np.load(f, mmap_mode="r").shape
            line(OK, f"features: {backbone_dir.name}", str(shapes))
    if not found:
        line(WARN, "features", "none extracted yet (stage 02)")
    return found


def next_step(cfg, n_tiles, has_features):
    print("\n" + "-" * 70)
    print("NEXT STEP")
    print("-" * 70)

    if not n_tiles:
        print("  Download one small class from TCGA-UT to verify the format:")
        print("    https://zenodo.org/records/5889558")
        print("    Cholangiocarcinoma.zip is 121 MB - smallest sanity check.")
        print(f"  Extract it so you get {cfg.data.tiles_dir}/Cholangiocarcinoma/0/TCGA-.../*.jpg")
        print("  Then:  python scripts\\audit_dataset.py data\\tiles --resolution 0")
    elif not has_features:
        print("  Data is present. Audit it before extracting:")
        print(f"    python scripts\\audit_dataset.py {cfg.data.tiles_dir} --resolution 0")
        print("  If the verdict is USABLE:")
        print("    python scripts\\01_manifest.py")
        print("    python scripts\\02_extract.py --backbone resnet50")
    else:
        print("  Features exist. Run the search:")
        print("    python scripts\\03_optimize.py --runs 30")
        print("    python scripts\\04_evaluate.py")


def main():
    print("=" * 70)
    print(f"PROJECT DOCTOR  {ROOT.name}")
    print("=" * 70)

    print("\nENVIRONMENT")
    check_python()
    check_packages()

    print("\nCODE VERSION")
    check_code()

    print("\nCONFIG")
    cfg = check_config()
    if not cfg:
        sys.exit(1)

    print("\nDATA")
    n_tiles = check_data(cfg)

    print("\nFEATURES")
    has_features = check_features(cfg)

    next_step(cfg, n_tiles, has_features)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\ninterrupted. If an import was crawling, it is almost")
        print("certainly antivirus scanning the venv - add a Defender")
        print("exclusion for this folder and re-run.")
        sys.exit(130)