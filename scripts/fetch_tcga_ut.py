import argparse
import json
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO = "dakomura/tcga-ut"
API = f"https://huggingface.co/api/datasets/{REPO}"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
SHARD_RE = re.compile(r"dataset_(internal|external)_(train|valid|test)_part(\d+)\.tar$")
BARCODE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)


def auth(token):
    return {"Authorization": f"Bearer {token}"} if token else {}


def api_get(url, token=None):
    req = urllib.request.Request(url, headers=auth(token))
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def list_shards(token=None):
    entries = api_get(f"{API}/tree/main/data", token)
    out = []
    for e in entries:
        m = SHARD_RE.search(e.get("path", ""))
        if m:
            out.append({"path": e["path"], "config": m.group(1),
                        "split": m.group(2), "part": int(m.group(3)),
                        "size": e.get("size", 0)})
    return sorted(out, key=lambda s: (s["config"], s["split"], s["part"]))


def class_names(token=None):
    """Recover label index -> cancer name from the dataset card metadata."""
    try:
        info = api_get(f"{API}", token)
        for cfg in info.get("cardData", {}).get("dataset_info", []) or []:
            for feat in cfg.get("features", []):
                if feat.get("name") in ("label", "json") and "names" in str(feat):
                    names = feat.get("class_label", {}).get("names")
                    if names:
                        return {int(k): v for k, v in names.items()} \
                            if isinstance(names, dict) else dict(enumerate(names))
    except Exception:
        pass
    return None


def download(url, dest, token=None, retries=6):
    """Range-resuming download. Returns bytes fetched this call."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = auth(token)
        if have:
            headers["Range"] = f"bytes={have}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                total = r.headers.get("Content-Range", "").split("/")[-1]
                total = int(total) if total.isdigit() else \
                    (have + int(r.headers.get("Content-Length", 0)))
                mode = "ab" if have and r.status == 206 else "wb"
                if mode == "wb":
                    have = 0

                t0, last = time.time(), have
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - t0 > 2:
                            rate = (have - last) / (time.time() - t0) / 1024
                            pct = 100 * have / total if total else 0
                            print(f"    {have/1e6:7.1f} MB  {pct:5.1f}%  "
                                  f"{rate:6.0f} KB/s", end="\r", flush=True)
                            t0, last = time.time(), have
            print(" " * 48, end="\r")

            # A server can close the connection early and still look like a
            # clean end-of-stream - which is how a truncated file gets
            # renamed and treated as complete. Only accept a full length.
            if total and have < total:
                raise ConnectionError(
                    f"stream ended with {total - have} bytes missing")

            part.rename(dest)
            return have

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                ConnectionError, OSError) as e:
            wait = min(2 ** attempt, 30)
            got = part.stat().st_size if part.exists() else 0
            print(f"    interrupted at {got/1e6:.1f} MB ({type(e).__name__}: "
                  f"{e}); retry {attempt}/{retries} in {wait}s")
            if attempt == retries:
                raise
            time.sleep(wait)


def extract(tar_path, out_dir, split, names=None, index=None):
    """
    Unpack one shard into <out_dir>/<class>/<slide_barcode>_<region>.jpg
    and record each tile's official split assignment.
    """
    written = 0
    pending = {}

    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            if ext not in ("jpg", "json"):
                continue
            pending.setdefault(key, {})[ext] = member

            entry = pending[key]
            if "jpg" not in entry or "json" not in entry:
                continue

            meta = json.loads(tf.extractfile(entry["json"]).read())
            label = meta.get("label")
            cls = (names or {}).get(label, f"class_{label:02d}"
                                     if isinstance(label, int) else str(label))

            slide = key.split("/")[0]
            region = key.split("/")[-1]
            m = BARCODE.match(slide)
            patient = m.group(1).upper() if m else slide

            dest = Path(out_dir) / cls / f"{slide}_{region}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(tf.extractfile(entry["jpg"]).read())

            if index is not None:
                index.append({"path": str(dest), "label": cls,
                              "patient": patient, "slide": slide,
                              "official_split": split})
            written += 1
            del pending[key]

    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="internal", choices=["internal", "external"])
    ap.add_argument("--split", default=None, choices=["train", "valid", "test"],
                    help="only this split; default is all three")
    ap.add_argument("--max-shards", type=int, default=None,
                    help="stop after N shards - use a small number to test")
    ap.add_argument("--out", default="data/tiles")
    ap.add_argument("--cache", default="data/shards")
    ap.add_argument("--token", default=None, help="HuggingFace token if gated")
    ap.add_argument("--keep-shards", action="store_true",
                    help="keep the .tar files after extracting (uses ~2x disk)")
    ap.add_argument("--list", action="store_true", help="show shards and exit")
    args = ap.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    shards = list_shards(token)

    if args.list:
        by = {}
        for s in shards:
            k = (s["config"], s["split"])
            by.setdefault(k, [0, 0])
            by[k][0] += 1
            by[k][1] += s["size"]
        print(f"{'config':<10}{'split':<8}{'shards':>8}{'size':>12}")
        for (c, sp), (n, sz) in sorted(by.items()):
            print(f"{c:<10}{sp:<8}{n:>8}{sz/1e9:>10.1f} GB")
        print("\ninternal and external hold the SAME patches, split differently.")
        print("Fetch ONE config only.")
        return

    want = [s for s in shards if s["config"] == args.config
            and (args.split is None or s["split"] == args.split)]
    if args.max_shards:
        want = want[:args.max_shards]

    total_bytes = sum(s["size"] for s in want)
    print(f"{len(want)} shard(s), {total_bytes/1e9:.1f} GB, config={args.config}"
          + (f", split={args.split}" if args.split else ""))

    names = class_names(token)
    print(f"class names: {'recovered from card' if names else 'NOT found - using class_NN'}")

    cache, out = ROOT / args.cache, ROOT / args.out
    index, done = [], 0

    for i, s in enumerate(want, 1):
        dest = cache / Path(s["path"]).name
        print(f"\n[{i}/{len(want)}] {dest.name}  ({s['size']/1e6:.0f} MB)")

        if dest.exists():
            print("    already downloaded")
        else:
            download(f"{RESOLVE}/{s['path']}", dest, token)

        n = extract(dest, out, s["split"], names, index)
        done += n
        print(f"    extracted {n} tiles")

        if not args.keep_shards:
            dest.unlink()

    if index:
        import pandas as pd
        idx_path = ROOT / "runs" / "manifest"
        idx_path.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(index)
        csv = idx_path / f"official_split_{args.config}.csv"
        if csv.exists():
            df = pd.concat([pd.read_csv(csv), df], ignore_index=True).drop_duplicates("path")
        df.to_csv(csv, index=False)

        print(f"\n{done} tiles, {df.patient.nunique()} patients, "
              f"{df.slide.nunique()} slides, {df.label.nunique()} classes")
        print(f"official split recorded -> {csv}")
        print("\nnext:  python scripts\\audit_dataset.py data\\tiles")


if __name__ == "__main__":
    main()