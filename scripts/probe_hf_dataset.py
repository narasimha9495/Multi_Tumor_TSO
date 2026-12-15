import argparse
import json
import re
import sys
import urllib.error
import urllib.request

BARCODE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", re.IGNORECASE)
API = "https://huggingface.co/api/datasets"


def get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), dict(r.headers)


def list_shards(repo, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for path in ("data", ""):
        url = f"{API}/{repo}/tree/main/{path}".rstrip("/")
        try:
            body, _ = get(url, headers)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(
                    f"\n  {e.code} from the Hub. This dataset is gated.\n"
                    f"  Accept the terms at https://huggingface.co/datasets/{repo}\n"
                    f"  then run:  hf auth login\n"
                    f"  and pass the token:  --token hf_xxx\n")
            continue
        entries = json.loads(body)
        tars = [e["path"] for e in entries if e.get("path", "").endswith(".tar")]
        if tars:
            return sorted(tars)
    raise SystemExit("  No .tar shards found in the repo tree.")


def tar_names(blob):
    """Walk 512-byte tar headers and yield entry names until the data runs out."""
    names, off = [], 0
    while off + 512 <= len(blob):
        header = blob[off:off + 512]
        if header[:1] == b"\0":
            break
        name = header[:100].rstrip(b"\0").decode("utf-8", "replace")
        try:
            size = int(header[124:136].rstrip(b"\0 ").decode() or "0", 8)
        except ValueError:
            break
        if name:
            names.append(name)
        off += 512 + ((size + 511) // 512) * 512
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="dakomura/tcga-ut")
    ap.add_argument("--kb", type=int, default=32, help="how much of the shard to read")
    ap.add_argument("--token", default=None, help="HuggingFace token, if gated")
    args = ap.parse_args()

    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}

    print(f"listing shards in {args.repo} ...")
    shards = list_shards(args.repo, args.token)
    print(f"  {len(shards)} tar shard(s); first few:")
    for s in shards[:4]:
        print(f"    {s}")

    target = shards[0]
    url = f"https://huggingface.co/datasets/{args.repo}/resolve/main/{target}"
    print(f"\nreading first {args.kb} KB of {target} ...")

    try:
        blob, hdrs = get(url, {**headers, "Range": f"bytes=0-{args.kb * 1024 - 1}"})
    except urllib.error.HTTPError as e:
        raise SystemExit(f"  {e.code} fetching the shard: {e.reason}")

    total = hdrs.get("Content-Range", "").split("/")[-1]
    print(f"  got {len(blob)} bytes of {total or 'unknown'}")

    names = tar_names(blob)
    if not names:
        raise SystemExit("  Could not parse tar headers - shard may be compressed.")

    print(f"\nfirst {min(len(names), 8)} entry name(s):")
    for n in names[:8]:
        print(f"    {n}")

    hits = [n for n in names if BARCODE.search(n)]
    print("\n" + "=" * 62)
    if hits:
        found = sorted({BARCODE.search(n).group(0).upper() for n in hits})
        print("VERDICT: patient barcodes ARE in the sample keys")
        print(f"  {len(hits)}/{len(names)} entries carry one, e.g. {found[:4]}")
        print("  Slide-level aggregation and our own splits are both possible.")
        print("  -> use the HuggingFace copy.")
    else:
        print("VERDICT: NO barcode in the sample keys")
        print("  The shards identify a class but not a patient, so slide-level")
        print("  aggregation is impossible and we could not re-split.")
        print("  -> the official internal split is still patient-level and safe")
        print("     to use as-is, but drop slide-level aggregation, OR fall")
        print("     back to the Zenodo per-class zips which keep barcodes in")
        print("     the folder path.")
    print("=" * 62)


if __name__ == "__main__":
    main()