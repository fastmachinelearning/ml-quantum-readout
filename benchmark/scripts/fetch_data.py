#!/usr/bin/env python3
"""Download the dataset from Zenodo (10.5281/zenodo.14427490), verify md5, record the revision.

    python scripts/fetch_data.py --out $QR_DATA                  # ~12.3 GB
    python scripts/fetch_data.py --out $QR_DATA --from-local DIR # copy/link an existing copy

Each file's md5 is checked against the value published by Zenodo (also pinned in
qrbench.data.FILES); exits 1 on any mismatch. Writes DATASET_REVISION.json (record id,
DOI, version metadata, per-file md5, retrieval date) into --out.
"""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qrbench.data import FILES, ZENODO_DOI, ZENODO_RECORD  # noqa: E402

API = f"https://zenodo.org/api/records/{ZENODO_RECORD}"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--from-local", help="directory already holding the four .npy files (symlinked)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = json.load(urllib.request.urlopen(API)) if not a.from_local else None
    urls = {f["key"]: f["links"]["self"] for f in rec["files"]} if rec else {}
    if rec:
        published = {f["key"]: f["checksum"].split(":", 1)[1] for f in rec["files"]}
        if published != FILES:
            sys.exit(f"Zenodo record changed: {published} != pinned {FILES}")
    ok = True
    for name, want in FILES.items():
        dest = os.path.join(a.out, name)
        if not os.path.exists(dest):
            if a.from_local:
                os.symlink(os.path.abspath(os.path.join(a.from_local, name)), dest)
            else:
                print(f"downloading {name} ...", flush=True)
                with urllib.request.urlopen(urls[name]) as r, open(dest + ".part", "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 24)
                os.replace(dest + ".part", dest)
        got = md5(dest)
        ok &= got == want
        print(f"{name}: {'ok' if got == want else f'MD5 MISMATCH (got {got})'}")
    with open(os.path.join(a.out, "DATASET_REVISION.json"), "w") as f:
        json.dump({"zenodo_record": ZENODO_RECORD, "doi": ZENODO_DOI,
                   "zenodo_revision": rec.get("revision") if rec else None,
                   "zenodo_updated": rec.get("updated") if rec else None,
                   "md5": FILES, "verified": ok, "source": "local copy" if a.from_local else API,
                   "retrieved": datetime.date.today().isoformat()}, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
