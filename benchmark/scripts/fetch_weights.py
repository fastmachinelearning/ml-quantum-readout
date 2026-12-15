#!/usr/bin/env python3
"""Install the reference weights and baseline parameters into $QR_WEIGHTS, verifying sha256.

    python scripts/fetch_weights.py --out $QR_WEIGHTS

All files listed in weights/MANIFEST.json are small and committed in this repository
(their "url" is a repo-relative path), so this copies and verifies; an http(s) url would be
downloaded. Exits 1 on any checksum mismatch.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    man = json.load(open(os.path.join(REPO, "weights", "MANIFEST.json")))
    os.makedirs(a.out, exist_ok=True)
    ok = True
    for name, info in man["files"].items():
        dest = os.path.join(a.out, name)
        if not (os.path.exists(dest) and sha256(dest) == info["sha256"]):
            if info["url"].startswith(("http://", "https://")):
                with urllib.request.urlopen(info["url"]) as r, open(dest, "wb") as f:
                    shutil.copyfileobj(r, f)
            else:
                shutil.copy(os.path.join(REPO, info["url"]), dest)
        good = sha256(dest) == info["sha256"]
        ok &= good
        print(f"{name} [{info['role']}]: {'ok' if good else 'CHECKSUM MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
