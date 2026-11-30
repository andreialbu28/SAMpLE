#!/usr/bin/env python3
"""
download_data.py — fetches the datasets of the two SAMpLE case studies.

The raw CSVs are not stored in the repository: they are downloaded from the
UCI Machine Learning Repository (CC BY 4.0) and verified with a SHA-256 hash.
Each one lands in examples/<case study>/data/.

Usage:
    python examples/download_data.py                  # both datasets
    python examples/download_data.py tetuan_power     # one dataset
    python examples/download_data.py --list
"""

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent

DATASETS = {
    "tetuan_power": {
        "description": "Power Consumption of Tetouan City (UCI #849)",
        "url": "https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip",
        "member": "Tetuan City power consumption.csv",
        "dest": "tetuan_power_consumption.csv",
        "sha256": "ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40",
    },
    "uci_appliances": {
        "description": "Appliances Energy Prediction (UCI #374)",
        "url": "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "member": "energydata_complete.csv",
        "dest": "uci_appliances_energy.csv",
        "sha256": "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d",
    },
}


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(name: str, force: bool = False) -> None:
    info = DATASETS[name]
    dest = EXAMPLES / name / "data" / info["dest"]
    if dest.exists() and not force:
        if sha256_of(dest.read_bytes()) == info["sha256"]:
            print(f"[data] {name}: already present ({dest.name})")
            return
        print(f"[data] {name}: {dest.name} exists but its hash differs — re-downloading")

    print(f"[data] {name}: downloading {info['url']}")
    try:
        with urllib.request.urlopen(info["url"], timeout=120) as resp:
            archive = resp.read()
    except OSError as exc:
        sys.exit(f"[data] download failed: {exc}\n"
                 f"       Fetch it manually from the URL above and save the CSV as {dest}")

    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        content = zf.read(info["member"])

    digest = sha256_of(content)
    if digest != info["sha256"]:
        sys.exit(f"[data] {name}: checksum mismatch\n"
                 f"       expected {info['sha256']}\n       got      {digest}\n"
                 f"       The upstream file may have changed; nothing was written.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    print(f"[data] {name}: saved {dest}  ({len(content) / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the SAMpLE datasets.")
    parser.add_argument("names", nargs="*", help=f"datasets to fetch (default: all) — {', '.join(DATASETS)}")
    parser.add_argument("--list", action="store_true", help="list the available datasets and exit")
    parser.add_argument("--force", action="store_true", help="download again even if the file is present")
    args = parser.parse_args()

    if args.list:
        for name, info in DATASETS.items():
            print(f"{name:<16} {info['description']}  →  examples/{name}/data/{info['dest']}")
        return

    names = args.names or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        sys.exit(f"unknown dataset(s): {', '.join(unknown)}  (available: {', '.join(DATASETS)})")
    for name in names:
        download(name, force=args.force)


if __name__ == "__main__":
    main()
