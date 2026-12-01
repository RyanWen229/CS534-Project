#!/usr/bin/env python3
"""Download Aeolus 2022, 2023, and 2024 CSVs from Kaggle public download endpoints and verify byte sizes."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

EXPECTED_BYTES = {
    2022: 1782648882,
    2023: 1847433387,
    2024: 1748350586,
}

URL_TEMPLATE = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "flnny123/mfddmulti-modal-flight-delay-dataset"
    "?fileName=Aeolus%2FFlight_Tab%2Fflight_with_weather_{year}.csv"
)


def download_file(url: str, dest: Path) -> None:
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if curl:
        subprocess.run(
            [curl, "-L", "--fail", "--retry", "3", "-o", str(dest), url],
            check=True,
        )
        return
    with urlopen(url) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=str, default="data/raw")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024], choices=[2022, 2023, 2024])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for yr in args.years:
        dest = out_dir / f"flight_with_weather_{yr}.csv"
        expected = EXPECTED_BYTES[yr]
        if dest.exists() and dest.stat().st_size == expected:
            print(f"[download] {dest} already exists with exact byte size ({expected:,} bytes). Skipping.")
            continue
        url = URL_TEMPLATE.format(year=yr)
        print(f"[download] Downloading {dest.name} ({expected / 1e9:.2f} GB) ...", flush=True)
        download_file(url, dest)
        actual = dest.stat().st_size
        if actual != expected:
            raise RuntimeError(
                f"Byte size mismatch for {dest.name}: got {actual:,}, expected {expected:,}"
            )
        print(f"[download] Verified {dest.name}: {actual:,} bytes OK.", flush=True)


if __name__ == "__main__":
    main()
