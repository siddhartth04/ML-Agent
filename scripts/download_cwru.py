"""
Download CWRU Bearing Dataset — Normal + 12k Drive End fault data.

Organises files into:
  data/cwru/normal/   — Normal_0..3
  data/cwru/inner/    — IR* files
  data/cwru/outer/    — OR* files
  data/cwru/ball/     — B* files
"""

import pathlib
import sys
import time

import requests
from bs4 import BeautifulSoup

BASE = "https://engineering.case.edu"
PAGES = {
    "normal":    BASE + "/bearingdatacenter/normal-baseline-data",
    "fault_12k": BASE + "/bearingdatacenter/12k-drive-end-bearing-fault-data",
}

DATA_ROOT = pathlib.Path("data/cwru")


def fault_dir(label: str) -> pathlib.Path:
    label_lower = label.lower()
    if label_lower.startswith("ir"):
        return DATA_ROOT / "inner"
    if label_lower.startswith("b"):
        return DATA_ROOT / "ball"
    if label_lower.startswith("or"):
        return DATA_ROOT / "outer"
    return DATA_ROOT / "normal"


def scrape_links(url: str) -> list[tuple[str, str]]:
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    return [
        (a.text.strip(), a["href"])
        for a in soup.find_all("a", href=True)
        if a["href"].endswith(".mat")
    ]


def download(label: str, url: str, dest: pathlib.Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    filename = dest / f"{label}.mat"
    if filename.exists():
        print(f"  [skip]  {filename.name} already exists")
        return
    print(f"  [get]   {label} -> {filename}")
    r = requests.get(url, timeout=60, stream=True)
    r.raise_for_status()
    with open(filename, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    time.sleep(0.2)   # be polite to the server


def main() -> None:
    all_files: list[tuple[str, str, pathlib.Path]] = []

    print("Scraping CWRU download pages ...")
    for page_name, page_url in PAGES.items():
        links = scrape_links(page_url)
        print(f"  Found {len(links)} files on {page_name} page")
        for label, url in links:
            if page_name == "normal":
                dest = DATA_ROOT / "normal"
            else:
                dest = fault_dir(label)
            all_files.append((label, url, dest))

    total = len(all_files)
    print(f"\nDownloading {total} files ...\n")
    for i, (label, url, dest) in enumerate(all_files, 1):
        print(f"[{i}/{total}]", end=" ")
        try:
            download(label, url, dest)
        except Exception as exc:
            print(f"  [ERROR] {label}: {exc}")

    print("\nDone. Directory layout:")
    for sub in ("normal", "inner", "outer", "ball"):
        d = DATA_ROOT / sub
        count = len(list(d.glob("*.mat"))) if d.exists() else 0
        print(f"  data/cwru/{sub}/  — {count} .mat files")


if __name__ == "__main__":
    main()
