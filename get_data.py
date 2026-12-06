"""Download and checksum the public datasets this repo reads.

    python get_data.py               # Stringer single-trial gratings (6 files, ~5.4 GB) + calcium_split.npz (~10 MB)
    python get_data.py --only small  # calcium_split.npz only

Files that already exist with the right MD5 are not downloaded again.
Stringer et al. (2021) data: Janelia figshare, DOI 10.25378/janelia.8279387.v3, CC BY-NC 4.0.
calcium_split.npz: Neuromatch Academy copy of the same study's trial-averaged data (OSF p3aeb).
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
STRINGER = [  # (session, figshare file id, size in bytes, md5)
    ("GT1_2019_04_17_1", 15479342, 1050364757, "7d4c5d023b7e1103d8e999d3139252ae"),
    ("GT2_2019_04_17_1", 15479336, 912725308, "847bf8984199793967de228e334b07fd"),
    ("GT3_2019_04_17_1", 15479333, 598429165, "de37fd0c061414b51714b69fae513bf9"),
    ("TX38_2019_05_02_2", 15479330, 928951598, "2614742251e6105f328b51739cfcf87f"),
    ("TX39_2019_05_02_1", 15568634, 842772380, "c176195ad8f7273aa97e9951d45f023d"),
    ("TX40_2019_05_02_1", 15568649, 1048886433, "d752307a408a114993ed98f6ec57eb5f"),
]
SMALL = ("https://osf.io/p3aeb/download", DATA / "calcium_split.npz", "b3f7245c6221234a676b71a1f43c3bb5")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, expected):
    if path.exists() and md5(path) == expected:
        print("ok (already present)", path.relative_to(DATA.parent))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    print("downloading", url, "->", path.relative_to(DATA.parent), flush=True)
    urllib.request.urlretrieve(url, part)
    got = md5(part)
    if got != expected:
        part.unlink()
        sys.exit(f"MD5 mismatch for {path.name}: got {got}, expected {expected}")
    part.replace(path)
    print("ok", path.relative_to(DATA.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "small"], default="all")
    args = parser.parse_args()
    fetch(*SMALL)
    if args.only == "all":
        for session, file_id, _, digest in STRINGER:
            name = f"gratings_static_{session}"
            fetch(f"https://ndownloader.figshare.com/files/{file_id}", DATA / "stringer_single_trial" / name / f"{name}.npy", digest)


if __name__ == "__main__":
    main()
