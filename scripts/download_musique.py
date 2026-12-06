"""Download pinned MuSiQue-Ans train/dev JSONL files from a public mirror."""
from __future__ import annotations

import hashlib
import subprocess

from src.data.musique import RAW_FILES
from src.paths import DATA_RAW

REVISION = "a7d9f9a"
BASE_URL = f"https://huggingface.co/datasets/voidful/MuSiQue/resolve/{REVISION}"
EXPECTED_SHA256 = {
    "musique_ans_v1.0_train.jsonl": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    "musique_ans_v1.0_dev.jsonl": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
}


def main():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for filename in RAW_FILES.values():
        destination = DATA_RAW / filename
        if not destination.exists():
            print(f"Downloading {filename} ...")
            partial = destination.with_suffix(destination.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                            "--output", str(partial), f"{BASE_URL}/{filename}"], check=True)
            partial.replace(destination)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256[filename]:
            raise ValueError(f"checksum mismatch for {filename}: {digest}")
        print(f"{filename}: {destination.stat().st_size:,} bytes sha256={digest}")


if __name__ == "__main__":
    main()
