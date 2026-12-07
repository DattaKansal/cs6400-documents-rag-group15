"""Download and extract the official QASPER v0.3 releases (train/dev and test) into data/raw/."""
import tarfile
import urllib.request

from src.paths import DATA_RAW

BASE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
RELEASES = {
    "qasper-train-dev-v0.3.tgz": ["qasper-train-v0.3.json", "qasper-dev-v0.3.json", "README.md"],
    "qasper-test-and-evaluator-v0.3.tgz": ["qasper-test-v0.3.json", "qasper_evaluator.py", "README-test.md"],
}


def main():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for archive_name, members in RELEASES.items():
        if all((DATA_RAW / f).exists() for f in members):
            print(f"{archive_name}: already in {DATA_RAW}")
            continue
        archive = DATA_RAW / archive_name
        print(f"Downloading {BASE + archive_name}")
        urllib.request.urlretrieve(BASE + archive_name, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(DATA_RAW, members=[m for m in tar.getmembers() if m.name in members])
        print(f"Extracted to {DATA_RAW}")


if __name__ == "__main__":
    main()
