"""Download and extract the official QASPER v0.3 train/dev release into data/raw/."""
import tarfile
import urllib.request

from src.paths import DATA_RAW

URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
EXPECTED = ["qasper-train-v0.3.json", "qasper-dev-v0.3.json"]


def main():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if all((DATA_RAW / f).exists() for f in EXPECTED):
        print(f"QASPER already in {DATA_RAW}")
        return
    archive = DATA_RAW / "qasper-train-dev-v0.3.tgz"
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(DATA_RAW, members=[m for m in tar.getmembers() if m.name in EXPECTED + ["README.md"]])
    print(f"Extracted to {DATA_RAW}")


if __name__ == "__main__":
    main()
