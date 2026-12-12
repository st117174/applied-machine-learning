"""Pin the language model and original exam forms by content hash."""

from pathlib import Path
import hashlib, json, os, subprocess, zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CACHE = Path(os.environ.get("CHEM_CACHE", Path.home() / ".cache/spbu-chemistry"))
MODEL = CACHE / "model"
REVISION = "1c6cbae21f8c38830ce337972b46fdae7b18eaaa"
URL = "https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-mlx-2bit/resolve/" + REVISION + "/"
HASH = {
    2026: "bbfac3ac73ef998b77c4db3a85c34eb8e0994326c968d5f17c8f2d6a607d5c59",
    2027: "e27a5775d0f088c2a86d5a9b8c5dd1dc4c5f643c4c7f7059f0167e0eb087c052",
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["curl", "-fsSL", "--retry", "4", url, "-o", target], check=True)


def model_files():
    for name, h in json.loads((ROOT / "config/checksums.json").read_text()).items():
        target = MODEL / name
        if not target.is_file():
            download(URL + name, target)
        if digest(target) != h:
            raise ValueError(f"Unexpected model file: {name}")


def paper(year):
    path = CACHE / "papers" / f"{year}.pdf"
    if not path.exists():
        archive = path.with_suffix(".zip")
        download(
            f"https://doc.fipi.ru/ege/demoversii-specifikacii-kodifikatory/{year}/hi_11_{year}.zip",
            archive,
        )
        with zipfile.ZipFile(archive) as files:
            for name in files.namelist():
                if name.lower().endswith(".pdf"):
                    content = files.read(name)
                    if hashlib.sha256(content).hexdigest() == HASH[year]:
                        path.write_bytes(content)
                        break
    if not path.is_file() or digest(path) != HASH[year]:
        raise ValueError(
            f"FIPI file changed. Restore the original {year} PDF matching the protocol."
        )
    return path
