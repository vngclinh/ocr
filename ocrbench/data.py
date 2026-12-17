"""Build a disk-backed page index; never send a whole words.json to the browser."""
import hashlib
import json
import re
import sqlite3
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def safe_child(root, name):
    root = Path(root).resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Path outside configured directory")
    return candidate


def page_key(image):
    return hashlib.sha256(image.encode("utf-8")).hexdigest()[:24]


def fingerprint(path):
    stat = Path(path).stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def reasons(value):
    if isinstance(value, dict):
        return [str(k) for k, enabled in value.items() if enabled]
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip() and v != "false"]
    return []


def normalize_page(raw):
    image = str(raw["image"]).replace("\\", "/")
    # source_pdf is metadata only; never resolve the original Linux path.
    words = []
    for index, word in enumerate(raw.get("words", [])):
        box = word.get("bbox_px")
        if not box or len(box) != 4:
            raise ValueError(f"{image}: word {index} missing bbox_px")
        box = [float(v) for v in box]
        if not all(__import__("math").isfinite(v) for v in box) or box[2] < box[0] or box[3] < box[1]:
            raise ValueError(f"{image}: invalid bbox_px at word {index}")
        checks = reasons(word.get("check"))
        words.append({**word, "text": str(word.get("text", "")), "bbox": box,
                      "order": word.get("order", index), "check": checks,
                      "label": "text_check" if checks else "text",
                      "suspect": word.get("suspect") in (True, "true", 1)})
    width, height = int(raw["width_px"]), int(raw["height_px"])
    if width <= 0 or height <= 0:
        raise ValueError(f"{image}: invalid page dimensions")
    return {**{k: v for k, v in raw.items() if k != "words"},
            "image": image, "width": width, "height": height, "words": words,
            "document": re.sub(r"_p\d{4,}$", "", Path(image).stem)}


class Catalog:
    def __init__(self, data_root, cache_root=".ocr_cache"):
        self.root = Path(data_root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Data directory does not exist: {self.root}")
        self.datasets = {}
        directories = [self.root] if (self.root / "words.json").is_file() else sorted(self.root.iterdir())
        for folder in directories:
            if folder.is_dir() and (folder / "words.json").is_file():
                self.datasets[folder.name] = folder.resolve()
        if not self.datasets:
            raise ValueError(f"No <dataset>/words.json in {self.root}")
        cache_root = Path(cache_root).resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(str(self.root).encode()).hexdigest()[:16]
        self.db_path = cache_root / f"catalog-{key}.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS datasets (name TEXT PRIMARY KEY, signature TEXT, metadata TEXT);
                CREATE TABLE IF NOT EXISTS pages (
                    dataset TEXT, idx INTEGER, image TEXT, payload TEXT,
                    PRIMARY KEY(dataset, idx), UNIQUE(dataset, image));
            """)

    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=60)
        db.row_factory = sqlite3.Row
        return db

    def ensure(self, dataset):
        folder = self.datasets[dataset]
        signature = fingerprint(folder / "words.json")
        with self.connect() as db:
            old = db.execute("SELECT signature FROM datasets WHERE name=?", (dataset,)).fetchone()
            if old and old[0] == signature:
                return
            print(f"Indexing {dataset}/words.json ...", flush=True)
            source = read_json(folder / "words.json")
            db.execute("DELETE FROM pages WHERE dataset=?", (dataset,))
            for index, raw in enumerate(source["pages"]):
                page = normalize_page(raw)
                self.image_path(dataset, page["image"])  # validate every stored path
                db.execute("INSERT INTO pages VALUES (?,?,?,?)",
                           (dataset, index, page["image"], json.dumps(page, ensure_ascii=False)))
            metadata = {k: v for k, v in source.items() if k != "pages"}
            db.execute("INSERT OR REPLACE INTO datasets VALUES (?,?,?)",
                       (dataset, signature, json.dumps(metadata, ensure_ascii=False)))

    def image_path(self, dataset, image):
        # words.json normally stores a basename; accept images/foo.png as well.
        image = str(image).replace("\\", "/")
        if image.startswith("images/"):
            image = image[7:]
        return safe_child(self.datasets[dataset] / "images", image)

    def page(self, dataset, index):
        self.ensure(dataset)
        with self.connect() as db:
            row = db.execute("SELECT payload FROM pages WHERE dataset=? AND idx=?", (dataset, index)).fetchone()
        if row is None:
            raise KeyError("Page not found")
        page = json.loads(row[0])
        page["index"] = index
        page["image_exists"] = self.image_path(dataset, page["image"]).is_file()
        return page

    def iter_pages(self, dataset):
        self.ensure(dataset)
        with self.connect() as db:
            cursor = db.execute("SELECT idx,payload FROM pages WHERE dataset=? ORDER BY idx", (dataset,))
            for row in cursor:
                page = json.loads(row[1])
                page["index"] = row[0]
                page["image_exists"] = self.image_path(dataset, page["image"]).is_file()
                yield page

    def listing(self, dataset):
        pages = []
        for page in self.iter_pages(dataset):
            pages.append({k: page[k] for k in ("index", "image", "document", "width", "height", "image_exists")} | {
                "n_words": len(page["words"]),
                "n_check": sum(bool(w["check"]) for w in page["words"]),
                "n_suspect": sum(w["suspect"] for w in page["words"])})
        return pages

    def audit(self, selected=None):
        output = []
        for dataset in selected or self.datasets:
            pages = self.listing(dataset)
            with self.connect() as db:
                meta = json.loads(db.execute("SELECT metadata FROM datasets WHERE name=?", (dataset,)).fetchone()[0])
            output.append({"dataset": dataset, "pages": len(pages),
                           "images": sum(p["image_exists"] for p in pages),
                           "words": sum(p["n_words"] for p in pages),
                           "text_check": sum(p["n_check"] for p in pages),
                           "suspect": sum(p["n_suspect"] for p in pages),
                           "empty_gt": [p["image"] for p in pages if not p["n_words"]],
                           "missing_images": [p["image"] for p in pages if not p["image_exists"]],
                           "metadata": meta})
        return output
