#!/usr/bin/env python3
"""Evaluate local PP-OCRv6 small weights on DPI_300; resumable page artifacts."""
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ocrbench.data import Catalog, fingerprint, page_key, read_json, write_json


def package_versions():
    result = {"python": platform.python_version()}
    for name in ("paddlepaddle", "paddlepaddle-gpu", "paddleocr", "numpy", "shapely"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def weight_signatures(folder):
    if not folder:
        return None
    folder = Path(folder).resolve()
    return {"path": str(folder), "files": {p.name: fingerprint(p) for p in sorted(folder.glob("inference.*")) if p.is_file()}}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="DPI_300 root, or a single dataset directory")
    parser.add_argument("--dataset", nargs="+", help="Dataset names; default all")
    parser.add_argument("--det-model", required=True, help="Local Paddle inference weight folder")
    parser.add_argument("--rec-model", help="Required for --mode ocr")
    parser.add_argument("--mode", choices=["det", "ocr"], default="det")
    parser.add_argument("--out", default="results/ppocrv6_small", help="One run directory")
    parser.add_argument("--device", default="cpu", help="cpu or gpu:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Pages per dataset; 0=all")
    parser.add_argument("--shuffle", action="store_true", help="Seeded shuffle before --limit, independently per dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Reuse successful pages with identical inputs/config")
    parser.add_argument("--limit-side-len", type=int)
    parser.add_argument("--limit-type", choices=["min", "max"])
    parser.add_argument("--thresh", type=float)
    parser.add_argument("--box-thresh", type=float)
    parser.add_argument("--unclip-ratio", type=float)
    parser.add_argument("--max-candidates", type=int, default=None, help="DB contours, det mode only")
    parser.add_argument("--rec-score-thresh", type=float, default=0.0)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--coverage", type=float, default=0.5)
    parser.add_argument("--exclude-suspect", action="store_true")
    parser.add_argument("--include-empty-gt", action="store_true", help="Count empty GT pages as annotated negatives")
    parser.add_argument("--ignore-case", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "ocr" and not args.rec_model:
        parser.error("--mode ocr requires --rec-model")
    if args.mode == "ocr" and args.max_candidates is not None:
        parser.error("--max-candidates is available only in det mode")
    if args.limit < 0 or args.threads < 1:
        parser.error("--limit must be >=0 and --threads >=1")
    for key in ("iou", "coverage", "thresh", "box_thresh", "rec_score_thresh"):
        value = getattr(args, key)
        if value is not None and not 0 < value <= 1 and not (key == "rec_score_thresh" and value == 0):
            parser.error(f"--{key.replace('_', '-')} must be in (0,1]")
    if args.limit_side_len is not None and args.limit_side_len < 32:
        parser.error("--limit-side-len must be >=32")
    if args.unclip_ratio is not None and args.unclip_ratio <= 0:
        parser.error("--unclip-ratio must be >0")
    return args


def save_progress(out, config, rows, complete=False):
    from ocrbench.metrics import summarize
    datasets = sorted({r["dataset"] for r in rows})
    payload = {"config": config, "complete": complete, "summary": summarize(rows),
               "datasets": {d: summarize([r for r in rows if r["dataset"] == d]) for d in datasets},
               "pages": rows}
    write_json(out / "summary.json", payload)
    # Compact progress records contain metrics but not the polygons/text arrays.
    with (out / "pages.tsv").open("w", encoding="utf-8-sig", newline="") as stream:
        columns = ["dataset", "image", "status", "time_ms", "gt_words", "pred_lines", "pred_words", "error"]
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compact_record(record):
    """Summary keeps counts; detailed matches and coverage stay in page JSON."""
    compact = {k: v for k, v in record.items() if k not in ("prediction", "image_signature", "evaluation")}
    if "evaluation" in record:
        assessment = record["evaluation"]
        compact["evaluation"] = {k: v for k, v in assessment.items()
                                 if k not in ("gt_orders", "line_proxy", "word_coverage_by_lines", "word")}
        for group in ("line_proxy", "word_coverage_by_lines", "word"):
            if group in assessment:
                compact["evaluation"][group] = {k: v for k, v in assessment[group].items()
                                                  if k in ("metrics", "end_to_end")}
    return compact


def main(argv=None):
    args = parse_args(argv)
    from ocrbench.engines import DetectionEngine, OCREngine, validate_weights
    from ocrbench.metrics import evaluate
    catalog = Catalog(args.data)
    selected = args.dataset or list(catalog.datasets)
    for name in selected:
        if name not in catalog.datasets:
            raise ValueError(f"Unknown dataset: {name}")
    validate_weights(args.det_model, require_yaml=args.mode == "ocr")
    if args.rec_model:
        validate_weights(args.rec_model, require_yaml=args.mode == "ocr")
    out = Path(args.out).resolve()
    # Output must never replace dataset assets or be used as a dataset directory.
    if out == catalog.root or any(out == d for d in catalog.datasets.values()):
        raise ValueError("--out must be a separate run directory")
    config = {k: v for k, v in vars(args).items() if k not in ("resume", "out", "data")}
    config.update({"data": str(catalog.root), "datasets": selected,
                   "data_signatures": {d: fingerprint(catalog.datasets[d] / "words.json") for d in selected},
                   "weights": {"det": weight_signatures(args.det_model), "rec": weight_signatures(args.rec_model)},
                   "versions": package_versions(), "schema": 2})
    if (out / "run.json").exists():
        old = read_json(out / "run.json")
        if old["config"] != config:
            raise ValueError("Run directory has different config/data/weights/versions. Choose a new --out.")
        if not args.resume:
            raise ValueError("Run exists. Use --resume or choose a new --out.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty and has no run.json. Choose a new --out.")
    out.mkdir(parents=True, exist_ok=True)
    engine = OCREngine(args) if args.mode == "ocr" else DetectionEngine(args)
    write_json(out / "run.json", {"config": config, "engine_config": engine.cfg,
                                  "created_at": datetime.now(timezone.utc).isoformat()})
    rows = []
    interrupted = False
    completed = False
    try:
        for dataset in selected:
            pages = catalog.listing(dataset)
            if args.shuffle:
                random.Random(args.seed).shuffle(pages)
            if args.limit:
                pages = pages[:args.limit]
            for position, item in enumerate(pages, 1):
                page = catalog.page(dataset, item["index"])
                image_path = catalog.image_path(dataset, page["image"])
                image_signature = fingerprint(image_path) if image_path.is_file() else None
                result_path = out / "pages" / dataset / (page_key(page["image"]) + ".json")
                previous = read_json(result_path) if args.resume and result_path.is_file() else None
                if previous and previous["status"] == "ok" and previous.get("image_signature") == image_signature:
                    record = previous
                    print(f"[{dataset} {position}/{len(pages)}] cached {page['image']}", flush=True)
                else:
                    record = {"dataset": dataset, "index": page["index"], "image": page["image"],
                              "image_signature": image_signature, "status": "missing_image", "time_ms": 0.0,
                              "gt_words": len(page["words"]), "pred_lines": 0, "pred_words": 0}
                    if page["image_exists"]:
                        try:
                            start = time.perf_counter()
                            prediction = engine.predict(image_path)
                            record["time_ms"] = round((time.perf_counter() - start) * 1000, 2)
                            if (prediction["actual_width"], prediction["actual_height"]) != (page["width"], page["height"]):
                                raise ValueError("PNG dimensions disagree with words.json; refusing mismatched coordinates")
                            record.update({"status": "ok", "prediction": prediction,
                                           "pred_lines": len(prediction["lines"]), "pred_words": len(prediction["words"]),
                                           "evaluation": evaluate(page, prediction, args.iou, args.coverage,
                                               args.exclude_suspect, args.include_empty_gt, not args.ignore_case)})
                        except Exception as error:
                            record.update({"status": "error", "error": f"{type(error).__name__}: {error}"})
                    write_json(result_path, record)
                    print(f"[{dataset} {position}/{len(pages)}] {record['status']} {page['image']} "
                          f"({record['time_ms']:.0f} ms) {record.get('error', '')}", flush=True)
                rows.append(compact_record(record) | {
                    "result": result_path.relative_to(out).as_posix()})
                if len(rows) % 10 == 0:
                    save_progress(out, config, rows)
        completed = True
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; completed page results are saved. Resume with --resume.", flush=True)
    finally:
        save_progress(out, config, rows, complete=completed)
    summary = read_json(out / "summary.json")["summary"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results: {out}")
    return 130 if interrupted else (1 if summary["error"] else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
