#!/usr/bin/env python3
"""Local HTTP viewer. No third-party packages required."""
import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ocrbench.data import Catalog, fingerprint, page_key, read_json, safe_child, write_json

STATIC = Path(__file__).parent / "web"


def available_runs(results_root):
    root = Path(results_root).resolve()
    paths = [root] if (root / "run.json").is_file() else sorted(p.parent for p in root.glob("*/run.json"))
    return {p.name: p for p in paths}


def make_handler(catalog, results_root):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if args and str(args[1]) != "200":
                super().log_message(format, *args)

        def send_json(self, value, status=200):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_file(self, path, media_type=None):
            if not path.is_file():
                self.send_json({"error": "File not found"}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", media_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    self.wfile.write(chunk)

        def do_GET(self):
            try:
                self.route()
            except (KeyError, IndexError, FileNotFoundError) as error:
                self.send_json({"error": str(error)}, 404)
            except (ValueError, TypeError) as error:
                self.send_json({"error": str(error)}, 400)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as error:
                print(f"Viewer error: {type(error).__name__}: {error}", file=sys.stderr)
                self.send_json({"error": "Internal error; see terminal log"}, 500)

        def route(self):
            request = urlsplit(self.path)
            query = {key: value[0] for key, value in parse_qs(request.query).items()}
            route = request.path
            if route in ("/", "/app.js", "/style.css"):
                return self.send_file(STATIC / {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}[route])
            if route == "/api/datasets":
                return self.send_json({"datasets": list(catalog.datasets)})
            if route == "/api/runs":
                runs = []
                for name, folder in available_runs(results_root).items():
                    metadata = read_json(folder / "run.json")
                    summary_path = folder / "summary.json"
                    report = read_json(summary_path) if summary_path.is_file() else None
                    # All page detail is loaded only when the user selects a run.
                    runs.append({"id": name, "config": metadata["config"],
                                 "summary": report["summary"] if report else None,
                                 "complete": report.get("complete", False) if report else False})
                return self.send_json(runs)
            if route == "/api/run":
                folder = available_runs(results_root)[query["run"]]
                return self.send_json(read_json(folder / "summary.json"))
            dataset = query.get("dataset")
            if dataset not in catalog.datasets:
                raise KeyError("Dataset not found")
            if route == "/api/pages":
                return self.send_json(catalog.listing(dataset))
            if route == "/api/audit":
                return self.send_json(catalog.audit([dataset])[0])
            if route in ("/api/page", "/image"):
                page = catalog.page(dataset, int(query["index"]))
                if route == "/image":
                    return self.send_file(catalog.image_path(dataset, page["image"]))
                prediction = None
                if query.get("run"):
                    folder = available_runs(results_root)[query["run"]]
                    path = safe_child(folder / "pages", dataset) / (page_key(page["image"]) + ".json")
                    if path.is_file():
                        prediction = read_json(path)
                        config = read_json(folder / "run.json")["config"]
                        current_image = catalog.image_path(dataset, page["image"])
                        image_signature = fingerprint(current_image) if current_image.is_file() else None
                        prediction["stale"] = (
                            config.get("data_signatures", {}).get(dataset) != fingerprint(catalog.datasets[dataset] / "words.json")
                            or prediction.get("image_signature") != image_signature)
                return self.send_json({"page": page, "result": prediction})
            self.send_json({"error": "Route not found"}, 404)
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="DPI_300 root or single dataset directory")
    parser.add_argument("--results", default="results", help="Parent of run directories, or one run")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cache", default=".ocr_cache")
    parser.add_argument("--audit", action="store_true", help="Print dataset inventory and exit")
    parser.add_argument("--audit-out", help="Also save audit as JSON")
    args = parser.parse_args(argv)
    catalog = Catalog(args.data, args.cache)
    if args.audit:
        audit = catalog.audit()
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        if args.audit_out:
            write_json(args.audit_out, audit)
        return 0
    server = ThreadingHTTPServer((args.host, args.port), make_handler(catalog, args.results))
    print(f"Viewer: http://{args.host}:{server.server_port} | {len(catalog.datasets)} datasets", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
