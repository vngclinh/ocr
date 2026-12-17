import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

from evaluate import compact_record, main as evaluate_main
from ocrbench.data import Catalog, normalize_page, safe_child, write_json
from ocrbench.engines import parse_ocr_result
from ocrbench.metrics import evaluate, recognition, spatial, summarize, text_normalize
from viewer import make_handler


def word(text, bounds, order=0, **extra):
    return {"text": text, "bbox": bounds, "bbox_px": bounds, "order": order,
            "block": 0, "line": 0, "suspect": False, **extra}


class MetricsTests(unittest.TestCase):
    def test_line_cover_is_not_word_detection(self):
        gt = [word("xin", [0, 0, 10, 10]), word("chào", [12, 0, 22, 10], 1)]
        result = spatial(gt, [{"bbox": [0, 0, 22, 10]}])
        self.assertEqual(result["metrics"]["gt_coverage_recall"], 1)
        self.assertEqual(result["metrics"]["tp"], 0)

    def test_duplicates_do_not_inflate_true_positives_or_union_coverage(self):
        result = spatial([word("x", [0, 0, 10, 10])], [{"bbox": [0, 0, 10, 10]}] * 2)
        self.assertEqual(result["metrics"]["tp"], 1)
        self.assertEqual(result["metrics"]["precision"], .5)
        self.assertEqual(result["gt_coverage"], [1])

    def test_rotated_polygon_is_not_aabb(self):
        result = spatial([word("x", [0, 0, 10, 10])],
                         [{"poly": [[5, 0], [10, 5], [5, 10], [0, 5]]}], iou_threshold=.75)
        self.assertAlmostEqual(result["gt_coverage"][0], .5)
        self.assertEqual(result["metrics"]["tp"], 0)

    def test_vietnamese_unicode_and_case_are_explicit(self):
        self.assertEqual(text_normalize("a\u0301"), "á")
        self.assertNotEqual(text_normalize("á"), text_normalize("a"))
        self.assertEqual(text_normalize(" XIN ", False), "xin")

    def test_recognition_includes_unmatched_insertions_and_misses(self):
        gt = [word("xin", [0, 0, 10, 10]), word("chào", [15, 0, 30, 10], 1)]
        lines = [{"bbox": [0, 0, 10, 10], "text": "xin"}, {"bbox": [0, 50, 10, 60], "text": "thêm"}]
        result = recognition(gt, lines)
        self.assertEqual(result["ref_words"], 2)
        self.assertEqual(result["word_errors"], 2)
        self.assertEqual(result["wer"], 1)

    def test_empty_ground_truth_is_excluded_unless_requested(self):
        prediction = {"mode": "det", "lines": [{"bbox": [0, 0, 10, 10]}], "words": []}
        self.assertEqual(evaluate({"words": []}, prediction)["excluded"], "empty_ground_truth")
        result = evaluate({"words": []}, prediction, include_empty=True)
        self.assertEqual(result["line_proxy"]["metrics"]["pred"], 1)
        self.assertEqual(result["line_proxy"]["metrics"]["f1"], 0)

    def test_text_and_box_scoring(self):
        gt = word("hóa", [0, 0, 10, 10])
        result = evaluate({"words": [gt]}, {"mode": "ocr", "lines": [gt], "words": [{**gt, "text": "hoa"}]})
        self.assertEqual(result["word"]["metrics"]["f1"], 1)
        self.assertEqual(result["word"]["end_to_end"]["f1"], 0)

    def test_summary_is_micro_and_compact(self):
        records = []
        for n in (1, 3):
            page = {"words": [word("x", [i * 20, 0, i * 20 + 10, 10], i) for i in range(n)]}
            prediction = {"mode": "det", "lines": page["words"][:1], "words": []}
            record = {"status": "ok", "time_ms": 10, "evaluation": evaluate(page, prediction)}
            records.append(compact_record(record))
        summary = summarize(records)
        self.assertEqual(summary["metrics"]["word_coverage_by_lines"]["recall"], .5)
        self.assertNotIn("matches", records[0]["evaluation"]["line_proxy"])


class AdapterTests(unittest.TestCase):
    def test_word_results_retain_parent_and_polygon(self):
        quad = [[1, 1], [10, 1], [10, 10], [1, 10]]
        result = parse_ocr_result({"rec_texts": ["xin"], "rec_polys": [quad], "rec_scores": [.9],
                                   "text_word": [["xin"]], "text_word_region": [[quad]]})
        self.assertEqual(result["words"][0]["parent_line"], 0)
        self.assertEqual(result["words"][0]["bbox"], [1, 1, 10, 10])
        self.assertEqual(result["words"][0]["score_kind"], "parent_line_recognition")

    def test_no_silent_word_fallback(self):
        with self.assertRaisesRegex(ValueError, "did not return"):
            parse_ocr_result({})

    def test_vietnamese_native_fragments_merge_without_space_boxes(self):
        texts = ["D", "ữ", " ", "li", "ệu"]
        quads = [[[i * 10, 0], [i * 10 + 9, 0], [i * 10 + 9, 10], [i * 10, 10]] for i in range(5)]
        result = parse_ocr_result({"rec_texts": ["Dữ liệu"], "rec_polys": [quads[0]], "rec_scores": [.9],
                                   "text_word": [texts], "text_word_region": [quads]})
        self.assertEqual([w["text"] for w in result["words"]], ["Dữ", "liệu"])
        self.assertEqual(len(result["native_words"]), 5)
        self.assertEqual(result["word_grouping_warnings"], [])
        self.assertEqual(result["words"][0]["bbox"], [0, 0, 19, 10])

    def test_unsplittable_native_polygon_has_explicit_warning(self):
        quad = [[0, 0], [20, 0], [20, 10], [0, 10]]
        result = parse_ocr_result({"rec_texts": ["a b"], "rec_polys": [quad], "rec_scores": [.9],
                                   "text_word": [["a b"]], "text_word_region": [[quad]]})
        self.assertTrue(result["word_grouping_warnings"])
        self.assertEqual(result["words"][0]["tokenization"], "native_fallback")
        self.assertEqual(len(result["words"]), 1)

    def test_check_is_independent_of_suspect(self):
        raw = {"image": "x.png", "width_px": 100, "height_px": 100,
               "words": [word("x", [0, 0, 10, 10], suspect=True),
                         word("y", [20, 0, 30, 10], 1, check=["cjk"])]}
        result = normalize_page(raw)
        self.assertEqual([w["label"] for w in result["words"]], ["text", "text_check"])


class DataAndHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        folder = self.root / "data" / "invoice"
        (folder / "images").mkdir(parents=True)
        # Real PNG using Pillow, including a Unicode filename.
        from PIL import Image
        Image.new("RGB", (100, 100), "white").save(folder / "images" / "hóa_đơn_p0001.png")
        self.raw = {"dpi": 300, "pages": [
            {"image": "hóa_đơn_p0001.png", "width_px": 100, "height_px": 100, "words": [word("xin", [0, 0, 10, 10])]},
            {"image": "missing_p0001.png", "width_px": 100, "height_px": 100, "words": []}]}
        write_json(folder / "words.json", self.raw)
        self.catalog = Catalog(self.root / "data", self.root / "cache")

    def tearDown(self):
        self.temporary.cleanup()

    def test_inventory_missing_and_empty_and_index_refresh(self):
        audit = self.catalog.audit()[0]
        self.assertEqual((audit["pages"], audit["images"], audit["words"]), (2, 1, 1))
        self.assertEqual(audit["missing_images"], ["missing_p0001.png"])
        self.raw["pages"][0]["words"].append(word("chào", [20, 0, 40, 10], 1))
        write_json(self.root / "data" / "invoice" / "words.json", self.raw)
        self.assertEqual(self.catalog.audit()[0]["words"], 2)

    def test_traversal_is_rejected(self):
        with self.assertRaises(ValueError):
            self.catalog.image_path("invoice", "../words.json")
        with self.assertRaises(ValueError):
            safe_child(self.root, "../private.txt")

    def test_live_http_page_image_and_error_contracts(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.catalog, self.root / "results"))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/page?dataset=invoice&index=0") as response:
                page = json.load(response)
                self.assertEqual(page["page"]["words"][0]["text"], "xin")
            with urlopen(base + "/image?dataset=invoice&index=0") as response:
                self.assertEqual(response.read(), self.catalog.image_path("invoice", "hóa_đơn_p0001.png").read_bytes())
            with self.assertRaises(HTTPError) as caught:
                urlopen(base + "/api/page?dataset=invoice&index=999")
            self.assertEqual(caught.exception.code, 404)
            with urlopen(base + "/") as response:
                self.assertIn(b'OCR Lab', response.read())
        finally:
            server.shutdown(); server.server_close(); worker.join()

    def test_evaluator_resume_and_config_guard(self):
        weights = self.root / "weights"
        weights.mkdir()
        (weights / "inference.json").write_text("{}")
        (weights / "inference.pdiparams").write_bytes(b"fixture")
        out = self.root / "results" / "test"
        args = ["--data", str(self.root / "data"), "--det-model", str(weights), "--out", str(out)]
        class FakeEngine:
            cfg = {"fixture": True}
            calls = 0
            def __init__(self, args): pass
            def predict(self, path):
                FakeEngine.calls += 1
                return {"mode": "det", "lines": [{"bbox": [0, 0, 10, 10]}], "words": [],
                        "actual_width": 100, "actual_height": 100}
        with patch("ocrbench.engines.DetectionEngine", FakeEngine), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate_main(args), 0)
            self.assertEqual(evaluate_main(args + ["--resume"]), 0)
            self.assertEqual(FakeEngine.calls, 1)
            with self.assertRaisesRegex(ValueError, "different config"):
                evaluate_main(args + ["--resume", "--iou", ".7"])
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))["summary"]
        self.assertEqual((summary["ok"], summary["missing_image"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
