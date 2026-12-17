"""Local Paddle inference weights only; no silent model download or fallback."""
import os
import re
from pathlib import Path


def validate_weights(folder, require_yaml=False):
    folder = Path(folder).resolve()
    graph = folder / "inference.json"
    if not graph.is_file():
        graph = folder / "inference.pdmodel"
    if not graph.is_file() or not (folder / "inference.pdiparams").is_file():
        raise ValueError(f"{folder}: expected Paddle inference.json/.pdmodel + inference.pdiparams. "
                         "Safetensors/ONNX/training weights require a different backend.")
    if require_yaml and not (folder / "inference.yml").is_file():
        raise ValueError(f"{folder}: inference.yml is required for the official OCR pipeline")
    return str(folder)


def polygon_record(poly, **extra):
    poly = [[float(x), float(y)] for x, y in poly]
    xs, ys = zip(*poly)
    return {"poly": poly, "bbox": [min(xs), min(ys), max(xs), max(ys)], **extra}


class DetectionEngine:
    def __init__(self, args):
        from .det_engine import DetPredictor, get_default_config
        self.cfg = get_default_config(args.det_model)
        for key in ("limit_side_len", "limit_type", "thresh", "box_thresh", "unclip_ratio", "max_candidates"):
            override = getattr(args, key, None)
            if override is not None:
                self.cfg[key] = override
        self.detector = DetPredictor(validate_weights(args.det_model), cpu_threads=args.threads,
                                     device=args.device)

    def predict(self, image_path):
        from .det_engine import read_image
        image = read_image(image_path)
        if image is None:
            raise ValueError(f"Cannot decode image: {image_path}")
        polys, scores = self.detector.predict(image, **self.cfg)
        lines = [polygon_record(poly, text="", score=float(score), score_kind="detection", id=i)
                 for i, (poly, score) in enumerate(zip(polys, scores))]
        return {"mode": "det", "lines": lines, "words": [],
                "actual_width": image.shape[1], "actual_height": image.shape[0]}


class OCREngine:
    def __init__(self, args):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR
        det = validate_weights(args.det_model, require_yaml=True)
        rec = validate_weights(args.rec_model, require_yaml=True)
        options = {"text_detection_model_name": "PP-OCRv6_small_det",
                   "text_detection_model_dir": det,
                   "text_recognition_model_name": "PP-OCRv6_small_rec",
                   "text_recognition_model_dir": rec,
                   "use_doc_orientation_classify": False, "use_doc_unwarping": False,
                   "use_textline_orientation": False, "return_word_box": True,
                   "device": args.device, "cpu_threads": args.threads,
                   "enable_mkldnn": False, "text_rec_score_thresh": args.rec_score_thresh}
        for arg_key, option_key in (("limit_side_len", "text_det_limit_side_len"),
                                    ("limit_type", "text_det_limit_type"),
                                    ("thresh", "text_det_thresh"),
                                    ("box_thresh", "text_det_box_thresh"),
                                    ("unclip_ratio", "text_det_unclip_ratio")):
            if getattr(args, arg_key, None) is not None:
                options[option_key] = getattr(args, arg_key)
        self.pipeline = PaddleOCR(**options)
        self.cfg = options

    def predict(self, image_path):
        from .det_engine import read_image
        image = read_image(image_path)
        if image is None:
            raise ValueError(f"Cannot decode image: {image_path}")
        outputs = list(self.pipeline.predict(image, return_word_box=True))
        if len(outputs) != 1:
            raise ValueError(f"Expected one page result, received {len(outputs)}")
        prediction = parse_ocr_result(outputs[0])
        return {**prediction, "actual_width": image.shape[1], "actual_height": image.shape[0]}


def parse_ocr_result(result):
    """PaddleX OCRResult stores word groups per recognized line, in image pixels."""
    if not isinstance(result, dict):
        raise ValueError("Unsupported PaddleOCR result: expected OCRResult mapping")
    # OCRResult is a dict; using .json would serialize full-size preprocessor images.
    result = result.get("res", result)
    texts, polys, scores = result.get("rec_texts", []), result.get("rec_polys", []), result.get("rec_scores", [])
    if len(texts) != len(polys) or len(texts) != len(scores):
        raise ValueError("Inconsistent rec_texts / rec_polys / rec_scores")
    groups, regions = result.get("text_word"), result.get("text_word_region")
    if groups is None or regions is None:
        raise ValueError("PaddleOCR did not return text_word/text_word_region. Install a compatible "
                         "paddleocr>=3.7 and enable return_word_box; no estimated split is substituted.")
    if len(groups) != len(texts) or len(regions) != len(texts):
        raise ValueError("Word groups are not aligned with recognized lines")
    lines, words, native_words, grouping_warnings = [], [], [], []
    for i, (text, poly, score, group, word_polys) in enumerate(zip(texts, polys, scores, groups, regions)):
        lines.append(polygon_record(poly, text=str(text), score=float(score), id=i,
                                    score_kind="recognition"))
        if len(group) != len(word_polys):
            raise ValueError(f"Line {i}: word texts/regions length mismatch")
        native_line = []
        for native_text, word_poly in zip(group, word_polys):
            item = polygon_record(word_poly, text=str(native_text), parent_line=i, id=len(native_words),
                                  score=float(score), score_kind="parent_line_recognition",
                                  box_source="recognizer_alignment")
            native_words.append(item)
            native_line.append(item)
        grouped, warning = group_whitespace_words(str(text), native_line)
        if warning:
            grouping_warnings.append({"line": i, "reason": warning})
        for item in grouped:
            words.append({**item, "id": len(words)})
    return {"mode": "ocr", "lines": lines, "words": words, "native_words": native_words,
            "word_grouping_warnings": grouping_warnings,
            "word_box_mode": "whitespace_tokens_from_native_alignment"}


def group_whitespace_words(line_text, native):
    """Merge recognizer fragments using whitespace in OCR text, never using GT.

    Paddle's native groups can split Vietnamese accented characters and include
    whitespace boxes. Merge actual aligned polygons instead of splitting by width.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    tokens = list(re.finditer(r"\S+", line_text))
    groups = [[] for _ in tokens]
    cursor = 0
    warning = None
    for item in native:
        text = item["text"].strip()
        if not text:
            continue
        start = line_text.find(text, cursor)
        if start < 0 or line_text[cursor:start].strip():
            warning = "native_text_does_not_align_with_line"
            break
        end = start + len(text)
        matches = [i for i, token in enumerate(tokens) if token.start() <= start and end <= token.end()]
        if len(matches) != 1:
            warning = "native_polygon_spans_multiple_whitespace_tokens"
            break
        groups[matches[0]].append(item)
        cursor = end
    if line_text[cursor:].strip() or any(not group for group in groups):
        warning = warning or "incomplete_native_alignment"
    if warning:
        # Preserve native predictions with explicit provenance, never invent geometry.
        return [{**item, "text": item["text"].strip(), "tokenization": "native_fallback"}
                for item in native if item["text"].strip()], warning
    result = []
    for token, group in zip(tokens, groups):
        if len(group) == 1:
            poly = group[0]["poly"]
        else:
            merged = unary_union([Polygon(item["poly"]) for item in group]).minimum_rotated_rectangle
            poly = list(merged.exterior.coords)[:-1]
        result.append(polygon_record(poly, text=token.group(), parent_line=group[0]["parent_line"],
                                    score=group[0]["score"], score_kind="parent_line_recognition",
                                    box_source="merged_recognizer_alignment", tokenization="whitespace",
                                    native_ids=[item["id"] for item in group]))
    return result, None
