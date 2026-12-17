"""Polygon coverage, explicit greedy IoU matching, and spatial text evaluation."""
import re
import unicodedata
from collections import defaultdict

from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree


def text_normalize(text, case_sensitive=True):
    text = " ".join(unicodedata.normalize("NFC", str(text)).split())
    return text if case_sensitive else text.casefold()


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, av in enumerate(a, 1):
        current = [i]
        for j, bv in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (av != bv)))
        previous = current
    return previous[-1]


def geometry(item):
    poly = item.get("poly")
    result = Polygon(poly) if poly else box(*item["bbox"])
    if not result.is_valid:
        result = result.buffer(0)
    return result


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def prf(tp, n_gt, n_pred):
    return {"tp": tp, "gt": n_gt, "pred": n_pred,
            "precision": rate(tp, n_pred), "recall": rate(tp, n_gt),
            "f1": rate(2 * tp, n_gt + n_pred)}


def spatial(gt, predictions, iou_threshold=0.5, coverage_threshold=0.5):
    """Line coverage is diagnostic; strict P/R/F1 always uses 1:1 matching."""
    gg = [geometry(g) for g in gt]
    pp = [geometry(p) for p in predictions]
    gt_intersections = [[] for _ in gt]
    pred_intersections = [[] for _ in predictions]
    candidates = []
    tree = STRtree(gg)
    for pi, pg in enumerate(pp):
        if pg.area <= 0:
            continue
        for value in tree.query(pg):
            gi = int(value)
            intersection = pg.intersection(gg[gi])
            area = intersection.area
            if area <= 0:
                continue
            gt_intersections[gi].append(intersection)
            pred_intersections[pi].append(intersection)
            iou = area / (gg[gi].area + pg.area - area)
            if iou >= iou_threshold:
                candidates.append((iou, gi, pi))
    matches, used_gt, used_pred = [], set(), set()
    for iou, gi, pi in sorted(candidates, reverse=True):
        if gi not in used_gt and pi not in used_pred:
            matches.append({"gt": gi, "pred": pi, "iou": iou})
            used_gt.add(gi)
            used_pred.add(pi)
    gt_cov = [unary_union(parts).area / shape.area if parts and shape.area else 0.0
              for parts, shape in zip(gt_intersections, gg)]
    pred_cov = [unary_union(parts).area / shape.area if parts and shape.area else 0.0
                for parts, shape in zip(pred_intersections, pp)]
    metrics = prf(len(matches), len(gt), len(predictions))
    metrics.update({"matching": "greedy_polygon_iou", "iou_threshold": iou_threshold,
                    "coverage_threshold": coverage_threshold,
                    "gt_covered": sum(c >= coverage_threshold for c in gt_cov),
                    "gt_coverage_recall": rate(sum(c >= coverage_threshold for c in gt_cov), len(gt)),
                    "pred_supported": sum(c >= coverage_threshold for c in pred_cov),
                    "pred_support_rate": rate(sum(c >= coverage_threshold for c in pred_cov), len(predictions))})
    return {"metrics": metrics, "matches": matches, "gt_coverage": gt_cov,
            "pred_coverage": pred_cov}


def gt_lines(words):
    groups = defaultdict(list)
    for index, word in enumerate(words):
        # Missing block/line must not silently merge an entire page into one line.
        key = (word.get("block", f"unknown-{index}"), word.get("line", index))
        groups[key].append(word)
    lines = []
    for key, group in groups.items():
        group.sort(key=lambda w: w["order"])
        bounds = unary_union([box(*w["bbox"]) for w in group]).bounds
        lines.append({"bbox": list(bounds), "text": " ".join(w["text"] for w in group),
                      "line_id": f"b{key[0]}-l{key[1]}", "order": min(w["order"] for w in group)})
    return sorted(lines, key=lambda line: line["order"])


def recognition(words, lines, case_sensitive=True):
    """Assign each GT word to at most one predicted line using polygon overlap.

    Text errors include insertions from unmatched lines and deletions for missed
    words. This avoids claiming a reading-order benchmark for multi-column PDFs.
    """
    predicted = [geometry(p) for p in lines]
    tree = STRtree(predicted)
    grouped = defaultdict(list)
    missing = []
    for word in words:
        shape = geometry(word)
        options = [(shape.intersection(predicted[int(i)]).area / shape.area, int(i))
                   for i in tree.query(shape)] if shape.area else []
        best = max(options, default=(0, -1))
        if best[0] >= 0.5:
            grouped[best[1]].append(word)
        else:
            missing.append(word)
    pairs = []
    for i, line in enumerate(lines):
        group = sorted(grouped[i], key=lambda w: w["order"])
        pairs.append((" ".join(w["text"] for w in group), line.get("text", "")))
    # Join missed words by original GT line so word separators count consistently.
    pairs.extend((line["text"], "") for line in gt_lines(missing))
    totals = {"char_errors": 0, "ref_chars": 0, "word_errors": 0, "ref_words": 0}
    for reference, hypothesis in pairs:
        ref = text_normalize(reference, case_sensitive)
        hyp = text_normalize(hypothesis, case_sensitive)
        totals["char_errors"] += edit_distance(ref, hyp)
        totals["ref_chars"] += len(ref)
        totals["word_errors"] += edit_distance(ref.split(), hyp.split())
        totals["ref_words"] += len(ref.split())
    return {**totals, "cer": rate(totals["char_errors"], totals["ref_chars"]),
            "wer": rate(totals["word_errors"], totals["ref_words"]),
            "method": "spatial_line_assignment_overlap_0.5", "case_sensitive": case_sensitive}


def evaluate(page, prediction, iou_threshold=0.5, coverage_threshold=0.5,
             exclude_suspect=False, include_empty=False, case_sensitive=True):
    words = [w for w in page["words"] if not (exclude_suspect and w["suspect"])]
    if not words and not include_empty:
        return {"excluded": "empty_ground_truth"}
    result = {"excluded": None,
              "line_proxy": spatial(gt_lines(words), prediction["lines"], iou_threshold, coverage_threshold),
              "word_coverage_by_lines": spatial(words, prediction["lines"], iou_threshold, coverage_threshold)}
    if prediction["mode"] == "ocr":
        word_result = spatial(words, prediction["words"], iou_threshold, coverage_threshold)
        exact = 0
        for match in word_result["matches"]:
            same = (text_normalize(words[match["gt"]]["text"], case_sensitive) ==
                    text_normalize(prediction["words"][match["pred"]]["text"], case_sensitive))
            match["text_exact"] = same
            exact += same
        word_result["end_to_end"] = prf(exact, len(words), len(prediction["words"]))
        result["word"] = word_result
        result["recognition"] = recognition(words, prediction["lines"], case_sensitive)
    # Indices in every comparison refer to this filtered list.
    result["gt_orders"] = [w["order"] for w in words]
    return result


def summarize(records):
    summary = {"pages": len(records), "ok": 0, "missing_image": 0, "error": 0,
               "excluded_empty_gt": 0, "evaluated": 0, "time_ms": 0.0, "metrics": {}}
    metric_groups = defaultdict(lambda: defaultdict(float))
    rec_totals = defaultdict(int)
    for record in records:
        status = record["status"]
        summary[status] = summary.get(status, 0) + 1
        if status != "ok":
            continue
        summary["time_ms"] += record["time_ms"]
        assessment = record["evaluation"]
        if assessment.get("excluded"):
            summary["excluded_empty_gt"] += 1
            continue
        summary["evaluated"] += 1
        for key in ("line_proxy", "word_coverage_by_lines", "word"):
            if key not in assessment:
                continue
            metrics = assessment[key]["metrics"]
            for count in ("tp", "gt", "pred", "gt_covered", "pred_supported"):
                metric_groups[key][count] += metrics[count]
        if "word" in assessment:
            metric_groups["word"]["text_exact"] += assessment["word"]["end_to_end"]["tp"]
        if "recognition" in assessment:
            for key in ("char_errors", "ref_chars", "word_errors", "ref_words"):
                rec_totals[key] += assessment["recognition"][key]
    for key, counts in metric_groups.items():
        summary["metrics"][key] = {**prf(counts["tp"], counts["gt"], counts["pred"]),
            "gt_coverage_recall": rate(counts["gt_covered"], counts["gt"]),
            "pred_support_rate": rate(counts["pred_supported"], counts["pred"])}
        if key == "word":
            summary["metrics"][key]["end_to_end"] = prf(counts["text_exact"], counts["gt"], counts["pred"])
    if rec_totals:
        summary["metrics"]["recognition"] = {**rec_totals,
            "cer": rate(rec_totals["char_errors"], rec_totals["ref_chars"]),
            "wer": rate(rec_totals["word_errors"], rec_totals["ref_words"])}
    summary["mean_time_ms"] = rate(summary["time_ms"], summary["ok"])
    return summary
