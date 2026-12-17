import os
from pathlib import Path

import cv2
import numpy as np
import pyclipper


# --------------------------------------------------------------- tien xu ly

def resize_for_test(img, limit_side_len=960, limit_type="max"):
    """DetResizeForTest: thu nho anh va lam tron kich thuoc ve boi so 32."""
    h, w = img.shape[:2]
    if limit_type == "max":
        if max(h, w) > limit_side_len:
            ratio = limit_side_len / float(max(h, w))
        else:
            ratio = 1.0
    else:  # "min"
        if min(h, w) < limit_side_len:
            ratio = limit_side_len / float(min(h, w))
        else:
            ratio = 1.0
    resize_h = max(int(round(h * ratio / 32) * 32), 32)
    resize_w = max(int(round(w * ratio / 32) * 32), 32)
    return cv2.resize(img, (resize_w, resize_h))


def normalize(img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), scale=1.0 / 255.0):
    """NormalizeImage + ToCHWImage, tra ve tensor float32 [1,3,H,W]."""
    data = img.astype(np.float32) * scale
    data = (data - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    data = data.transpose((2, 0, 1))
    return np.ascontiguousarray(data[np.newaxis, ...])


# --------------------------------------------------------------- hau xu ly

def _get_mini_boxes(contour):
    """Lay hinh chu nhat nho nhat bao contour, tra ve 4 diem va canh ngan."""
    bounding_box = cv2.minAreaRect(contour)
    points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda p: p[0])
    if points[1][1] > points[0][1]:
        index_1, index_4 = 0, 1
    else:
        index_1, index_4 = 1, 0
    if points[3][1] > points[2][1]:
        index_2, index_3 = 2, 3
    else:
        index_2, index_3 = 3, 2
    box = [points[index_1], points[index_2], points[index_3], points[index_4]]
    return box, min(bounding_box[1])


def _box_score_fast(bitmap, box):
    """Diem trung binh cua probability map trong polygon."""
    h, w = bitmap.shape[:2]
    box = box.copy()
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box = box - np.array([[xmin, ymin]], dtype=np.float32)
    cv2.fillPoly(mask, np.round(box).astype(np.int32).reshape(1, -1, 2), 1)
    return float(cv2.mean(bitmap[ymin:ymax + 1, xmin:xmax + 1], mask)[0])


def _unclip(box, unclip_ratio):
    """Noi rong polygon theo DBPostProcess (pyclipper)."""
    area = cv2.contourArea(box)
    length = cv2.arcLength(box, True)
    if length <= 0:
        return box
    distance = area * unclip_ratio / length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.astype(np.float64), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    if not expanded:
        return box
    return np.array(expanded[0], dtype=np.float32)


def db_postprocess(pred, dest_size, thresh=0.2, box_thresh=0.45,
                   unclip_ratio=1.4, max_candidates=3000, min_size=3):
    """DBPostProcess: probability map -> danh sach polygon (toa do anh goc)."""
    if pred.ndim == 4:
        pred = pred[0]
    if pred.ndim == 3:
        pred = pred[0]
    pred = pred.astype(np.float32)

    bitmap = (pred > thresh).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[:max_candidates]
    h, w = bitmap.shape[:2]
    dest_w, dest_h = dest_size

    polys, scores = [], []
    for contour in contours:
        points, sside = _get_mini_boxes(contour)
        if sside < min_size:
            continue
        score = _box_score_fast(pred, np.array(points, dtype=np.float32).reshape(-1, 2))
        if score < box_thresh:
            continue
        box = _unclip(np.array(points, dtype=np.float32), unclip_ratio)
        box, sside = _get_mini_boxes(box.reshape(-1, 1, 2))
        if sside < min_size + 2:
            continue
        box = np.array(box, dtype=np.float32)
        box[:, 0] = np.clip(np.round(box[:, 0] / w * dest_w), 0, dest_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / h * dest_h), 0, dest_h)
        polys.append(box)
        scores.append(score)
    return polys, scores


# ------------------------------------------------------------------ model

class DetPredictor(object):
    """Wrapper Paddle Inference cho model det (inference.json + .pdiparams)."""

    def __init__(self, model_dir="model", use_mkldnn=False, cpu_threads=4, device="cpu"):
        import paddle.inference as pi

        model_dir = Path(model_dir)
        model_file = model_dir / "inference.json"
        if not model_file.is_file():
            model_file = model_dir / "inference.pdmodel"
        params_file = model_dir / "inference.pdiparams"
        if not model_file.exists() or not params_file.exists():
            raise FileNotFoundError(
                "Khong tim thay model trong %s (can inference.json + inference.pdiparams)"
                % model_dir.resolve()
            )

        cfg = pi.Config(str(model_file), str(params_file))
        if device == "cpu":
            cfg.disable_gpu()
        elif device.startswith("gpu:"):
            cfg.enable_use_gpu(512, int(device.split(":", 1)[1]))
        else:
            raise ValueError("device must be cpu or gpu:0 (or another GPU index)")
        cfg.set_cpu_math_library_num_threads(max(1, int(cpu_threads)))
        if use_mkldnn:
            try:
                cfg.enable_mkldnn()
                cfg.set_mkldnn_cache_capacity(10)
            except Exception:
                pass
        else:
            try:
                cfg.disable_mkldnn()
            except Exception:
                pass
        try:
            cfg.disable_glog_info()
        except Exception:
            pass

        self.predictor = pi.create_predictor(cfg)
        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()
        self.input_handle = self.predictor.get_input_handle(self.input_names[0])
        self.output_handles = [self.predictor.get_output_handle(n) for n in self.output_names]

    def predict(self, img, limit_side_len=960, limit_type="max", thresh=0.2,
                box_thresh=0.45, unclip_ratio=1.4, max_candidates=3000):
        """Anh BGR -> (polys, scores) voi polygon 4x2 theo toa do anh goc."""
        if img is None:
            raise ValueError("anh khong doc duoc")
        h, w = img.shape[:2]
        resized = resize_for_test(img, limit_side_len, limit_type)
        x = normalize(resized)

        self.input_handle.copy_from_cpu(x)
        self.predictor.run()
        pred = self.output_handles[0].copy_to_cpu()
        return db_postprocess(pred, (w, h), thresh=thresh, box_thresh=box_thresh,
                              unclip_ratio=unclip_ratio, max_candidates=max_candidates)

    def predict_file(self, image_path, **kwargs):
        """Doc file (ho tro duong dan Unicode) va chay model."""
        img = read_image(image_path)
        return self.predict(img, **kwargs)


def read_image(path):
    """cv2.imread khong doc duoc duong dan Unicode tren Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def get_default_config(model_dir="model"):
    """Doc cac tham so hau xu ly tu inference.yml (neu co)."""
    cfg = {
        "limit_side_len": 960,
        "limit_type": "max",
        "thresh": 0.2,
        "box_thresh": 0.45,
        "unclip_ratio": 1.4,
        "max_candidates": 3000,
    }
    yml = Path(model_dir) / "inference.yml"
    if not yml.exists():
        return cfg
    try:
        import yaml
    except ImportError:
        return cfg
    with open(yml, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    post = data.get("PostProcess") or {}
    for key in ("thresh", "box_thresh", "unclip_ratio", "max_candidates"):
        if key in post:
            cfg[key] = post[key]
    for transform in (data.get("PreProcess") or {}).get("transform_ops", []):
        resize = transform.get("DetResizeForTest") or {}
        for key in ("limit_side_len", "limit_type"):
            if key in resize:
                cfg[key] = resize[key]
    return cfg
