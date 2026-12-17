"""Create a small SYNTHETIC dataset for checking the UI, never benchmark claims."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def make_demo(root):
    root = Path(root)
    folder = root / "demo_invoice"
    if (folder / "words.json").exists():
        raise ValueError(f"Demo already exists: {folder}")
    (folder / "images").mkdir(parents=True, exist_ok=True)
    font = None
    for name in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(name).is_file():
            font = ImageFont.truetype(name, 26)
            break
    if font is None:
        font = ImageFont.load_default()
    image = Image.new("RGB", (1000, 1400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 45, 955, 1355), outline="#d8dee8", width=2)
    lines = ["DỮ LIỆU DEMO TỔNG HỢP", "HÓA ĐƠN BÁN HÀNG", "Mã chứng từ: DEMO-2026-001",
             "Ngày: 17/12/2026", "Khách hàng: Công ty Minh An", "Địa chỉ: Thành phố Hồ Chí Minh",
             "Mặt hàng       Số lượng       Thành tiền", "Giấy A4        100             12.500.000",
             "Thuế VAT: 1.250.000", "Tổng cộng: 13.750.000 VND", "Cảm ơn quý khách!"]
    words = []
    for line_index, text in enumerate(lines):
        x, y = 80.0, 100 + line_index * 82
        for token in text.split():
            bounds = [float(v) for v in draw.textbbox((x, y), token, font=font)]
            draw.text((x, y), token, fill="#172337", font=font)
            words.append({"text": token, "bbox_px": bounds, "bbox_pt": [v * 72 / 300 for v in bounds],
                          "angle": 0, "raw_angle": 0, "block": 0, "line": line_index,
                          "word": len(words), "order": len(words), "suspect": token == "DEMO-2026-001",
                          "check": ["digit_seq"] if token == "DEMO-2026-001" else [], "merged": False})
            x += draw.textlength(token + " ", font=font)
    image.save(folder / "images" / "demo_invoice_p0001.png")
    Image.new("RGB", image.size, "white").save(folder / "images" / "demo_blank_p0001.png")
    pages = []
    for name, values in (("demo_invoice_p0001.png", words), ("demo_blank_p0001.png", []), ("demo_missing_p0001.png", words[:4])):
        pages.append({"image": name, "source_pdf": "/synthetic/demo.pdf", "page": 1, "rotation": 0,
                      "dpi": 300, "width_px": 1000, "height_px": 1400,
                      "width_pt": 240, "height_pt": 336, "words": values})
    (folder / "words.json").write_text(json.dumps({"dpi": 300, "coord_origin": "top-left",
        "annotation_engine": "SYNTHETIC_DEMO", "pages": pages}, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="demo/DPI_300")
    print(make_demo(parser.parse_args().out))
