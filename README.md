# OCR Lab cho DPI_300

Web localhost để xem ảnh trang PDF đã render, GT từ và kết quả PP-OCRv6 small. Đọc trực tiếp `<dataset>/words.json` và ảnh sạch `<dataset>/images/`; không dùng `preview/` làm đầu vào model. Không cần PDF gốc hoặc đường dẫn Linux trong `source_pdf`.

## 1. Chạy web xem GT trước (không cần cài thư viện)

Python 3.10–3.12, Windows hoặc Linux. Sao chép thư mục project sang máy chứa dữ liệu. Ví dụ:

```powershell
python viewer.py --data "E:\data\DPI_300"
```

Mở **http://127.0.0.1:8000**. Trên Linux thay đường dẫn bằng `/data/DPI_300`. Có thể truyền đường dẫn một dataset thay vì toàn bộ gốc. Đổi cổng bằng `--port 8001`.

- Chọn dataset, tìm tên tài liệu/trang, chuyển trang bằng nút hoặc phím ←/→.
- Rê box để xem từ; bấm box để ghim text, tọa độ px/pt, block, line, order, angle, suspect, lý do check. Esc bỏ chọn.
- Tìm từ, lọc `suspect/check`, bật/tắt từng lớp, ẩn viền box, zoom 30–250%.
- Bật GT dòng để xem khung ghép theo `(block,line)`; đây là GT suy ra từ GT từ.
- Khi có kết quả, chọn lần chạy và bật OCR dòng/vùng, OCR từ. Xem từ bỏ sót, text khác GT và điểm từng trang. Nút **Làm mới kết quả** đọc tiến độ đang chạy.
- Lần đầu chọn dataset, server lập chỉ mục SQLite vào `.ocr_cache/`. Chỉ tải box của trang đang xem; không đưa toàn bộ 1,2 triệu box vào trình duyệt. Lập chỉ mục đọc một `words.json` vào RAM tại một thời điểm. Xóa cache để dựng lại khi cần; không sửa dữ liệu gốc.

Trang thiếu PNG vẫn hiện trong danh sách, vẽ GT trên nền trắng và ghi “Thiếu PNG”. Trang GT rỗng có thông báo riêng. Lọc danh sách để tìm hai nhóm này.

Kiểm kê dữ liệu, không cần Paddle:

```powershell
python viewer.py --data "E:\data\DPI_300" --audit --audit-out audit.json
```

Kiểm kê dựa trên `words.json` và sự tồn tại của PNG. Không đối chiếu lại XML/ZIP/TSV hoặc khẳng định file đó trùng nhau. `text_check` suy ra từ `word.check`; `suspect` là cờ độc lập.

## 2. Cài môi trường OCR

Windows PowerShell (không cần activate venv):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ocr.txt
.\.venv\Scripts\python.exe -c "import paddle; paddle.utils.run_check()"
```

Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ocr.txt
.venv/bin/python -c 'import paddle; paddle.utils.run_check()'
```

Chỉ chạy detection thì cài `requirements.txt`. Các phiên bản chính được cố định: PaddlePaddle 3.3.1, PaddleOCR/PaddleX 3.8.0. Đây là cấu hình CPU; `--threads` điều chỉnh số luồng. Các lệnh bên dưới dùng `python` để gọn; hãy dùng Python trong venv hoặc activate venv trước.

Nếu dùng GPU, cài bản `paddlepaddle-gpu` phù hợp CUDA/OS theo [trang cài đặt chính thức](https://www.paddlepaddle.org.cn/install/quick), thay cho `paddlepaddle` CPU, rồi truyền `--device gpu:0`. Không cài đồng thời hai bản Paddle. Môi trường GPU chưa được xác nhận trong project này.

Weight HF dạng **Paddle inference**, mỗi model một thư mục:

```text
models/
  PP-OCRv6_small_det/
    inference.json          # hoặc inference.pdmodel
    inference.pdiparams
    inference.yml
  PP-OCRv6_small_rec/        # cần cho mode ocr
    inference.json
    inference.pdiparams
    inference.yml
```

`model.safetensors`, `.onnx` và checkpoint training `.pdparams` không phải định dạng đầu vào của backend này. Pipeline kiểm tra và báo lỗi rõ ràng; không tự thay model hoặc tự tải weight. Tên model được chỉ định rõ `small`, tránh mặc định chọn `medium`.

## 3. Test detection bằng weight đã tải

Chạy thử 20 trang mỗi dataset; các trang thiếu ảnh vẫn được ghi nhận trong 20 trang đó:

```powershell
python evaluate.py --data "E:\data\DPI_300" --det-model "E:\weights\PP-OCRv6_small_det" --mode det --limit 20 --shuffle --seed 42 --limit-side-len 1600 --limit-type max --out results/det_1600
```

Chọn một hoặc vài bộ bằng `--dataset e_invoice ang_ten`. Bỏ `--limit 20` để chạy toàn bộ. Detector sử dụng Paddle Inference và DB preprocessing/postprocessing từ code mẫu đã gửi, đọc threshold/unclip từ `inference.yml` và cho phép override:

```powershell
python evaluate.py --data "E:\data\DPI_300" --det-model "E:\weights\PP-OCRv6_small_det" --dataset e_invoice --mode det --thresh 0.2 --box-thresh 0.45 --unclip-ratio 1.4 --limit-side-len 1600 --limit-type max --out results/det_einvoice
```

Không truyền `--limit-side-len` thì detector dùng cấu hình resize trong weight nếu có, fallback 960/max như code mẫu. Ảnh 300 dpi bị resize nhỏ có thể mất chữ nhỏ: hãy so sánh 960, 1600, 2400 trên cùng tập trang/seed, mỗi cấu hình một `--out`. Các giá trị này là thử nghiệm, chưa được tối ưu trên dữ liệu của bạn. `--unclip-ratio` điều chỉnh nới box, không biến detector dòng thành detector từ.

## 4. Test cả OCR dòng và từ

```powershell
python evaluate.py --data "E:\data\DPI_300" --det-model "E:\weights\PP-OCRv6_small_det" --rec-model "E:\weights\PP-OCRv6_small_rec" --mode ocr --limit 20 --shuffle --seed 42 --limit-side-len 1600 --limit-type max --out results/ocr_1600
```

Pipeline gọi `PaddleOCR(..., return_word_box=True)` với hai model small ở local. Tắt xoay toàn trang, unwarping và phân loại hướng dòng để giữ nguyên hệ tọa độ ảnh gốc và không cần tải model phụ. Trang có text lộn ngược có thể nhận dạng kém với cấu hình này.

- **Detection:** trả vùng chữ thường ở mức dòng/cụm chữ, không có công tắc đảm bảo tách mỗi từ.
- **Recognition + word boxes:** `return_word_box=True` trả `text_word`, `text_word_region` theo từng dòng. Code lưu box dòng và box từ, liên kết từ bằng `parent_line`.
- Box từ là định vị suy ra từ alignment của recognizer. Không chia đều box dòng theo số ký tự, không dùng GT để sinh box dự đoán. Độ chính xác hình học và cách tách token cần được đo riêng.
- Trên tiếng Việt, API native có thể tách ký tự có dấu thành nhiều mảnh và trả cả box khoảng trắng. Code lưu nguyên ở `native_words`, bỏ box chỉ có whitespace và ghép polygon thật theo token whitespace trong **text OCR** để so sánh với GT. Không dùng text GT để ghép. Nếu alignment không khớp, giữ mảnh native với `tokenization=native_fallback` và lưu `word_grouping_warnings`, không bịa box bằng phép chia đều.
- `score` ở box từ là confidence của **dòng cha**, được ghi rõ `score_kind=parent_line_recognition`; không có confidence độc lập từng từ.
- Nếu chỉ có weight det, dùng `--mode det`; muốn có chữ dự đoán và box từ cần weight rec.

Tham khảo [API OCR chính thức](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md), [cách PaddleX tạo word boxes](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/pipelines/ocr/pipeline.py), [weight det](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det), [weight rec](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec).

## 5. Xem kết quả trên web

```powershell
python viewer.py --data "E:\data\DPI_300" --results results
```

Chọn `det_1600` hoặc `ocr_1600` ở dropdown lần chạy. Có thể truyền trực tiếp `--results results/ocr_1600`. Server chỉ đọc dữ liệu/kết quả; chạy benchmark ở terminal riêng.

Kết quả mỗi lần chạy:

```text
results/ocr_1600/
  run.json                         # config, đường dẫn, phiên bản, dấu vân tay file
  summary.json                     # micro metrics tổng và từng dataset, tiến độ từng trang
  pages.tsv                        # trạng thái, số vùng/từ, thời gian/lỗi từng trang
  pages/<dataset>/<page_hash>.json  # polygon/text prediction, matches, coverage từng box
```

Tên trang có Unicode/ký tự dài được ánh xạ sang hash ổn định; file JSON giữ tên gốc. Lưu atomic từng trang. Ctrl+C để dừng; thêm `--resume` vào **chính lệnh cũ** để tiếp tục. Chỉ tái sử dụng trang `ok` có ảnh không đổi; lỗi và ảnh thiếu được kiểm tra lại. Nếu config, phiên bản thư viện, GT hoặc weight thay đổi thì chọn `--out` mới. Dấu vân tay hiện dùng đường dẫn, kích thước và mtime, không phải hash nội dung toàn bộ dataset. Không di chuyển dữ liệu trong khi benchmark đang chạy.

## 6. Hiểu điểm đánh giá

| Chỉ số | Cách tính / giới hạn |
|---|---|
| `word_coverage_by_lines.gt_coverage_recall` | Tỷ lệ từ GT có ít nhất 50% diện tích nằm trong hợp các polygon dòng detect. Không coi đây là word detection F1. |
| `pred_support_rate` | Tỷ lệ vùng dự đoán có ít nhất 50% diện tích được GT phủ. Đây là chẩn đoán độ phủ, không phải precision chuẩn. |
| `line_proxy` P/R/F1 | Ghép GT từ theo `(block,line)` thành khung bao rồi đối chiếu với polygon dòng bằng IoU≥0.5. GT dòng suy ra có thể gom cả khoảng trắng/cột bảng; chỉ là chỉ số tham khảo. |
| `word` P/R/F1 | Box từ từ recognizer đối chiếu GT từ, ghép một-một greedy theo IoU giảm dần, IoU≥0.5. Dùng giao polygon thực, không chỉ AABB. |
| `word.end_to_end` P/R/F1 | Trong các cặp trên, chỉ tính đúng khi text cũng trùng sau chuẩn hóa NFC và khoảng trắng. |
| CER/WER | Ghép mỗi từ GT vào tối đa một dòng OCR có overlap≥0.5, so sánh text từng nhóm; tính cả từ bị bỏ sót và dòng OCR không khớp. Đây là CER/WER ghép theo vị trí, không phải CER/WER toàn trang theo reading order chuẩn. Có thể lớn hơn 100%. |

Mặc định phân biệt hoa/thường, giữ dấu tiếng Việt và dấu câu. `--ignore-case` để bỏ phân biệt hoa/thường. WER tách theo whitespace, không tách từ ngôn ngữ học tiếng Việt. `--iou` và `--coverage` đổi ngưỡng hình học; CER/WER ghép theo vị trí vẫn dùng ngưỡng overlap 0.5 cố định.

Điểm tổng hợp là **micro**: cộng TP/GT/pred trước khi tính tỷ lệ; CER/WER cộng edit distance và mẫu số. Mẫu số 0 hiển thị `—`, không tạo điểm 100% giả. Thời gian là toàn bộ pipeline (đọc ảnh, preprocess, inference, postprocess), chưa warm-up; không bao gồm load model, tính metric và ghi file.

Mặc định trang GT rỗng bị loại khỏi chất lượng vì không phân biệt được trang trắng và scan thiếu annotation. Vẫn chạy inference, lưu kết quả và thống kê riêng; `--include-empty-gt` chỉ dùng khi bạn xác nhận đây là trang âm tính đã được gán nhãn. Ảnh thiếu và ảnh sai kích thước không được tính là inference thành công. Box `suspect` và `text_check` mặc định vẫn tham gia điểm.

`--exclude-suspect` chỉ bỏ những từ GT suspect khỏi tham chiếu, **không phải** cơ chế ignore-region của benchmark chuẩn. Các từ OCR còn lại có thể bị tính insertion/FP; chỉ dùng như phân tích bổ sung, không dùng để báo điểm chính.

## 7. Demo và kiểm thử

Project có `demo/DPI_300`, gồm một hóa đơn tổng hợp, một trang trắng và một trang cố ý thiếu PNG. Đây là dữ liệu giả lập để thử UI, không phải tập đánh giá thật:

```powershell
python viewer.py --data demo/DPI_300
python -m unittest discover -s tests -v
```

Tạo demo mới nếu cần (cần Pillow, đã có khi cài Paddle):

```powershell
python tools/make_demo.py --out another_demo/DPI_300
```

Tùy chọn tải weight chính thức vào project để smoke test nếu máy này chưa có weight (cần mạng và `requirements-ocr.txt`):

```powershell
python tools/download_smoke_weights.py --with-rec
```

Chất lượng thực tế trên 11 bộ dữ liệu chỉ có sau khi chạy các lệnh benchmark trên máy chứa dữ liệu. Demo và unit test không thay thế kết quả đó.
