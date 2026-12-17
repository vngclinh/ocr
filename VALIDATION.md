# Kiểm tra thực hiện

Môi trường kiểm tra: Windows, Python 3.10, PaddlePaddle CPU 3.3.1, PaddleOCR/PaddleX 3.8.0.

- 17 unit/integration tests qua: đọc và cập nhật index, Unicode, ảnh thiếu, GT rỗng, HTTP API/ảnh, chặn path traversal, coverage polygon, one-to-one matching, CER/WER, resume/config guard, ghép mảnh tiếng Việt và cảnh báo alignment.
- `node --check web/app.js` qua.
- `pip check` qua; `paddle.utils.run_check()` qua trên CPU.
- Chạy thật PP-OCRv6 small detection và recognition với weight HF chính thức trên dữ liệu demo tổng hợp. Xác nhận output dòng, mảnh alignment native và box từ ghép theo whitespace. Trang trắng được lưu nhưng loại khỏi điểm mặc định; trang thiếu PNG ghi trạng thái riêng.
- Chưa đo chất lượng trên 11 bộ DPI_300 thật vì dữ liệu nằm ở máy khác.
- Chưa kiểm tra giao diện trong trình duyệt: quyền chạy Chromium headless trong phiên làm việc đã bị từ chối. Công cụ tùy chọn `tools/ui_smoke.mjs` có thể chạy lại trên máy của bạn với Node 22+ và đường dẫn Chromium cài sẵn.

Điểm trên demo không đại diện cho chất lượng bộ dữ liệu thật. Xem README để chạy benchmark có thể tái lập bằng đường dẫn dữ liệu và weight của bạn.
