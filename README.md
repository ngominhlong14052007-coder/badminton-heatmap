# Badminton Player Activity Heatmap

Hệ thống phân tích video thi đấu cầu lông và vẽ bản đồ nhiệt (heatmap) di chuyển của hai vận động viên theo thời gian thực trên **CPU**, sử dụng **PyTorch thuần**, **OpenCV** và phép biến đổi **Homography**.

## Tính năng chính
- **Nhận diện sân cầu lông (`ResNet34-UNet`):** Phát hiện 30 điểm mốc (keypoints) chuẩn BWF để ước lượng ma trận Homography `H`.
- **Phát hiện vận động viên (`SSDLite320 MobileNetV3-Large`):** Trọng số nhẹ (`8.71 MB`), chạy đạt **~41–50 FPS thực tế trên CPU** (`i7-13650HX`), báo mất dấu chuẩn xác khi vận động viên rời khỏi sân.
- **Lọc nhiễu thực tế:**
  - Chặn các đoạn cắt cảnh, quay cận và replay bằng 6 vùng màu tham chiếu HSV.
  - Lọc các pha đánh lỗi / đi bộ nhặt cầu (`DEAD_BALL`) kết hợp hàng đợi trượt xóa ngược (rollback) `2.5s` trên lưới `122x268`.
- **Tối giản thao tác:** Chạy toàn bộ pipeline bằng một dòng lệnh duy nhất qua `main.py`.

## Cấu trúc thư mục
- `main.py` — Điểm chạy chính của hệ thống.
- `configs/` — Cấu hình sân BWF và tham số pipeline.
- `src/` — Mã nguồn mô hình sân (`court/`), người chơi (`player/`) và bản đồ nhiệt (`heatmap/`).
- `scripts/` — Các script huấn luyện và kiểm thử phụ trợ.
- `outputs/court/checkpoints/court_resnet34_unet_best.pt` — Trọng số nhận diện sân (`float16`, ~45 MB).
- `outputs/player/checkpoints/player_ssdlite_best.pt` — Trọng số phát hiện người chơi (`8.71 MB`).

## Cài đặt môi trường
Yêu cầu Python 3.9 trở lên. Chạy lệnh sau tại thư mục gốc dự án:

```bash
pip install -r requirements.txt