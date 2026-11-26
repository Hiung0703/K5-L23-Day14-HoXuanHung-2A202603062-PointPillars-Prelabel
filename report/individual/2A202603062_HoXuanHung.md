# Báo cáo Day 14 - Ho Xuan Hung - 2A202603062

- Mã học viên: `062`
- Seed tag: `393590736f`
- Tập A: 3 frame; tập B: 12 frame

## 1. Dự đoán trước sweep (bước 5b)

- Tham số dự kiến giảm công sửa: `score_thr=0.4`, `min_points=5`.
- Lý do: lọc các box có độ tin cậy thấp và các box chỉ có rất ít điểm LiDAR, vốn dễ là nhiễu ở vùng cây, bụi hoặc vật thể xa.
- Giữ `voxel_size=0.16` và `passes=4` để khớp trọng số KITTI và phủ đủ vùng 360 độ.

## 2. Tập A: sửa tay và tune

Tập A đã có đủ 3 frame và 47 box tham chiếu trong `ref_A.json`. Sweep cho kết quả tốt nhất với chi phí `0.60`.

| Cấu hình | Xóa | Thêm | Sửa | Chi phí |
|---|---:|---:|---:|---:|
| Gốc | 2 | 0 | 0 | 0.60 |
| `best_config.json` | 2 | 0 | 0 | 0.60 |

- Tham số chọn: `score_thr=0.4`, `min_points=5`.
- Leave-one-out: `s01f31=0.6`, `s02f14=0.0`, `s04f30=0.0`; cả ba lần đều chọn cùng cấu hình `score_thr=0.4`, `min_points=5`.
- Kết quả ổn định trên ba frame tune: không có box cần thêm hoặc sửa; chỉ có hai box thừa trong cấu hình tốt nhất.

## 3. Trước/sau (bước 8)

Sweep cho thấy cấu hình tốt nhất là `score_thr=0.4`, `min_points=5`, chi phí trên tập A là `0.60`. Ảnh so sánh nằm trong `d14_062/compare/`.

![So sánh s01f31](../../d14_062/compare/s01f31.jpg)

- Chi phí cấu hình gốc: `9.3`.
- Chi phí cấu hình tuned: `0.6`.
- Mức giảm công sửa: `94%`.
- Theo từng frame: `s01f31: 6.3 -> 0.6`, `s02f14: 2.1 -> 0.0`, `s04f30: 0.9 -> 0.0`.

## 4. Tập B

Đã kiểm tra nhãn đã sửa từ CVAT:

- `ref_B.json`: đủ 12/12 frame.
- Tổng số box: 211.
- `Car`: 178; `Cyclist`: 32; `Pedestrian`: 1.

| Xóa | Thêm | Sửa | Chi phí |
|---:|---:|---:|---:|
| 24 | 3 | 3 | 11.7 |

Kết quả đo chính thức trên `ref_B.json`: xóa `24`, thêm `3`, sửa `3`, chi phí `11.7`. Có `211` box tham chiếu và `232` box dự đoán; ghép được `208` cặp.

## 5. Giới hạn

- Tập A chỉ có 3 frame nên cấu hình tối ưu có thể chưa ổn định trên mọi bối cảnh.
- PointPillars được huấn luyện trên KITTI, khác cảm biến và phân phối dữ liệu VF; vì vậy có thể bỏ sót người/xe đạp hoặc tạo box nhiễu.
- Mô hình gốc không học trực tiếp các lớp `Truck` và `Bus`; việc phân lớp xe lớn phải dựa vào luật kích thước hậu xử lý.
- Fusion camera + LiDAR giúp xác nhận/bổ sung candidate nhưng không thay thế việc kiểm tra cuboid 3D thủ công.
