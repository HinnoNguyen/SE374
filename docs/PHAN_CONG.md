# Phân công công việc (4 thành viên)

Dựa trên bảng "Công việc & phân công" trong [`PLAN.md`](PLAN.md) (đánh số # giữ nguyên). Cột "Phụ trách" ở đó còn trống, file này điền vào.

| Ký hiệu | Thành viên | MSSV |
|:--:|---|---|
| **C** | Nguyễn Cao Cường | 24520237 |
| **H** | Nguyễn Lan Hương | 23520588 |
| **Q** | Nguyễn Đình Hoàng Quân | 23521261 |
| **T** | Dương Quốc Thuận | 23521548 |

> Phân công theo cách chia đều khối lượng và tách được việc song song. Có thể đổi người cho hợp máy (GPU, Kaggle) và thời gian, miễn cập nhật lại bảng này.

## Bảng phân công

| # | Công việc | Chính | Hỗ trợ | Phụ thuộc | Đầu ra bàn giao |
|---|---|:--:|:--:|---|---|
| 1 | Cài môi trường, chạy `scripts/smoke_test.py --with-yolo` | Cả nhóm | | | Mỗi người báo "smoke test pass" |
| 2 | Related works: điền `docs/related_works.md` (đã có nghiên cứu nào cải thiện detection bằng bone suppression, nhất là trên VinDr-CXR) | **H** | T | | `docs/related_works.md`, cập nhật `references.bib` |
| 3 | Tải VinDr (Kaggle), kiểm tra file meta kích thước gốc | **C** | | 1 | Dữ liệu chạy được; `data/vindr_train_sizes.csv` |
| 4 | `convert_pretrained.py`, `infer --limit 20` bằng B1/B2, **xem ảnh bằng mắt** | **Q** | C | 1 | 2 checkpoint `.pt`; vài ảnh trước/sau xóa xương, nhận xét lệch miền |
| 5 | Kaggle: thí nghiệm **A_original** → commit `data/vindr_splits.csv`, `data/vindr_train_sizes.csv`, `results/` | **C** | | 3 | File split trên git (**commit trước khi ai chạy B**) |
| 6a | Kaggle: **B1_rajaraman** (xóa xương + YOLO) | **Q** | | 4, 5 | `results/detection/B1_rajaraman.csv`, `best.pt` |
| 6b | Kaggle: **B2_hmchuong** (xóa xương + YOLO), chạy song song với 6a trên tài khoản khác | **C** | | 4, 5 | `results/detection/B2_hmchuong.csv`, `best.pt` |
| 7 | Đánh giá, `compare` mAP@50 / mAP@[0.5:0.95] theo bệnh, vẽ hình, phân tích (bệnh nào tốt lên/tệ đi) | **H** | Q | 6a, 6b | `results/detection/compare_*`, hình và đoạn phân tích cho báo cáo |
| 8 | (Tùy chọn) GL-LCM → B3, chia `--shard i/n` cho 4 tài khoản Kaggle | **T** | cả nhóm (mỗi người 1 shard) | 6 | Ảnh B3, kết quả B3 |
| 9 | (Tùy chọn) Tự train xóa xương trên JSRT → B4; PSNR/SSIM trên JSRT | **Q** | | 6 | `results/bone_suppression/*`, kết quả B4 |
| 10 | App demo (ảnh gốc vs ảnh xóa xương, vùng bất thường do YOLO phát hiện) | **T** | | 6 (có thể làm trước với checkpoint có sẵn) | App chạy được, hướng dẫn chạy trong README |
| 11 | Báo cáo + slide; đưa checkpoints lên GitHub Releases, cập nhật bảng link trong README | Cả nhóm | **H** tổng hợp báo cáo, **T** slide | 7 | Báo cáo, slide, link Releases |

## Tổng hợp theo người

| Người | Việc bắt buộc | Việc tùy chọn |
|:--:|---|---|
| **C** | #3 dữ liệu, #5 baseline A (giữ file split chung), #6b B2 | Hỗ trợ #4; 1 shard của #8 |
| **H** | #2 related works, #7 đánh giá và phân tích, tổng hợp báo cáo (#11) | Hỗ trợ #10 nếu rảnh |
| **Q** | #4 chuyển checkpoint và kiểm tra bằng mắt, #6a B1 | #9 tự train B4 |
| **T** | #10 app demo, slide (#11), hỗ trợ #2 | #8 GL-LCM (B3) |

## Thứ tự và mốc phối hợp

1. **Tuần 1:** cả nhóm làm #1. Song song: C làm #3, H làm #2, Q làm #4, T dựng khung app (#10) bằng ảnh mẫu.
2. **Tuần 2:** C chạy #5 (A) và **commit `data/vindr_splits.csv`** ngay khi xong. Q và C chỉ bắt đầu #6a/#6b sau mốc này.
3. **Tuần 3:** Q và C chạy #6a/#6b song song. H viết sẵn khung báo cáo và code vẽ hình cho #7.
4. **Tuần 4:** H làm #7. T nối app với checkpoint thật (#10). Nếu còn thời gian: #8 (T) và #9 (Q).
5. **Cuối kỳ:** #11, cả nhóm.

(Tuần chỉ là gợi ý; điều chỉnh theo hạn nộp của giảng viên.)

## Quy tắc chung (từ README / PLAN)

- Mọi thí nghiệm YOLO chạy trên **cùng nền tảng (Kaggle T4)** với **cùng cấu hình** `--model --imgsz --epochs --batch`. Không trộn máy.
- Dùng chung **một** cách chia tập: `data/vindr_splits.csv` (C tạo, mọi người dùng, không tự tạo lại).
- Commit `results/` và file split lên git. `best.pt` và `checkpoints/*.pt` lên GitHub Releases, không commit vào git.
- **Không** commit ảnh hay CSV dữ liệu VinDr (giấy phép cấm chia sẻ lại).
- Làm trên nhánh riêng, mở PR vào `dev`; mỗi người chỉ sửa phần của mình để tránh xung đột.
- Xong việc nào thì đổi ⬜ thành ✅ ở bảng trong `PLAN.md`.
