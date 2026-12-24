# Kế hoạch đồ án

**Đợt môn học 24/12/2026** · [Cường chạy cả ba lượt và bàn giao](../BAN_GIAO.md). Bảng dưới dành cho test nội bộ 2.250 ảnh.

**Đề tài:** Bone Suppression in Chest X-rays for Improving Abnormality Detection on the VinDr-CXR Dataset

**Câu hỏi nghiên cứu:** *Xóa bóng xương có giúp phát hiện bất thường trên ảnh X-quang ngực tốt hơn không, và với những loại bệnh nào?*

**Điểm mới (theo nhận xét của giảng viên):** các nghiên cứu trước chứng minh lợi ích của xóa xương trên bài toán **phân loại** (ví dụ Rajaraman et al. 2021, lao phổi);
đồ án kiểm tra trên bài toán **phát hiện vùng bất thường** (abnormal region detection) với 14 loại bất thường của VinDr-CXR.

## Góp ý của giảng viên (10/2026) → việc cần làm

| # | Góp ý | Việc cần làm |
|---|---|---|
| 1 | Tìm related works: đã có nghiên cứu nào *improve detection by bone suppression* chưa, nhất là trên VinDr-CXR | Điền [`related_works.md`](related_works.md) |
| 2 | Train bone suppression tốn thời gian/chi phí → **dùng trước các mô hình có sẵn checkpoint**, áp lên VinDr, train YOLO xem có cải thiện không; so sánh nhiều mô hình có sẵn (gợi ý GL-LCM, MICCAI 2025) | Thí nghiệm B1, B2 (và B3 nếu được) |
| 3 | Nếu tự train: PSNR/SSIM chỉ cần đo trên JSRT/BSE-JSRT. Trên VinDr đánh giá bằng **mAP@50, mAP@[0.5:0.95]** | `evaluate_yolo` + `compare` (cột AP50, AP50_95) |

## Thí nghiệm

Tất cả dùng **cùng cách chia tập** (`data/vindr_splits.csv`) và **cùng cấu hình YOLO**; chỉ khác ảnh đầu vào.

| Mã | Đầu vào YOLO | Mô hình xóa xương | Chạy ở đâu | Bắt buộc? |
|---|---|---|---|---|
| **A** | Ảnh gốc | Không có (baseline) | Local | ✅ |
| **B1** | Ảnh xóa xương | **ResNet-BS** (Rajaraman et al. 2021), đầu vào 256px | Local | ✅ |
| **B2** | Ảnh xóa xương | **AE** (Gusarev et al. 2017, bản của hmchuong), đầu vào 1024px | Local | ✅ |
| B3 | Ảnh xóa xương | **GL-LCM** (Sun et al., MICCAI 2025), checkpoint SZCH-X-Rays | Kaggle miễn phí / local qua WSL2 | Nếu kịp |
| B4 | Ảnh xóa xương | Mô hình tự train (U-Net / ResNet-BS) trên JSRT | Local | Nếu kịp |
| C | 3 kênh [gốc, xóa xương, CLAHE] | Mô hình tốt nhất trong B | Local | Nếu kịp |

### Bảng kết quả cần điền (tập test tự chia từ train của Kaggle)
| Mã | mAP@50 | mAP@[0.5:0.95] | Ghi chú |
|---|---|---|---|
| A | | | |
| B1 | | | |
| B2 | | | |

Phân tích thêm theo từng loại bệnh (`results/course/seed42/compare_*.md`). Dự đoán: nốt/khối, đông đặc, xơ phổi có thể tốt lên;
vôi hóa có thể tệ đi (bị xóa cùng xương); tim to, giãn động mạch chủ ít thay đổi.

## Mô hình có sẵn đã kiểm tra

| Mô hình | Checkpoint | Đã kiểm tra | Lưu ý |
|---|---|---|---|
| ResNet-BS (Rajaraman 2021) | `resnet_bs.h5` (Keras) → `checkpoints/pretrained/rajaraman_resnet_bs.pt` | Bản PyTorch khớp Keras (sai số < 1e-5); tái tạo ảnh mẫu của tác giả với SSIM 0,98 | Repo không ghi giấy phép → chỉ dùng cho nghiên cứu, trích dẫn bài báo |
| AE (hmchuong / Gusarev 2017) | TF1 checkpoint → `checkpoints/pretrained/hmchuong_ae.pt` | Bản PyTorch khớp TensorFlow (sai số < 1e-5); tái tạo ảnh mẫu với SSIM 0,999 | Train trên **ảnh âm bản**: `infer.py` tự đảo màu. MIT license |
| GL-LCM (MICCAI 2025) | Google Drive (VQGAN + UNet, bản SZCH-X-Rays và JSRT) | Chưa chạy | Cần Linux; README ghi GPU ≥ 32 GB; ~8,5 giây/ảnh với 50 bước. Chưa có script cho ảnh tùy ý |
| BS-LDM (IEEE JBHI 2025) | Google Drive | Chưa chạy | 1000 bước, ~85 giây/ảnh → không thực tế cho cả VinDr |

## Nền tảng chạy và chi phí

Cường dùng [script môn học](CHAY_MON_HOC.md) trên cùng GPU thuê. Giữ phân vùng của SE374_results/data/vindr_splits.csv và dùng đủ 15.000 ảnh. Chạy seed 42, tối đa 50 epoch cho mỗi cấu hình. B3, B4 và Fusion nằm ngoài đợt này.

Dự trù 7–8 giờ, khoảng 49.000–56.000đ nếu giá 7.000đ/giờ. Kiểm tra tốc độ thực tế và tự trả GPU sau khi xác nhận bản sao.

## Công việc & phân công

Chi tiết từng bước, kế hoạch thuyết trình và danh sách code cần kiểm tra: [`PHAN_CONG.md`](PHAN_CONG.md).
Ký hiệu: **C** Cường · **H** Hương · **Q** Quân · **T** Thuận. Trạng thái: ✅ xong · 🟡 xong một phần · ⬜ chưa làm.

| # | Công việc | Phụ trách | Phụ thuộc | Trạng thái |
|---|---|---|---|---|
| 1 | Kiểm tra môi trường, GPU và dữ liệu bằng `train_course.sh --check` | C | | ⬜ |
| 2 | Tìm related works, điền `docs/related_works.md` | H (T hỗ trợ) | | 🟡 |
| 3 | Tải dữ liệu VinDr (Kaggle), kiểm tra file meta kích thước gốc | C | 1 | ⬜ |
| 4 | Cường giữ 20 bộ ảnh A/B1/B2 để Thuận và Hương xem xét | C | 6 | ⬜ |
| 5 | Chạy train_course.sh, kiểm tra A | C | 3 | ⬜ |
| 6 | Cùng script chạy tiếp B1, B2, đánh giá, xuất bảng và đóng gói kết quả | C | 5 | ⬜ |

| 7 | Đánh giá, so sánh mAP@50 / mAP@[0.5:0.95] theo bệnh, vẽ hình | H (T hỗ trợ) | 6 | ⬜ |
| 8 | (Tùy chọn) GL-LCM → B3 | C (mỗi người 1 shard) | 6 | ⬜ |
| 9 | (Tùy chọn) Tự train xóa xương → B4; PSNR/SSIM trên JSRT | Không giao (nếu dư thời gian) | 6 | ⬜ |
| 10 | App demo | Q (toàn bộ) | 6 | ⬜ |
| 11 | Báo cáo + slide; đưa checkpoints lên GitHub Releases | H báo cáo · T slide + thuyết trình · C Releases | 7 | ⬜ |

## Rủi ro & cách xử lý
| Rủi ro | Cách xử lý |
|---|---|
| Lệch miền: mô hình có sẵn học trên JSRT (phim scan Nhật) / SZCH, VinDr là X-quang số Việt Nam | Xem ảnh bằng mắt trước khi chạy hết; so sánh nhiều mô hình chính là để đo điều này |
| Xóa xương làm mất vôi hóa / gãy xương sườn | Phân tích theo từng bệnh, đây là phát hiện có giá trị |
| Tập test tự chia từ train của Kaggle (nhãn test Kaggle bị ẩn) | Ghi rõ trong báo cáo; mọi thí nghiệm dùng chung một cách chia |
| Hết thời gian train | Giảm `imgsz`/model nhưng giữ mọi thí nghiệm cùng cấu hình |
