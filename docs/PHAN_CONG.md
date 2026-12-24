# Phân công công việc (4 thành viên)

**[Đọc hướng dẫn bàn giao trước](../BAN_GIAO.md)**. Cường chạy toàn bộ A, B1, B2 theo [CHAY_MON_HOC.md](CHAY_MON_HOC.md). Bảng #5–7 theo dõi lượt đủ 15.000 ảnh.

| Ký hiệu | Thành viên | MSSV | Email | Vai trò chính |
|:--:|---|---|---|---|
| **C** | Nguyễn Cao Cường | 24520237 | 24520237@gm.uit.edu.vn | Chạy, kiểm tra và bàn giao cả A/B1/B2 |
| **H** | Nguyễn Lan Hương | 23520588 | 23520588@gm.uit.edu.vn | Related works, phân tích kết quả, tổng hợp báo cáo |
| **Q** | Nguyễn Đình Hoàng Quân | 23521261 | 23521261@gm.uit.edu.vn | **Toàn bộ app demo** |
| **T** | Dương Quốc Thuận | 23521548 | 23521548@gm.uit.edu.vn | **Thuyết trình chính** + slide và ảnh minh họa |


**Ký hiệu trạng thái:** ✅ đã xong · 🟡 đang làm / xong một phần · ⬜ chưa làm

> Trạng thái cập nhật ngày 24/12/2026, dựa trên những gì đã có trong repo. Ai xong việc nào thì tự đổi ⬜ thành ✅ ở file này **và** ở bảng trong `PLAN.md`.

---

## 1. Những gì đã xong

| Việc | Đầu ra | Hoàn thành |
|---|---|:--:|
| Chọn đề tài, chốt hướng làm theo góp ý giảng viên (dùng checkpoint có sẵn, đo mAP) | `README.md`, `docs/PLAN.md` | ✅ |
| Viết toàn bộ code pipeline: xóa xương, chuẩn bị dữ liệu YOLO, train, đánh giá, so sánh | `src/`, `scripts/`, `notebooks/vindr_experiments.ipynb` | ✅ Đã có [lượt sơ bộ](../KET_QUA_THUC_NGHIEM.md), chờ lượt đầy đủ |
| Chuyển checkpoint ResNet-BS (Rajaraman) và AE (hmchuong) sang PyTorch, kiểm tra khớp bản gốc (sai số < 1e-5) | `checkpoints/pretrained/*.pt` (không có trên git, tạo lại bằng `scripts/convert_pretrained.py`) | ✅ |
| Danh sách tài liệu tham khảo + BibTeX | `docs/references.md`, `docs/references.bib` | ✅ |
| Khung related works (từ khóa tìm kiếm, bảng A/B/C, vài dòng đầu) | `docs/related_works.md` | 🟡 (bảng C và phần kết luận còn trống) |

---

## 2. Bảng phân công tổng

| # | Công việc | Chính | Hỗ trợ | Phụ thuộc | Đầu ra bàn giao | Hoàn thành |
|---|---|:--:|:--:|---|---|:--:|
| 1 | Kiểm tra môi trường GPU bằng `bash scripts/train_course.sh --check` | **C** | | | Đủ dữ liệu và checkpoint | ⬜ |
| 2 | Related works: hoàn thiện `docs/related_works.md` | **H** | T | | `docs/related_works.md`, cập nhật `references.bib` | 🟡 |
| 3 | Kiểm tra 15.000 PNG, train.csv và train_meta.csv | **C** | | 1 | Kết quả --check | ⬜ |
| 4 | Giữ 20 bộ ảnh cùng mã từ lượt chạy để xem trước/sau | **C** | T, H | 6b | Ảnh giữ riêng, Thuận viết nhận xét | ⬜ |
| 5 | Chạy train_course.sh cho A và kiểm tra split | **C** | | 3 | split.csv, A.csv, A_best.pt | ⬜ |
| 6a | Cùng script chạy B1 | **C** | | 5 | B1.csv, B1_best.pt | ⬜ |
| 6b | Cùng script chạy B2, kiểm tra và bàn giao | **C** | | 6a | B2.csv, B2_best.pt, SE374_KetQua.zip | ⬜ |

| 7 | Phân tích bảng Cường đã xuất theo từng bệnh | **H** | T | 6b | `results/course/seed42/compare_*`, nhận xét | ⬜ |
| 8 | (Tùy chọn) GL-LCM → B3, chia `--shard i/n` cho 4 tài khoản Kaggle | **C** | cả nhóm (mỗi người 1 shard) | 6 | Ảnh B3, kết quả B3 | ⬜ |
| 9 | (Tùy chọn) Tự train xóa xương trên JSRT → B4; PSNR/SSIM | *Không giao* | | 6 | Chỉ làm nếu dư thời gian | ⬜ |
| 10 | **App demo** (ảnh gốc vs ảnh xóa xương, vùng bất thường do YOLO phát hiện) | **Q** | | 6 (làm trước được bằng checkpoint xóa xương có sẵn) | App chạy được, hướng dẫn chạy trong README, video demo dự phòng | ⬜ |
| 11a | Báo cáo | **H** tổng hợp | mỗi người viết phần mình | 7 | File báo cáo | ⬜ |
| 11b | Slide + thuyết trình | **T** | H (2 phần nhỏ), Q (demo) | 7, 10 | Slide, kịch bản nói | ⬜ |
| 11c | Đưa `best.pt` lên GitHub Releases, cập nhật bảng Checkpoints trong README | **C** | | 6 | Link Releases trong README | ⬜ |

---

## 3. Việc chi tiết của từng người

### C: Nguyễn Cao Cường (phụ trách toàn bộ lượt chạy trên GPU thuê)

| Bước | Việc cụ thể | Hoàn thành |
|---|---|:--:|
| C1 | Kiểm tra môi trường, ổ lưu và dữ liệu theo CHAY_MON_HOC.md (#1) | ⬜ |
| C2 | Chuẩn bị dữ liệu VinDr theo [hướng dẫn chạy](CHAY_MON_HOC.md) | ⬜ |
| C3 | Đối chiếu metadata và số ảnh 10.500 / 2.250 / 2.250 | ⬜ |
| C4 | Dùng train_course.sh chạy A → B1 → B2 và đánh giá tự động | ⬜ |
| C5 | Kiểm tra log và dùng pack_course.py tạo ZIP kết quả | ⬜ |
| C6 | Tải bản sao về máy khác, mở kiểm tra, trả GPU và xác nhận ngừng tính phí | ⬜ |
| C7 | Gửi ZIP nội bộ, điền link ở BAN_GIAO.md và đưa bảng tổng hợp vào results/course/seed42/ | ⬜ |

| C8 | Đưa `best.pt` của A, B1, B2 lên GitHub Releases, điền link vào README (#11c) | ⬜ |
| C9 | Viết phần báo cáo: dữ liệu, cách chia tập, cấu hình YOLO, môi trường chạy | ⬜ |
| C10 | (Tùy chọn) GL-LCM → B3 (#8) | ⬜ |

### H: Nguyễn Lan Hương (related works, phân tích, báo cáo)

| Bước | Việc cụ thể | Hoàn thành |
|---|---|:--:|
| H1 | Chuẩn bị khung bảng kết quả | ⬜ |
| H2 | Related works bảng A: tìm thêm bài dùng xóa xương cho **detection** (nốt phổi, tổn thương), kiểm tra lại trích dẫn Freedman 2011 (#2) | 🟡 |
| H3 | Related works bảng C: các kết quả detection trên VinDr-CXR (bài báo, top giải Kaggle), ghi rõ mAP đo theo IoU nào (#2) | ⬜ |
| H4 | Viết phần "Kết luận" của related works: đã có ai làm giống chưa, điểm mới của đồ án; gửi T đọc góp ý (#2) | ⬜ |
| H5 | Cùng Thuận xem 20 bộ ảnh Cường đã xử lý | ⬜ |
| H6 | Viết sẵn khung báo cáo + code vẽ hình trong lúc chờ kết quả A/B1/B2 | ⬜ |
| H7 | Đọc bảng AP50 và AP50_95 do Cường xuất, điền bảng kết quả trong `PLAN.md` (#7) | ⬜ |
| H8 | Phân tích theo từng bệnh: bệnh nào tốt lên, bệnh nào tệ đi, so với dự đoán trong `PLAN.md` (#7) | ⬜ |
| H9 | Tổng hợp báo cáo từ phần của C, Q, T (#11a) | ⬜ |
| H10 | Chuẩn bị nói 2 phần nhỏ khi thuyết trình (xem mục 4) | ⬜ |

### Q: Nguyễn Đình Hoàng Quân (toàn bộ app)

App làm được ngay với 2 checkpoint xóa xương có sẵn; phần YOLO gắn sau khi có `best.pt`. Gợi ý dùng **Gradio** hoặc **Streamlit** (Python, gọi thẳng code có sẵn trong `src/`, không cần viết lại mô hình).

Code dùng lại được:
- Đọc ảnh PNG/DICOM: `src/common/io.py` (`imread_gray`, `read_dicom`)
- Nạp mô hình xóa xương: `src/bone_suppression/models.py` (`load_checkpoint`)
- Xóa xương 1 ảnh: `src/bone_suppression/infer.py` (`suppress`; xem `main()` để biết cách lấy `model_size` và `invert` từ checkpoint)
- Phát hiện bất thường: `ultralytics.YOLO("best.pt").predict(...)`

| Bước | Việc cụ thể | Hoàn thành |
|---|---|:--:|
| Q1 | Kiểm tra môi trường app | ⬜ |
| Q2 | Chọn framework, dựng khung app: tải ảnh lên (PNG/JPG/DICOM), hiển thị ảnh | ⬜ |
| Q3 | Chọn mô hình xóa xương (B1 ResNet-BS / B2 AE), hiện **ảnh gốc và ảnh xóa xương cạnh nhau** (+ lớp xương nếu muốn) | ⬜ |
| Q4 | Thêm thanh trượt so sánh hoặc chế độ phóng to để xem chi tiết | ⬜ |
| Q5 | Khi có `best.pt` (A, B1, B2): vẽ box YOLO lên ảnh, kèm tên bệnh + độ tin cậy, chọn được ngưỡng confidence | ⬜ |
| Q6 | Hiện kết quả so sánh "ảnh gốc + YOLO A" với "ảnh xóa xương + YOLO B" trên cùng 1 ảnh | ⬜ |
| Q7 | Dòng cảnh báo "Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ" | ⬜ |
| Q8 | Chuẩn bị 3–5 ảnh mẫu để demo (**không** commit ảnh VinDr lên git: dùng ảnh mẫu được phép chia sẻ, hoặc giữ trên máy) | ⬜ |
| Q9 | Viết mục "🖥️ Ứng dụng demo" trong README: cài đặt, lệnh chạy, ảnh chụp màn hình | ⬜ |
| Q10 | Quay **video demo dự phòng** (phòng khi máy lỗi lúc thuyết trình) | ⬜ |
| Q11 | Viết phần app trong báo cáo (kiến trúc, giao diện, cách dùng) | ⬜ |
| Q12 | Gửi T bản app chạy được trước buổi tập thuyết trình, chỉ T các thao tác demo | ⬜ |

### T: Dương Quốc Thuận (thuyết trình chính)

| Bước | Việc cụ thể | Hoàn thành |
|---|---|:--:|
| T1 | Xác nhận lịch báo cáo của nhóm | ⬜ |
| T2 | Đọc `README.md`, `docs/PLAN.md`, tóm tắt bài [1] Rajaraman 2021 và [2] VinDr-CXR trong `docs/references.md` | ⬜ |
| T3 | Đọc bản related works của H, góp ý (hỗ trợ #2) | ⬜ |
| T4 | Nhận 20 bộ ảnh A/B1/B2 từ Cường. Nhận xét mức mờ xương, chi tiết phổi và khả năng lệch miền | ⬜ |
| T5 | Chọn 2–3 cặp ảnh trước/sau đẹp nhất để đưa vào slide (#4) | ⬜ |
| T6 | Nhận biểu đồ từ Cường, đối chiếu với số Hương chốt, đưa vào slide (#7) | ⬜ |
| T7 | Làm slide theo dàn ý ở mục 4 (#11b) | ⬜ |
| T8 | Viết kịch bản nói, nhờ H và C đọc lại phần kỹ thuật | ⬜ |
| T9 | Tập thuyết trình cả nhóm ít nhất 1 lần, bấm giờ | ⬜ |
| T10 | Chuẩn bị danh sách câu hỏi có thể bị hỏi + câu trả lời (xem mục 4) | ⬜ |

---

## 4. Kế hoạch thuyết trình

Thời lượng tạm tính 15 phút; đổi theo yêu cầu của giảng viên, giữ tỉ lệ.

| Phần | Nội dung | Người nói | Thời gian |
|---|---|:--:|:--:|
| 1 | Mở đầu: vấn đề xương sườn che tổn thương, câu hỏi nghiên cứu | **T** | 1,5' |
| 2 | Related works: xóa xương đã giúp phân loại, khoảng trống về detection trên VinDr theo tài liệu đã khảo sát | **H** | 2' |
| 3 | Dữ liệu VinDr-CXR, 14 loại bất thường, cách chia tập | **T** | 1,5' |
| 4 | Phương pháp: sơ đồ A / B1 / B2, 2 mô hình xóa xương, YOLO cùng cấu hình | **T** | 2,5' |
| 5 | Ảnh trước/sau xóa xương, nhận xét lệch miền | **T** | 1' |
| 6 | Kết quả tổng: bảng mAP@50, mAP@[0.5:0.95] | **T** | 1,5' |
| 7 | Phân tích theo từng bệnh (bệnh nào tốt lên/tệ đi, vì sao) | **H** | 2' |
| 8 | Demo app | **T** nói, **Q** thao tác máy | 2' |
| 9 | Kết luận, hạn chế, hướng phát triển | **T** | 1' |
| | Hỏi đáp: T trả lời chính; câu về dữ liệu/Kaggle → C, về app → Q, về related works/kết quả từng bệnh → H | | |

> Nếu H không muốn nói phần 7 thì T nói luôn, H chỉ nói phần 2.

**Câu hỏi nên chuẩn bị trước (T10)**
- Vì sao không tự train mô hình xóa xương? (Góp ý của giảng viên: tốn thời gian, dùng checkpoint có sẵn trước.)
- Mô hình xóa xương học trên JSRT (Nhật), áp lên VinDr (Việt Nam) có bị lệch miền không? (Phần 5 + phân tích.)
- Vì sao dùng mAP@50 và mAP@[0.5:0.95], không phải mAP@0.4 như cuộc thi Kaggle?
- Tập test lấy từ đâu? (Tự chia từ tập train của Kaggle vì nhãn test bị ẩn; mọi thí nghiệm dùng chung một cách chia.)
- Vì sao vôi hóa có thể tệ đi sau khi xóa xương?
- Kết quả có ý nghĩa thống kê không, chênh lệch bao nhiêu thì đáng tin?

---

## 5. Kiểm tra lượt chạy đầy đủ

- Cường kiểm tra cấu hình, dữ liệu, GPU và ổ sao lưu. Bản môn học đã được kiểm tra luồng điều phối bằng mô phỏng. Chưa xác nhận chạy đủ 15.000 ảnh.
- Cường ghi lại bước đang chạy, lỗi và vị trí checkpoint nếu bị ngắt. Xem [hướng dẫn khôi phục và bàn giao](../BAN_GIAO.md).
- Hương kiểm tra dòng ALL và hai chỉ số trên cùng tập test. Quân kiểm tra ba checkpoint đúng đầu vào. Thuận kiểm tra số trên slide khớp báo cáo.

## 6. Thứ tự và mốc phối hợp

Trong lúc Cường chạy, Hương làm related works, Quân dựng giao diện, Thuận chuẩn bị slide phương pháp. Khi Cường giao ZIP, cả ba làm song song theo [bảng nhận việc](../BAN_GIAO.md). Trước báo cáo, Thuận tổ chức chạy thử demo và tập nói đủ 15 phút.

## Quy tắc chung

- Chỉ đưa bảng tổng hợp và biểu đồ so sánh vào results/course/seed42/. Cường cập nhật link checkpoint trong README.

- **Không** commit ảnh hay CSV dữ liệu VinDr (giấy phép cấm chia sẻ lại).
- Làm trên nhánh riêng, mở PR vào `dev`; mỗi người chỉ sửa phần của mình để tránh xung đột.
- Xong việc nào thì đổi ⬜ thành ✅ ở file này và ở bảng trong `PLAN.md`.
