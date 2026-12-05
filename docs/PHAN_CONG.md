# Phân công công việc (4 thành viên)

Dựa trên bảng "Công việc & phân công" trong [`PLAN.md`](PLAN.md), giữ nguyên số thứ tự #. Cột "Phụ trách" bên đó còn trống, file này điền vào.

| Ký hiệu | Thành viên | MSSV | Email | Vai trò chính |
|:--:|---|---|---|---|
| **C** | Nguyễn Cao Cường | 24520237 | 24520237@gm.uit.edu.vn | Dữ liệu + chạy thí nghiệm trên Kaggle |
| **H** | Nguyễn Lan Hương | 23520588 | 23520588@gm.uit.edu.vn | Related works, phân tích kết quả, tổng hợp báo cáo |
| **Q** | Nguyễn Đình Hoàng Quân | 23521261 | 23521261@gm.uit.edu.vn | **Toàn bộ app demo** |
| **T** | Dương Quốc Thuận | 23521548 | 23521548@gm.uit.edu.vn | **Thuyết trình chính** + slide, chạy B1 |

**Nguyên tắc chia việc**
- **Q chỉ làm app** (#10), từ đầu đến cuối, kể cả phần app trong báo cáo và README.
- **T thuyết trình chính.** Vì vậy T được giao những việc giúp hiểu rõ đề tài: tự xem ảnh xóa xương (#4), tự chạy một thí nghiệm (#6a), góp ý related works, rồi làm slide. Đến lúc thuyết trình T đã tự làm từng bước nên dễ nói và dễ trả lời câu hỏi.
- **H nói 2 phần nhỏ** (related works, phân tích theo từng bệnh) vì đó là phần H trực tiếp làm. T nói phần còn lại.
- Code nào chạy lỗi hoặc thấy nghi thì xử lý theo **mục 5** (Code chưa chạy thật / cần kiểm tra).

**Ký hiệu trạng thái:** ✅ đã xong · 🟡 đang làm / xong một phần · ⬜ chưa làm

> Trạng thái cập nhật ngày 05/12/2026, dựa trên những gì đã có trong repo. Ai xong việc nào thì tự đổi ⬜ thành ✅ ở file này **và** ở bảng trong `PLAN.md`.

---

## 1. Những gì đã xong

| Việc | Đầu ra | Hoàn thành |
|---|---|:--:|
| Chọn đề tài, chốt hướng làm theo góp ý giảng viên (dùng checkpoint có sẵn, đo mAP) | `README.md`, `docs/PLAN.md` | ✅ |
| Viết toàn bộ code pipeline: xóa xương, chuẩn bị dữ liệu YOLO, train, đánh giá, so sánh | `src/`, `scripts/`, `notebooks/vindr_experiments.ipynb` | ✅ (mới chạy trên dữ liệu giả, **chưa** chạy trên VinDr thật) |
| Chuyển checkpoint ResNet-BS (Rajaraman) và AE (hmchuong) sang PyTorch, kiểm tra khớp bản gốc (sai số < 1e-5) | `checkpoints/pretrained/*.pt` (không có trên git, tạo lại bằng `scripts/convert_pretrained.py`) | ✅ |
| Danh sách tài liệu tham khảo + BibTeX | `docs/references.md`, `docs/references.bib` | ✅ |
| Khung related works (từ khóa tìm kiếm, bảng A/B/C, vài dòng đầu) | `docs/related_works.md` | 🟡 (bảng C và phần kết luận còn trống) |

---

## 2. Bảng phân công tổng

| # | Công việc | Chính | Hỗ trợ | Phụ thuộc | Đầu ra bàn giao | Hoàn thành |
|---|---|:--:|:--:|---|---|:--:|
| 1 | Cài môi trường, chạy `python scripts/smoke_test.py --with-yolo` | Cả nhóm | | | Mỗi người báo "smoke test pass" trong nhóm chat | ⬜ |
| 2 | Related works: hoàn thiện `docs/related_works.md` | **H** | T | | `docs/related_works.md`, cập nhật `references.bib` | 🟡 |
| 3 | Tải VinDr (Kaggle), kiểm tra file meta kích thước gốc | **C** | | 1 | Dữ liệu chạy được; `data/vindr_train_sizes.csv` | ⬜ |
| 4 | Xóa xương thử 20 ảnh bằng B1/B2, **xem ảnh bằng mắt**, nhận xét lệch miền | **T** | H | 1 | Ảnh trước/sau, 1 đoạn nhận xét (dùng luôn cho slide) | 🟡 (đã chuyển checkpoint, chưa chạy thử ảnh thật) |
| 5 | Kaggle: thí nghiệm **A_original** → commit `data/vindr_splits.csv`, `data/vindr_train_sizes.csv`, `results/` | **C** | | 3 | File split trên git (**commit trước khi ai chạy B**) | ⬜ |
| 6a | Kaggle: **B1_rajaraman** (xóa xương + YOLO) | **T** | C | 4, 5 | `results/detection/B1_rajaraman.csv`, `best.pt` | ⬜ |
| 6b | Kaggle: **B2_hmchuong**, chạy song song với 6a trên tài khoản khác | **C** | | 4, 5 | `results/detection/B2_hmchuong.csv`, `best.pt` | ⬜ |
| 7 | Đánh giá, `compare` mAP@50 / mAP@[0.5:0.95] theo bệnh, vẽ hình, phân tích | **H** | T | 6a, 6b | `results/detection/compare_*`, hình và đoạn phân tích | ⬜ |
| 8 | (Tùy chọn) GL-LCM → B3, chia `--shard i/n` cho 4 tài khoản Kaggle | **C** | cả nhóm (mỗi người 1 shard) | 6 | Ảnh B3, kết quả B3 | ⬜ |
| 9 | (Tùy chọn) Tự train xóa xương trên JSRT → B4; PSNR/SSIM | *Không giao* | | 6 | Chỉ làm nếu dư thời gian | ⬜ |
| 10 | **App demo** (ảnh gốc vs ảnh xóa xương, vùng bất thường do YOLO phát hiện) | **Q** | | 6 (làm trước được bằng checkpoint xóa xương có sẵn) | App chạy được, hướng dẫn chạy trong README, video demo dự phòng | ⬜ |
| 11a | Báo cáo | **H** tổng hợp | mỗi người viết phần mình | 7 | File báo cáo | ⬜ |
| 11b | Slide + thuyết trình | **T** | H (2 phần nhỏ), Q (demo) | 7, 10 | Slide, kịch bản nói | ⬜ |
| 11c | Đưa `best.pt` lên GitHub Releases, cập nhật bảng Checkpoints trong README | **C** | | 6 | Link Releases trong README | ⬜ |

---

## 3. Việc chi tiết của từng người

### C: Nguyễn Cao Cường (dữ liệu + Kaggle)

| Bước | Việc cụ thể | Hoàn thành |
|---|---|:--:|
| C1 | Chạy smoke test (#1) | ⬜ |
| C2 | Tạo `kaggle.json`, bấm *Join competition* VinBigData, tải dữ liệu theo [`data/README.md`](../data/README.md) (#3) | ⬜ |
| C3 | Kiểm tra file meta kích thước gốc, tạo `data/vindr_train_sizes.csv` (#3) | ⬜ |
| C4 | Chạy `run_experiment.py --experiment A_original` trên Kaggle T4 (#5) | ⬜ |
| C5 | **Commit ngay** `data/vindr_splits.csv`, `data/vindr_train_sizes.csv`, `results/`, rồi báo nhóm "split đã lên git" (#5) | ⬜ |
| C6 | Chỉ cho T cách mở notebook Kaggle, gắn dataset, chạy B1 (hỗ trợ #6a) | ⬜ |
| C7 | Chạy B2_hmchuong trên Kaggle, commit `results/` (#6b) | ⬜ |
| C8 | Đưa `best.pt` của A, B1, B2 lên GitHub Releases, điền link vào README (#11c) | ⬜ |
| C9 | Viết phần báo cáo: dữ liệu, cách chia tập, cấu hình YOLO, môi trường chạy | ⬜ |
| C10 | (Tùy chọn) GL-LCM → B3 (#8) | ⬜ |

### H: Nguyễn Lan Hương (related works, phân tích, báo cáo)

| Bước | Việc cụ thể | Hoàn thành |
|---|---|:--:|
| H1 | Chạy smoke test (#1) | ⬜ |
| H2 | Related works bảng A: tìm thêm bài dùng xóa xương cho **detection** (nốt phổi, tổn thương), kiểm tra lại trích dẫn Freedman 2011 (#2) | 🟡 |
| H3 | Related works bảng C: các kết quả detection trên VinDr-CXR (bài báo, top giải Kaggle), ghi rõ mAP đo theo IoU nào (#2) | ⬜ |
| H4 | Viết phần "Kết luận" của related works: đã có ai làm giống chưa, điểm mới của đồ án; gửi T đọc góp ý (#2) | ⬜ |
| H5 | Giúp T chạy thử `infer --limit 20` (máy H đã có sẵn 2 checkpoint) (hỗ trợ #4) | ⬜ |
| H6 | Viết sẵn khung báo cáo + code vẽ hình trong lúc chờ kết quả A/B1/B2 | ⬜ |
| H7 | Chạy `compare` cho AP50 và AP50_95, điền bảng kết quả trong `PLAN.md` (#7) | ⬜ |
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
| Q1 | Chạy smoke test (#1) | ⬜ |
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
| T1 | Chạy smoke test (#1) | ⬜ |
| T2 | Đọc `README.md`, `docs/PLAN.md`, tóm tắt bài [1] Rajaraman 2021 và [2] VinDr-CXR trong `docs/references.md` | ⬜ |
| T3 | Đọc bản related works của H, góp ý (hỗ trợ #2) | ⬜ |
| T4 | Chạy `infer --limit 20` bằng B1 và B2 (H giúp), **xem ảnh bằng mắt**, viết 1 đoạn nhận xét: xương mờ đi chưa, có mất chi tiết phổi không, có lệch miền không (#4) | ⬜ |
| T5 | Chọn 2–3 cặp ảnh trước/sau đẹp nhất để đưa vào slide (#4) | ⬜ |
| T6 | Sau khi C báo split đã lên git: chạy B1_rajaraman trên Kaggle bằng tài khoản của T, commit `results/` (#6a) | ⬜ |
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
| 2 | Related works: xóa xương đã giúp phân loại, chưa ai kiểm tra trên detection / VinDr | **H** | 2' |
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

## 5. Code chưa chạy thật / cần kiểm tra

Code hiện mới được thử trên **dữ liệu giả** (`smoke_test.py`). Những chỗ dưới đây chưa chạy trên dữ liệu thật hoặc có khả năng lỗi. Người phụ trách bước đó chạy thử trước và ghi kết quả vào cột "Hoàn thành".

| Code / bước | Vì sao nghi | Người kiểm tra | Hoàn thành |
|---|---|:--:|:--:|
| `scripts/smoke_test.py --with-yolo` | Chưa ai báo pass trên máy mình | Cả nhóm | ⬜ |
| `scripts/download_data.py`, `scripts/dicom_sizes.py` | Chưa chạy với dữ liệu VinDr thật; tên thư mục dataset trên Kaggle có thể khác | C | ⬜ |
| `run_experiment.py --auto-find /kaggle/input` | Tự dò đường dẫn dữ liệu; nếu Kaggle đổi tên thư mục sẽ báo không tìm thấy, khi đó truyền tay `--csv`, `--images-dir` | C | ⬜ |
| Thời gian train trên Kaggle | yolo11s, imgsz 1024, 50 epoch có thể vượt giới hạn 12 giờ/phiên của Kaggle: cần chạy tiếp bằng `--resume` | C, T | ⬜ |
| `convert_pretrained.py --which hmchuong` trên Kaggle | Cần TensorFlow. Nếu lỗi: tải 2 file `.pt` từ máy H lên Kaggle thành dataset riêng tư rồi truyền `--bs-ckpt` | C | ⬜ |
| `src/bone_suppression/infer.py` trên ảnh VinDr | Mới tái tạo đúng ảnh mẫu của tác giả; chưa xem kết quả trên ảnh Việt Nam (chính là #4) | T, H | ⬜ |
| `src/detection/compare.py`, `evaluate_yolo.py` | Chưa có kết quả thật để chạy | H | ⬜ |
| `src/detection/make_fused.py` (thí nghiệm C, tùy chọn) | Chưa dùng trong kế hoạch chính | Không ưu tiên | ⬜ |
| GL-LCM (B3, tùy chọn) | **Chưa có script** cho ảnh tùy ý; README tác giả yêu cầu GPU ≥ 32 GB | C | ⬜ |
| App demo | Chưa có | Q | ⬜ |

**Khi gặp lỗi hoặc thấy nghi**
1. Ghi lại lệnh đã chạy, toàn bộ thông báo lỗi, máy/nền tảng (Windows, Mac, Kaggle) và gửi vào nhóm chat. Người phụ trách bước đó xem trước.
2. Lỗi của checkpoint hoặc code gốc của tác giả (Rajaraman, hmchuong, GL-LCM): đọc mục *Issues* trên GitHub của tác giả, chưa có thì mở issue mới.
3. Nếu thấy nghi về **phương pháp** (cách chia tập, cách đo, kết quả bất thường như mAP giảm mạnh ở mọi bệnh) hoặc nhóm không tự giải quyết được: **mail hỏi thầy Bùi Cao Doanh (doanhbc@uit.edu.vn)**. Gom nhiều câu hỏi vào một mail, mỗi câu kèm bằng chứng (lệnh, lỗi, số liệu).

Mẫu mail:

```
Tiêu đề: [SE374.R11] Nhóm <...> – Hỏi về <vấn đề ngắn gọn>

Em chào thầy,
Em là <tên>, MSSV <...>, nhóm đề tài "Bone Suppression in Chest X-rays for Improving Abnormality Detection on VinDr-CXR".
Nhóm em đang gặp vấn đề ở bước <...>:
- Đã làm: <lệnh / cách làm>
- Kết quả: <lỗi hoặc số liệu, đính kèm ảnh chụp nếu có>
- Nhóm đã thử: <...>
Nhóm em muốn hỏi thầy: <câu hỏi cụ thể>.
Em cảm ơn thầy.
```

---

## 6. Thứ tự và mốc phối hợp

| Mốc | Việc | Ai |
|---|---|---|
| **Tuần 1** | Cả nhóm làm #1. Song song: C làm #3; H làm #2; T đọc tài liệu (T2) và chạy #4 cùng H; **Q dựng app với 2 checkpoint xóa xương có sẵn (Q2–Q4)** | Cả nhóm |
| **Tuần 2** | C chạy A (#5) và **commit `data/vindr_splits.csv`** ngay khi xong. T và C chỉ bắt đầu #6a/#6b sau mốc này. Q làm tiếp app, H viết khung báo cáo | C → T, C |
| **Tuần 3** | T chạy B1, C chạy B2 song song. H chuẩn bị code vẽ hình. Q hoàn thiện giao diện, viết README phần app | T, C, H, Q |
| **Tuần 4** | H làm #7. Q gắn `best.pt` vào app (Q5–Q6). T làm slide. C đưa checkpoint lên Releases | Cả nhóm |
| **Trước hạn nộp 1 tuần** | Hoàn thiện báo cáo (H), slide (T), video demo (Q). **Tập thuyết trình cả nhóm** | Cả nhóm |

Tuần chỉ là gợi ý; điều chỉnh theo hạn nộp của giảng viên.

## Quy tắc chung (từ README / PLAN)

- Mọi thí nghiệm YOLO chạy trên **cùng nền tảng (Kaggle T4)** với **cùng cấu hình** `--model --imgsz --epochs --batch`. Không trộn máy.
- Dùng chung **một** cách chia tập: `data/vindr_splits.csv` (C tạo, mọi người dùng, không tự tạo lại).
- Commit `results/` và file split lên git. `best.pt` và `checkpoints/*.pt` lên GitHub Releases, không commit vào git.
- **Không** commit ảnh hay CSV dữ liệu VinDr (giấy phép cấm chia sẻ lại).
- Làm trên nhánh riêng, mở PR vào `dev`; mỗi người chỉ sửa phần của mình để tránh xung đột.
- Xong việc nào thì đổi ⬜ thành ✅ ở file này và ở bảng trong `PLAN.md`.
