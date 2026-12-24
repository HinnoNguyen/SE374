# SE374 · Đọc trước khi chạy và khi nhận kết quả

**Cường chạy cả A, B1, B2 trên một máy.** Hương nhận bảng số liệu, Quân nhận checkpoint để làm demo, Thuận nhận bảng so sánh và chuẩn bị thuyết trình. Không cần đợi người đóng gói quay lại để tiếp tục. Chỉ chạy [hướng dẫn môn học](docs/CHAY_MON_HOC.md). Không chạy thêm Fusion hay seed khác trong đợt này.

**Trạng thái ngày 24/12/2026** — Đã có kết quả sơ bộ trên 987 ảnh test. Lượt đầy đủ 15.000 ảnh đang chờ Cường chạy. Bảng dưới đây dùng để theo dõi lượt mới. Mỗi người điền ngày, liên kết và việc còn vướng vào bản trong repo khi bàn giao. Chỉ ghi vị trí lưu nội bộ nếu tài liệu không được chia sẻ công khai.

| Người | Việc cần xác nhận | Ngày, đường dẫn hoặc việc còn vướng |
|---|---|---|
| Cường | Đã tải và mở bản sao kết quả ngoài máy thuê, đã trả GPU | Chờ chạy |
| Cường | Đã gửi gói nhóm, cập nhật link checkpoint và mã nguồn dùng để chạy | Chờ kết quả |
| Hương | Đã chốt số liệu, nhận xét và bản báo cáo | Chờ số liệu |
| Quân | Đã thử demo trên máy trình bày, có video dự phòng | Chờ checkpoint YOLO |
| Thuận | Đã chốt slide, lịch tập, ngày báo cáo của nhóm | Chờ xác nhận lịch |

## 1. Cường · Trước khi trả GPU

1. Giải nén `SE374_MonHoc.zip`, cài môi trường, đặt dữ liệu và chạy đúng [các lệnh ở đây](docs/CHAY_MON_HOC.md). Giữ cùng đường dẫn BACKUP. Dùng cấu hình mặc định. Kiểm tra dung lượng và hạn lưu của ổ. Ghi lại GPU, giờ bắt đầu, chi phí thực tế và mọi thay đổi tham số.
2. Chờ dòng `SE374 complete` sau khi so sánh. Kiểm tra log đủ A, B1, B2, không thiếu ảnh. Lượt này có 10.500 train, 2.250 validation, 2.250 test nội bộ. Nếu bị ngắt, chạy lại cùng lệnh, cùng thư mục. Nếu hết giờ, giữ toàn bộ thư mục backup cùng log và báo rõ lượt dở dang. Không dùng kết quả cũ lấp chỗ trống.
3. Từ gốc thư mục đã giải nén, trong terminal đã đặt BACKUP, chạy:

```bash
python scripts/pack_course.py --backup "$BACKUP"
```

Lệnh kiểm tra split, ba dấu hoàn thành, file trọng số, số liệu 14 lớp và dòng ALL, đối chiếu hai bảng so sánh rồi tạo **$BACKUP/SE374_KetQua.zip**. Nếu thiếu bảng hoặc biểu đồ, xem lỗi trong course.log và chạy lại lệnh train cùng cấu hình để tái tạo bảng. Nếu thiếu file của một lượt, kiểm tra cả runs/suite/course/full/seed42 và bản sao trên ổ trước khi quyết định chạy lại.

4. **Tải ZIP xuống máy khác, giải nén thử**, mở `metrics/compare_AP50.csv` và kiểm tra có đủ ba file trong `weights/`. Giữ riêng bản sao đầy đủ `$BACKUP/course/full/`, `$BACKUP/course.log` và đúng bộ code đã chạy. ZIP nhóm không có last.pt, log, dự đoán từng ảnh hay ảnh minh họa. Nếu cần xem lại dự đoán, giữ `seed42/metrics/val_plots/` trong nơi lưu riêng có quyền truy cập. Trước khi trả máy, Cường giữ riêng 20 bộ ảnh cùng tên từ `runs/suite/course/full/datasets/{A,B1,B2}/images/test/` và nhãn tương ứng trong `A/labels/test/`. Ưu tiên ảnh có nhãn bất thường. Chỉ dùng trong phạm vi được phép, không đưa ảnh vào ZIP chung hay GitHub.
5. Dừng và trả máy trên trang dịch vụ, kiểm tra đã ngừng tính phí. Không cần chờ nhóm làm xong slide hoặc demo mới trả máy.

## 2. Cường · Giao cho nhóm ngay sau khi tải về

- Chia sẻ **SE374_KetQua.zip** trong nơi lưu riêng của nhóm và kiểm tra quyền tải. Giữ ba tên A_best.pt, B1_best.pt, B2_best.pt để tránh ghi đè. Ghi lại link ở bảng đầu trang.
- Đưa các bảng, biểu đồ tổng hợp trong `metrics/` vào `results/course/seed42/` trên repo. Giữ nguyên thư mục SE374_results của lượt cũ. Đưa checkpoint nhóm huấn luyện lên GitHub Releases của repo môn học, cập nhật mục Checkpoints trong README. Kiểm tra quyền phân phối đối với trọng số bên thứ ba. Không đăng toàn bộ ZIP nội bộ, ảnh VinDr, nhãn, khóa Kaggle hay log chứa thông tin riêng lên GitHub.
- Viết một đoạn cho Hương về nguồn dữ liệu, cách chia, gộp nhãn WBF, GPU, seed, batch, số epoch thực chạy và thời gian. Báo rõ nếu có lỗi, thiếu ảnh hoặc đổi cấu hình.

**Mẫu tin nhắn để Cường điền sau khi kiểm tra**

> Mình đã chạy xong A/B1/B2, seed 42, test nội bộ 2.250 ảnh. Gói kết quả [link nội bộ]. Code và checkpoint [link]. Hương lấy metrics, Quân lấy weights và initial_weights, Thuận lấy biểu đồ và phối hợp Quân chọn ảnh. Tình trạng GPU [đã trả/chưa trả]. Việc còn vướng [ghi cụ thể]. Mọi người xác nhận mở được file và cập nhật BAN_GIAO.md.

## 3. Người nhận · Làm song song

Các đường dẫn sau tính từ **SE374_KetQua.zip** đã giải nén. Trong lúc chờ, Hương hoàn thiện tài liệu liên quan, Quân dựng giao diện, Thuận xác nhận lịch nhóm và soạn phần phương pháp.

| Người | Lấy file nào | Làm gì và giao cho ai |
|---|---|---|
| **Hương** | `metrics/{A,B1,B2}.csv`, `metrics/compare_AP50.csv`, `metrics/compare_AP50_95.csv`, `{A,B1,B2}/results.csv` | Lấy dòng ALL trong metrics làm bảng test, nhân 100 để trình bày %. Dùng results.csv cho diễn biến validation. Điền bảng trong docs/PLAN.md, nêu lớp tăng, giảm và giới hạn một seed. Gửi Thuận bảng cuối cùng và 2–3 nhận xét, tổng hợp báo cáo. |
| **Quân** | `weights/A_best.pt`, `weights/B1_best.pt`, `weights/B2_best.pt` và `initial_weights/` | Ghép ảnh gốc với A, ảnh qua rajaraman_resnet_bs.pt với B1, ảnh qua hmchuong_ae.pt với B2. Dùng đúng tiền xử lý như src/bone_suppression/infer.py. Test 3–5 ảnh được phép sử dụng, hiển thị khung và độ tin cậy. Giao Thuận lệnh mở app và video dự phòng, gửi Hương mô tả app. |
| **Thuận** | `metrics/compare_*.png`, bảng của Hương, demo của Quân | Đối chiếu ảnh gốc và ảnh sau xử lý cùng mã ảnh. Chọn cả ví dụ cải thiện và bỏ sót nếu có, kiểm tra với nhãn. Chuẩn bị slide, câu hỏi phản biện và lịch tập. Không cần train B1 riêng. |

**Đọc kết quả cho đúng.** Không dùng chênh lệch giữa test 987 ảnh cũ và 2.250 ảnh mới để kết luận tăng dữ liệu có ích. So A/B1/B2 trong cùng lượt. Nếu A cao nhất vẫn báo cáo trung thực, không cần chạy thêm để cố nâng điểm. Một seed chưa đủ để kết luận ý nghĩa thống kê.

## 4. Khi gần báo cáo

- [ ] Thuận xác nhận buổi của nhóm với lịch lớp. Các buổi được nêu là 02/01, 16/01 và 30/01/2027. Chưa xác định nhóm thuộc ngày nào trong tài liệu này.
- [ ] Hương chốt báo cáo Word hoặc LaTeX theo mẫu Springer một cột, tối đa 8 trang nội dung và 2 trang tài liệu tham khảo. Phụ lục tùy chọn.
- [ ] Cường kiểm tra từ máy khác rằng mở được repo, link checkpoint và hướng dẫn tái lập. Quân kiểm tra mã nguồn demo, chạy thử ngoại tuyến và giữ video dự phòng.
- [ ] Thuận đối chiếu số trên slide với báo cáo. Tập đủ 15 phút có demo, chuẩn bị 5–10 phút hỏi đáp. Cường trả lời dữ liệu, Hương trả lời kết quả, Quân trả lời app, Thuận điều phối.
- [ ] Người quay lại sát ngày báo cáo đọc bảng đầu trang, tải bản cuối, thử mở link và xem phần còn vướng trước buổi tập. Không khởi chạy lại GPU chỉ để xem kết quả.

Yêu cầu nộp và thời lượng lấy từ SE374_BaoCaoDoAn.pdf của môn học. Dàn ý nói và việc chi tiết nằm trong docs/PHAN_CONG.md của repo.
