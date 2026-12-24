# SE374 – Chạy A, B1, B2

Dùng **train_course.sh** từ gốc thư mục giải nén. Script chạy YOLO11s với ảnh gốc (A), ResNet-BS (B1) và Autoencoder (B2), so sánh rồi kết thúc. Seed 42, 1024 px, batch 8, tối đa 50 epoch, patience 15. Tắt tăng cường HSV cho cả ba giống bộ script mới. Giữ nguyên 10.500 ảnh train, 2.250 validation và 2.250 test nội bộ. Không dùng 3.000 ảnh test chính thức.

## Máy Linux có GPU

1. Dùng môi trường Python có PyTorch CUDA và torchvision tương thích. Bản ZIP kèm hai checkpoint xóa xương. Đặt yolo11s.pt ở gốc nếu máy không có mạng, nếu không Ultralytics sẽ tải khi cần.
2. Đặt train.csv có nhãn và thư mục 15.000 ảnh PNG dưới data/raw/. Nếu dùng Kaggle CLI đã đăng nhập và đã chấp nhận điều kiện cuộc thi, sau khi cài thư viện có thể chạy `python scripts/download_data.py --what vindr`.
3. Thay đường dẫn BACKUP bên dưới bằng ổ lưu bền vững thực tế của máy thuê. Kiểm tra dung lượng, quyền ghi và thời hạn lưu trước khi chạy.

```bash
python -m pip install -r requirements.txt
export BACKUP=/mnt/persistent/se374
bash scripts/train_course.sh --check && bash scripts/train_course.sh
```

Nếu dữ liệu ở chỗ khác, thêm `--raw /path/to/raw` cho cả hai lệnh bash. Dùng tmux khi kết nối SSH. Chạy lại cùng lệnh để bỏ qua lượt đã xong và tiếp tục từ last.pt nếu có trạng thái huấn luyện. Nếu đổi máy cần giữ cùng đường dẫn, dữ liệu và cấu hình.

## Cường làm ngay sau khi chạy

Đọc [bảng bàn giao](../BAN_GIAO.md) trước khi trả GPU. Từ gốc thư mục giải nén, dùng lại biến BACKUP đã đặt ở trên.

```bash
python scripts/pack_course.py --backup "$BACKUP"
```

Tải `$BACKUP/SE374_KetQua.zip` về máy khác, mở kiểm tra và giữ bản sao lưu đầy đủ. Sau khi trả GPU, gửi link nội bộ cho Hương, Quân, Thuận và điền trạng thái trong BAN_GIAO.md.

## Kết quả cần giữ

- $BACKUP/course.log ghi nhật ký.
- $BACKUP/course/full/ chứa config.json, split.csv, initial_weights và seed42.
- seed42/{A,B1,B2}/weights/ chứa best.pt và last.pt. Dùng best.pt cho demo.
- seed42/metrics/ có CSV từng mô hình, compare_AP50 và compare_AP50_95 dạng CSV, Markdown và biểu đồ PNG. Các chỉ số CSV dùng thang 0–1.
- Ảnh xóa xương trung gian ở runs/suite/course/full/datasets/ trên máy chạy, không được sao lưu tự động. Giữ riêng nếu cần dùng lại.

Ước tính 7–8 giờ trên GPU tương đương lần trước, có thể lâu hơn. Script không tự trả GPU. Kiểm tra bản sao rồi dừng máy thuê để tránh tính thêm giờ. Giữ mã nguồn và checkpoint để nộp theo hướng dẫn môn học. Không đăng dữ liệu VinDr lên GitHub.
