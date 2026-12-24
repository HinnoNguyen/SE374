# Thực nghiệm VinDr trên GPU thuê

Mặc định huấn luyện YOLO11s ở 1024 px, batch 8, tối đa 50 epoch, patience 15. Mỗi lượt bắt đầu từ yolo11s.pt. Seed 42 chạy A, B1, B2, C0, C1, C2. Seed 123 chạy lại A và hai cấu hình còn lại có mAP@50–95 validation cao nhất ở seed 42. Không chọn bằng test. Nếu hòa điểm thì lấy theo thứ tự trên.

| Mã | Đầu vào |
|---|---|
| A | Ảnh gốc |
| B1, B2 | ResNet-BS, Autoencoder tương ứng |
| C0 | Gốc, gốc, CLAHE |
| C1 | Gốc, B1, CLAHE |
| C2 | Gốc, B2, CLAHE |

Các kênh ghi theo thứ tự BGR của OpenCV. YOLO đọc sang RGB. Tắt tăng cường HSV cho tất cả lượt mới để tránh pha trộn các kênh. So C1 và C2 với C0 để tách tác động của xóa xương khỏi CLAHE. Khi so với các lượt cũ, cần ghi rõ khác biệt augmentation và tập validation.

## Chuẩn bị

- Dùng môi trường Linux có PyTorch CUDA và torchvision tương thích. Từ thư mục repo chạy `python -m pip install -r requirements.txt`. Nên lưu phiên bản thư viện, ưu tiên môi trường đã dùng lần trước.
- Đặt train.csv có nhãn và thư mục 15.000 PNG tại data/raw/ hoặc truyền `--raw /duong/dan`. Metadata và split lấy từ SE374_results/data. Không sử dụng 3.000 ảnh test chính thức.
- Chép hai file rajaraman_resnet_bs.pt và hmchuong_ae.pt vào checkpoints/pretrained/. Đặt yolo11s.pt ở gốc repo nếu máy không có mạng. Chỉ dùng checkpoint từ nguồn tin cậy.
- Dự trù khoảng 120 GB trống cho dữ liệu trung gian, tùy độ nén. Đặt BACKUP trên ổ lưu bền vững, kiểm tra ổ vẫn giữ dữ liệu sau khi trả GPU. Ổ cục bộ tạm thời sẽ mất cùng máy.
- Có thể chạy thử CPU bằng `python -m scripts.check_suite` với hai checkpoint xóa xương và 8 ảnh giả.

## Lệnh chạy từ gốc repo

```bash
export BACKUP=/mnt/persistent/se374
bash scripts/train_suite.sh --check
bash scripts/train_suite.sh
```

Thay đường dẫn bằng ổ thật trên máy thuê. Lệnh kiểm tra đọc danh sách ảnh, nhãn, metadata, kiểm tra CUDA, nạp YOLO và ghi cấu hình. Lệnh sau chạy tuần tự. Dùng tmux nếu kết nối SSH có thể ngắt. Nếu chỉ muốn 6 lượt, thêm `--repeat-seed 0` ở cả hai lệnh. Khi đổi tham số dùng `--tag v2` để tách kết quả. Chỉ chạy một tiến trình cho mỗi tag và mode.

Ước tính 9 lượt mất 19,5 giờ train nếu tốc độ giữ nguyên theo số ảnh. 24 giờ tương ứng 168.000đ ở mức 7.000đ/giờ. Tạo ảnh fusion, ghi ổ và đánh giá có thể tốn thêm thời gian. Script không quản lý hóa đơn hoặc tự tắt máy. Cài giới hạn giờ ở dịch vụ cho thuê và kiểm tra tốc độ sau vài epoch.

## Đối chiếu dữ liệu

| Chế độ | Train | Val | Test nội bộ |
|---|---:|---:|---:|
| full mặc định | 10.500 | 2.250 | 2.250 |
| sampled | 4.538 | 966 | 2.250 |
| legacy | Không train | Không train | 2.250 |

Hai lệnh sau là tùy chọn, ngoài dự toán 9 lượt. Lệnh đầu đánh giá lại 3 checkpoint cũ. Thư mục truyền vào phải chứa A_original, B1_rajaraman và B2_hmchuong, mỗi thư mục có weights/best.pt. Lệnh sau train lại 6 cấu hình lấy mẫu. Hai chế độ đều giữ nguyên phân vùng gốc và dùng toàn bộ test nội bộ.

```bash
bash scripts/train_suite.sh --mode legacy --legacy /path/to/old/runs/vindr
bash scripts/train_suite.sh --mode sampled --repeat-seed 0
```

## Khôi phục và đọc kết quả

- Chạy lại đúng lệnh, cùng đường dẫn và cấu hình. Script bỏ qua lượt hoàn tất, tiếp tục last.pt nếu còn trạng thái huấn luyện. Đổi máy cần khôi phục cả dữ liệu và môi trường theo đường dẫn cũ. Ảnh trung gian có thể tạo lại.
- Thư mục làm việc là runs/suite/v1/full. Bản sao nằm trong $BACKUP/v1/full. Mỗi epoch ghi best.pt nếu có, last.pt và results.csv. Khi train xong, YOLO có thể loại trạng thái optimizer nên checkpoint hoàn tất dùng cho suy luận. File suite.log ở gốc BACKUP.
- Xem seed42/metrics/compare_AP50.csv và compare_AP50_95.csv, sau đó đối chiếu seed123/metrics cho ba cấu hình được lặp. Dự đoán JSON nằm dưới metrics/val_plots nếu có phát hiện. Không đối chiếu trực tiếp mAP trên 987 ảnh với mAP trên 2.250 ảnh để kết luận hiệu quả của việc thêm dữ liệu.
