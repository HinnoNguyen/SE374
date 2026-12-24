# Xóa bóng xương có giúp YOLO11s phát hiện bất thường trên ảnh X-quang ngực?

**Kết quả thực nghiệm sơ bộ trên VinDr-CXR · SE374 · 23–24/12/2026**

Trên cùng 987 ảnh kiểm thử, **ảnh gốc đạt mAP cao nhất ở cả hai thước đo**. So với ảnh gốc, ResNet-BS giảm 0,86 điểm phần trăm mAP@50 và Autoencoder giảm 0,51 điểm. Mức thay đổi khác nhau theo loại bất thường. Với ResNet-BS, AP@50 tăng 5,85 điểm ở lớp đông đặc phổi nhưng giảm 5,74 điểm ở lớp tràn dịch màng phổi.

Nhóm mới chạy mỗi cấu hình một lần với seed 42. Kết quả cho phép so sánh ba lượt chạy này. Cần lặp lại thí nghiệm để xác định các chênh lệch có ổn định hay không.

## 1. Thiết kế thí nghiệm

Nhóm huấn luyện riêng một YOLO11s cho mỗi loại ảnh đầu vào. Cả ba lượt dùng cùng trọng số khởi tạo `yolo11s.pt`, danh sách ảnh, nhãn và cấu hình huấn luyện. Nhóm dùng trực tiếp hai mô hình xóa xương đã huấn luyện sẵn.

| Mã | Ảnh đầu vào YOLO11s | Cách xử lý |
| --- | --- | --- |
| A | Ảnh gốc | PNG 1024 × 1024 từ bộ VinBigData trên Kaggle |
| B1 | Ảnh xóa xương bằng ResNet-BS của Rajaraman | Ước lượng thành phần cần loại bỏ ở 256 × 256, phóng thành phần đó lên 1024 × 1024 rồi trừ khỏi ảnh gốc |
| B2 | Ảnh xóa xương bằng Autoencoder của hmchuong | Xử lý ở 1024 × 1024, đảo mức xám trước và sau suy luận để khớp với mô hình |

**Dữ liệu.** Từ 15.000 ảnh có nhãn của Kaggle, nhóm chia theo ảnh với tỷ lệ 70/15/15, giữ mọi ảnh có bất thường và lấy ngẫu nhiên khoảng 20% ảnh bình thường trong từng tập. Cả ba lượt dùng chung `data/vindr_splits.csv`. Log ghi nhận không thiếu ảnh nào trong số 6.491 ảnh được chọn.

| Tập | Trước khi lấy mẫu | Đã sử dụng |
| --- | ---: | ---: |
| Huấn luyện | 10.500 | 4.538 |
| Xác thực (validation) | 2.250 | 966 |
| Kiểm thử (test) | 2.250 | 987 |
| **Tổng** | **15.000** | **6.491** |

Tập kiểm thử nội bộ có 3.824 khung chú thích thuộc 14 lớp. Nhóm gộp các khung của nhiều bác sĩ bằng Weighted Boxes Fusion. Tập kiểm thử chính thức gồm 3.000 ảnh của VinDr-CXR nằm ngoài thí nghiệm này.

**Cấu hình.** YOLO11s, ảnh 1024 × 1024, batch 8, 4 worker, 50 epoch, patience 15, seed 42. Máy sử dụng RTX 5060 Ti, PyTorch 2.9.1+cu128 và Ultralytics 8.4.254. Cả ba lượt đều hoàn thành 50 epoch.

## 2. Kết quả trên tập kiểm thử

Nhóm đánh giá `best.pt` của mỗi lượt trên cùng tập test. Các chỉ số trong bảng tính bằng %. AP@50 đánh giá từng lớp tại ngưỡng IoU 0,50. AP@50–95 lấy trung bình trên các ngưỡng IoU từ 0,50 đến 0,95 với bước 0,05. mAP là trung bình AP của 14 lớp.

| Mã | Precision | Recall | mAP@50 | mAP@50–95 | F1 tối đa | Ngưỡng tin cậy tại F1 tối đa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 41,84 | 40,43 | 37,53 | 18,15 | 39,8 | 0,126 |
| B1 | 42,24 | 38,21 | 36,68 | 18,06 | 39,3 | 0,127 |
| B2 | 41,70 | 39,50 | 37,03 | 17,62 | 39,4 | 0,125 |

F1 tối đa và ngưỡng tương ứng lấy từ đường cong F1 của từng cấu hình trên tập test. Đây là thống kê mô tả. Khi triển khai, cần chọn ngưỡng trên tập validation trước khi đo trên tập test.

### Chênh lệch so với ảnh gốc

Các mức thay đổi dưới đây và trong bảng theo lớp tính bằng **điểm phần trăm**, lấy hiệu từ số liệu gốc trước khi làm tròn.

| So sánh | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| B1 − A | +0,40 | -2,23 | -0,86 | -0,09 |
| B2 − A | -0,15 | -0,94 | -0,51 | -0,53 |

B1 có precision cao nhất nhưng recall thấp nhất. B2 gần ảnh gốc hơn về mAP@50, trong khi B1 gần ảnh gốc hơn về mAP@50–95. Với mục tiêu tối đa hóa mAP chung, kết quả hiện tại ủng hộ việc giữ ảnh gốc làm đầu vào mặc định.

## 3. Tác động theo từng loại bất thường

B1 cải thiện AP@50 ở **5/14 lớp**, B2 ở **6/14 lớp**. Khi xét AP@50–95, các con số tương ứng là **6/14** và **3/14**. Chỉ hai lớp có mức tăng ở cả hai thước đo với cả hai phương pháp là giãn động mạch chủ và tim to.

### AP@50 trên tập test

Cột ảnh đếm số ảnh có ít nhất một khung thuộc lớp đó. Một ảnh có thể chứa nhiều lớp. Các cột A, B1, B2 tính bằng %, hai cột cuối là chênh lệch so với A.

| Lớp | Ảnh | Khung | A | B1 | B2 | B1 − A | B2 − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aortic enlargement | 469 | 576 | 81,62 | 82,04 | 83,26 | +0,42 | +1,64 |
| Atelectasis | 34 | 42 | 27,96 | 25,13 | 23,07 | -2,83 | -4,89 |
| Calcification | 64 | 113 | 23,87 | 23,97 | 25,19 | +0,10 | +1,33 |
| Cardiomegaly | 340 | 404 | 79,83 | 80,73 | 82,29 | +0,89 | +2,46 |
| Consolidation | 54 | 67 | 25,89 | 31,75 | 30,14 | +5,85 | +4,25 |
| ILD | 52 | 103 | 22,94 | 21,23 | 20,69 | -1,72 | -2,26 |
| Infiltration | 94 | 151 | 34,06 | 32,39 | 32,74 | -1,66 | -1,32 |
| Lung Opacity | 209 | 335 | 31,60 | 34,13 | 30,82 | +2,53 | -0,78 |
| Nodule/Mass | 113 | 214 | 41,61 | 39,65 | 43,96 | -1,96 | +2,36 |
| Other lesion | 178 | 317 | 11,43 | 10,97 | 11,50 | -0,46 | +0,07 |
| Pleural effusion | 163 | 315 | 52,14 | 46,40 | 49,79 | -5,74 | -2,35 |
| Pleural thickening | 295 | 625 | 28,58 | 24,91 | 26,40 | -3,67 | -2,18 |
| Pneumothorax | 14 | 23 | 26,36 | 25,09 | 25,14 | -1,27 | -1,22 |
| Pulmonary fibrosis | 227 | 539 | 37,57 | 35,10 | 33,37 | -2,46 | -4,20 |

### AP@50–95 trên tập test

| Lớp | A | B1 | B2 | B1 − A | B2 − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aortic enlargement | 48,97 | 49,21 | 49,71 | +0,24 | +0,74 |
| Atelectasis | 10,44 | 10,31 | 8,50 | -0,13 | -1,93 |
| Calcification | 11,39 | 11,02 | 11,18 | -0,37 | -0,21 |
| Cardiomegaly | 53,07 | 53,28 | 54,32 | +0,21 | +1,25 |
| Consolidation | 11,15 | 12,66 | 10,93 | +1,51 | -0,22 |
| ILD | 10,24 | 8,87 | 9,36 | -1,37 | -0,88 |
| Infiltration | 14,49 | 14,07 | 15,46 | -0,42 | +0,97 |
| Lung Opacity | 11,43 | 12,84 | 11,38 | +1,41 | -0,04 |
| Nodule/Mass | 21,83 | 21,41 | 21,41 | -0,41 | -0,41 |
| Other lesion | 4,31 | 4,44 | 3,82 | +0,13 | -0,49 |
| Pleural effusion | 19,72 | 17,97 | 18,81 | -1,75 | -0,91 |
| Pleural thickening | 9,42 | 8,06 | 8,42 | -1,36 | -1,00 |
| Pneumothorax | 12,77 | 15,22 | 11,64 | +2,45 | -1,13 |
| Pulmonary fibrosis | 14,83 | 13,43 | 11,71 | -1,40 | -3,12 |

### Những thay đổi đáng kiểm tra lại

- **Đông đặc phổi (Consolidation).** B1 tăng 5,85 điểm AP@50 và 1,51 điểm AP@50–95. Recall tăng từ 28,36% lên 37,31%. B2 tăng 4,25 điểm AP@50 nhưng giảm 0,22 điểm AP@50–95. Tập test chỉ có 54 ảnh với 67 khung thuộc lớp này.
- **Nốt hoặc khối (Nodule/Mass).** B2 tăng 2,36 điểm AP@50, nhưng AP@50–95 giảm 0,41 điểm và recall giảm từ 56,07% xuống 50,93%. Chỉ nhìn AP@50 có thể dẫn đến kết luận quá lạc quan về khả năng định vị và giảm bỏ sót.
- **Tràn dịch màng phổi (Pleural effusion).** B1 giảm 5,74 điểm AP@50 và recall giảm từ 50,16% xuống 40,63%. Cả B1 và B2 đều giảm trên cả hai thước đo AP. Nên đối chiếu các ảnh mà A phát hiện đúng nhưng hai mô hình còn lại bỏ sót.
- **Tim to (Cardiomegaly).** B2 tăng 2,46 điểm AP@50 và 1,25 điểm AP@50–95 trên 340 ảnh có 404 khung. B1 cũng tăng ở cả hai thước đo, với mức tăng nhỏ hơn.
- **Tràn khí màng phổi (Pneumothorax).** B1 tăng 2,45 điểm AP@50–95 nhưng giảm 1,27 điểm AP@50. Chỉ có 14 ảnh và 23 khung, nên kết quả có thể nhạy với một vài trường hợp.

## 4. Diễn biến huấn luyện

Bảng sau dùng **tập validation**, tách biệt với kết quả test ở trên. Các cột epoch thể hiện mAP@50 (%).

| Mã | Epoch 10 | Epoch 20 | Epoch 30 | Epoch 40 | Epoch 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 26,61 | 30,93 | 33,94 | 36,12 | 38,46 |
| B1 | 23,58 | 30,39 | 30,91 | 35,20 | 35,49 |
| B2 | 24,03 | 28,74 | 31,70 | 34,18 | 36,69 |

| Mã | mAP@50 cao nhất (%) | mAP@50–95 cao nhất (%) | Thời gian train (phút) |
| --- | ---: | ---: | ---: |
| A | 38,58 (epoch 48) | 19,42 (epoch 48) | 55,17 |
| B1 | 35,89 (epoch 45) | 18,03 (epoch 48) | 55,05 |
| B2 | 36,69 (epoch 50) | 18,15 (epoch 50) | 55,07 |

Cả ba lượt vẫn tăng mAP@50 trung bình trong 10 epoch cuối so với 10 epoch trước đó. Loss định vị trên validation thấp nhất tại epoch 31 với A và B1, epoch 35 với B2, sau đó gần như đi ngang trong khi loss huấn luyện tiếp tục giảm. Có dấu hiệu lợi ích giảm dần về định vị, nhưng chưa thấy mAP validation suy giảm kéo dài. B2 đạt đỉnh ở epoch cuối. Có thể thử tăng số epoch với cùng quy tắc dừng sớm cho ba cấu hình.

Ba lượt train mất tổng cộng khoảng 165 phút. Toàn bộ quá trình từ lúc bắt đầu A đến khi xuất bảng so sánh mất **2 giờ 53 phút 21 giây**, bao gồm tạo ảnh xóa xương và đánh giá, chưa tính thời gian cài đặt và tải dữ liệu.

## 5. Giới hạn và hướng kiểm chứng

1. **Độ ổn định.** Mỗi cấu hình mới chạy một seed. Chưa thể kết luận các chênh lệch dưới một điểm mAP có ý nghĩa thống kê. Nên lặp lại với các seed huấn luyện 123 và 456, giữ nguyên danh sách ảnh và báo cáo trung bình cùng độ lệch chuẩn.
2. **Phân bố tập test.** Việc giảm ảnh bình thường trong cả ba tập có thể làm thay đổi số dự đoán dương tính giả và AP. Có thể đánh giá lại các checkpoint hiện có trên toàn bộ 2.250 ảnh test nội bộ bằng cách bổ sung đúng 1.263 ảnh đã loại khỏi phần test. Không đưa ảnh train hoặc validation vào tập này. Giữ riêng 3.000 ảnh test chính thức cho bước xác nhận cuối.
3. **Độ phân giải và chất lượng ảnh.** B1 và B2 khác cả kiến trúc lẫn độ phân giải xử lý. Chưa thể quy mức thay đổi AP cho riêng việc loại bỏ bóng xương. Nên xem song song ảnh gốc, ảnh đã xử lý và khung dự đoán, ưu tiên các trường hợp đông đặc phổi và tràn dịch màng phổi.
4. **Phân tích theo lớp.** Các lớp nổi bật được chọn sau khi xem kết quả. Cần xác nhận trên dữ liệu độc lập và lưu dự đoán từng ảnh để tính khoảng tin cậy 95% cho chênh lệch AP bằng bootstrap ghép cặp theo ảnh. Các bảng tổng hợp hiện tại chưa đủ để tính khoảng tin cậy này.
5. **Thí nghiệm mở rộng.** Sau khi xác nhận kết quả nền, có thể thử Qure.ai và đầu vào kết hợp ảnh gốc với ảnh xóa xương. Đây là các đề xuất chưa được đánh giá trong lượt chạy này.

## 6. Nguồn số liệu

Các đường dẫn dưới đây tính từ thư mục sao lưu `SE374_results/`.

| Tệp | Nội dung đối chiếu |
| --- | --- |
| `results/detection/{A_original,B1_rajaraman,B2_hmchuong}.csv` | Precision, recall và AP trên tập test |
| `results/detection/compare_AP50.csv`, `results/detection/compare_AP50_95.csv` | Chênh lệch theo lớp và toàn bộ tập test |
| `results/detection/val_plots/<tên lượt>/BoxF1_curve.svg` | F1 tối đa và ngưỡng tin cậy khi đánh giá trên test |
| `runs/vindr/<tên lượt>/results.csv` | Chỉ số validation, loss và thời gian từng epoch |
| `runs/vindr/<tên lượt>/args.yaml`, `run_info.json` | Cấu hình, seed và môi trường chạy |
| `data/vindr_splits.csv`, `training.log`, `train_all.sh` | Cách chia tập, số ảnh và khung, thứ tự thí nghiệm và thời gian chạy |

Mã nguồn liên quan gồm [chuẩn bị dữ liệu](src/detection/prepare_vindr.py), [xóa xương](src/bone_suppression/infer.py), [chạy thí nghiệm](scripts/run_experiment.py), [đánh giá YOLO](src/detection/evaluate_yolo.py) và [so sánh các mô hình](src/detection/compare.py).
