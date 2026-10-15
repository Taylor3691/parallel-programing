# Bàn giao dataset panorama

Xem [hướng dẫn đầy đủ](data/README.md), [metadata](data/metadata.csv), [notebook đã lưu output](notebooks/dataset.ipynb) và [báo cáo kiểm tra](reports/dataset_validation.json).

Yêu cầu Python 3.12 trở lên. [Dataset trong repository của nhóm](https://github.com/Taylor3691/parallel-programing/tree/main/data).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dataset.txt
python scripts/dataset.py validate --root data
```

Để tái tạo từ raw, chạy `python scripts/dataset.py prepare --root data`. Để kiểm thử công cụ, chạy `python -m unittest discover -s tests -p 'test_dataset.py' -v`. Để đóng gói sau khi notebook đã được chạy và lưu, chạy `python scripts/dataset.py package --root data --output dist/panorama_dataset.zip`.

Gói ZIP có `data/`, công cụ, dependencies, tests, báo cáo và notebook. Không chứa bản ảnh nguồn trùng lặp trong `data/standard/` và `data/challenge/`, hoặc môi trường `.venv/`. Công cụ dùng raw đã xác minh để chạy lại khi các đường dẫn nguồn lịch sử không còn trong gói.

Repository của nhóm hiện là private. Liên kết GitHub chỉ đọc được với tài khoản có quyền; khi nộp môn học cần cung cấp ZIP qua kênh người chấm truy cập được và gắn liên kết đó vào notebook báo cáo. Việc mở quyền chia sẻ tài liệu nộp do nhóm quản lý.

Thông tin cần nhóm bổ sung trước khi nộp: họ tên/MSSV người phụ trách dataset và bằng chứng đăng ký site. Các kết quả panorama, timing và failure thực tế được tạo từ pipeline stitching của nhóm.
