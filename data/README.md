# Dataset panorama — CSC14120

Dataset dùng chung để kiểm tra chất lượng và so sánh hiệu năng V0, V1 và các phiên bản tối ưu. Nguồn là ảnh tự thu thập do thành viên phụ trách dataset cung cấp. Tên tác giả và MSSV **chưa được cung cấp**; cần bổ sung vào `config.json` trước khi nộp chính thức. Việc đăng ký site và xác nhận không trùng nhóm khác **chưa có bằng chứng trong tài liệu hiện có**.

## Thành phần

- 8 cặp tại 8 vị trí được đặt tên trong metadata: 5 standard, 3 challenging.
- 16 raw giữ nguyên byte ảnh nguồn, 48 processed, 24 dòng `metadata.csv`.
- `config.json`: danh sách nguồn, fingerprint gốc, crop, phương pháp và tham số xử lý.
- `checksums.sha256`: SHA-256 của toàn bộ raw, processed, metadata, cấu hình và bằng chứng kiểm tra trong `reports/`.
- `reports/quality_report.json`: EXIF, môi trường tạo ảnh, đo overlap, lý do loại và trạng thái kiểm tra trực quan.
- `reports/contact_sheet.jpg`: ảnh xem nhanh sau crop; mỗi hàng là left rồi right.
- `reports/*_matches.jpg`: matching, ảnh phải trước rồi ảnh trái sau, có nhãn rõ.
- `reports/*_overlap.jpg`: vùng chung ứng viên trên hai ảnh và checkerboard căn chỉnh. Đây là ảnh chẩn đoán hình học; không phải panorama của V0.

```text
data/
├── raw/{standard,challenging}/site_XX/pair_01/
├── processed/{small,medium,large}/{standard,challenging}/
├── reports/
├── config.json
├── metadata.csv
├── metadata.md
├── checksums.sha256
└── README.md
```

Các thư mục `standard/` và `challenge/` tại workspace ban đầu là nguồn được cung cấp, vẫn giữ nguyên. Gói ZIP và repository dùng bản `raw/` chuẩn hóa; công cụ tái tạo chạy được chỉ với `raw/`, không đòi hỏi bản nguồn trùng lặp.

## Các site và phân loại

| Site | Địa điểm do người chụp cung cấp | Category | Nguy cơ dự kiến |
|---|---|---|---|
| 01 | Cột cờ | challenging | Người chụp ghi ít overlap; cần đối chiếu với số đo. Cờ có thể chuyển động. |
| 02 | Ngoài đường | challenging | Người và phương tiện chuyển động. |
| 03 | Nhà thi đấu | standard | Cửa sổ sáng, khán đài và lan can lặp. |
| 04 | Ngoài sân | standard | Tiền cảnh cây và hậu cảnh nhà khác độ sâu. |
| 05 | Hành lang phòng học | challenging | Cột, cửa và gạch lặp; nguy cơ match sai và parallax. |
| 06 | Sân trường | standard | Lưới tiền cảnh, nhà hậu cảnh; bóng râm/nắng. |
| 07 | Sân bóng rổ | standard | Ngược sáng; tán lá và cỏ. |
| 08 | Sân pickleball | standard | Ảnh dọc, flare; bản large cần phóng lớn. |

Phân loại giữ theo thư mục nguồn. `failure_reason` là giả thuyết phục vụ phân tích, chưa phải kết luận pipeline stitching thất bại. `metadata.md` giữ nguyên ghi chú ban đầu, kể cả trường hợp ước lượng tự động khác với ghi chú đó.

## Crop, resize và tên file

- Đọc EXIF orientation hợp lệ, chuyển RGB. Hai ảnh site 08 có EXIF orientation `0` không hợp lệ, nhưng pixel đang đúng chiều dọc theo kiểm tra trực quan; giữ nguyên chiều này.
- Site 01–07: crop giữa `(0,384,4096,2688)`, thu được `4096×2304`.
- Site 08: crop giữa `(0,1184,3072,2912)`, thu được `3072×1728`.
- Tọa độ crop là `(left,top,right,bottom)`, cạnh phải/dưới không lấy vào, theo quy ước Pillow. Hai ảnh cùng cặp dùng cùng tọa độ.
- Từ cùng crop RGB, resize **độc lập** bằng Lanczos tới small `1280×720`, medium `1920×1080`, large `3840×2160`.
- Site 08 large phóng `1.25×`; việc này tăng số pixel, không tạo thêm chi tiết thật. Cờ `upscaled=true` ghi rõ trong metadata.
- JPEG quality 95, subsampling 0 (4:4:4), không progressive/optimize, không giữ EXIF orientation.
- `_1.jpg` ánh xạ left, `_2.jpg` ánh xạ right theo quan sát bố cục cảnh. Ví dụ: `processed/medium/standard/site_03_pair_01_left_1920x1080.jpg`.

Ảnh benchmark chỉ qua các phép chuẩn hóa trên. Không chỉnh sáng, xóa vật thể, làm nét hoặc sửa vùng overlap. Bản small/medium/large của mọi version phải dùng cùng tập file và checksum.

## Metadata và overlap

`metadata.csv` mã hóa UTF-8, một dòng cho mỗi cặp × resolution. Chín trường bắt buộc theo task: `pair_id`, `category`, `site`, `left_image`, `right_image`, `resolution`, `overlap_note`, `capture_note`, `failure_reason`. Các trường bổ sung ghi nguồn/raw, thời gian, crop, scale, upscaled, trạng thái và phần trăm overlap.

Đường dẫn `left_image`, `right_image`, `raw_left`, `raw_right` tương đối với **thư mục data**, không phải thư mục notebook. `source_left/right` là tham chiếu lịch sử tới bản ảnh được cung cấp; trong ZIP và repo chúng có thể không tồn tại vì đã có bản raw nguyên byte tương ứng.

Thời gian lấy từ `DateTimeOriginal` của camera, giữ dưới dạng thời gian địa phương **không gán múi giờ** vì EXIF không ghi offset. Nhận xét ánh sáng là **quan sát trực quan**, được ghi rõ trong `capture_note`. Việc người chụp đứng yên hay di chuyển không thể xác nhận chỉ từ ảnh tĩnh.

Overlap đo trên ảnh small **sau crop** bằng SIFT, BF/L2 matching hai chiều với ratio test `0.75`, rồi RANSAC homography (ảnh phải → ảnh trái). Cấu hình: tối đa 8.000 keypoint, ngưỡng RANSAC 3 px, confidence 0.995, tối đa 5.000 vòng, seed 0, OpenCV một luồng.

Tỷ lệ diện tích vùng chung được tính riêng trong hệ tọa độ mỗi ảnh: giao giữa khung ảnh đó và khung ảnh kia đã chiếu vào, chia cho diện tích ảnh đó. Hai tỷ lệ có thể khác do phối cảnh; chúng không phải inlier ratio và không phải phép đo vật lý có ground truth. Kết quả dùng chung ba resolution vì cùng khung crop. Mức overlap 30–50% trong đề là hướng dẫn thu thập; công cụ giữ kết quả đo thực tế, không sửa ảnh để ép đạt khoảng này.

Điều kiện nhận: ít nhất 20 inlier, inlier ratio ≥0.35, sai số chiếu thuận/ngược trung vị ≤3 px, convex hull inlier phủ ≥5% mỗi ảnh, homography hữu hạn, không suy biến, không phản chiếu hoặc cắt đường chân trời phối cảnh. Kiểm tra thêm matches, vùng giao và checkerboard bằng mắt. Nếu không tin cậy, phần trăm trong CSV để trống và `overlap_note` giải thích; số liệu ứng viên vẫn lưu trong báo cáo để truy vết. Kiểm tra trực quan do Codex hỗ trợ và được ghi đúng là AI, không thay cho đánh giá stitching của nhóm.

## Tái tạo và kiểm tra

Yêu cầu Python **3.12 trở lên**; bản bàn giao được tạo và kiểm thử trên Python 3.13. Chạy từ thư mục gốc repository/gói ZIP:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dataset.txt
python scripts/dataset.py validate --root data
python scripts/dataset.py prepare --root data
python scripts/dataset.py validate --root data --report reports/dataset_validation.json
python -m unittest discover -s tests -p 'test_dataset.py' -v
python scripts/dataset.py package --root data --output dist/panorama_dataset.zip
```

Nên chạy `validate` trước khi `prepare` để phát hiện dữ liệu benchmark đã bị thay đổi. `prepare` xác minh fingerprint raw và tái tạo processed/metadata/bằng chứng, sau đó cập nhật manifest checksum. Không dùng `prepare` để hợp thức hóa một bộ ảnh đã được chỉnh sửa.

`validate` chỉ đọc; báo cáo tùy chọn nằm ngoài `data/` để không làm thay đổi manifest đã đóng băng. Kiểm tra gồm tính toàn vẹn raw, đủ cặp/resolution, decode bằng Pillow và OpenCV, RGB, kích thước, orientation, đường dẫn và checksum. Cảnh challenging hoặc overlap không đáng tin cậy là trường hợp hợp lệ của dataset, được đưa vào warnings có giải thích.

Phiên bản thư viện được khóa trong `requirements-dataset.txt`; môi trường tạo ảnh thực tế được ghi trong quality report. Checksum JPEG tái lập trong cùng môi trường; khác Pillow/libjpeg hoặc nền tảng có thể tạo byte khác dù kích thước và nội dung tương đương. ZIP đi kèm ảnh đã đóng băng để benchmark thống nhất.

## Notebook và tích hợp benchmark

Mở `notebooks/dataset.ipynb`, chạy Run all. Notebook tự tìm gốc repository; trên Colab có thể tải lên ZIP bàn giao khi chưa có checkout. Notebook sử dụng cùng validator và hiện thống kê, bảng overlap, ảnh xem nhanh và bằng chứng.

```python
import csv
from pathlib import Path

data_root = Path('data')
with (data_root / 'metadata.csv').open(encoding='utf-8', newline='') as file:
    pairs = list(csv.DictReader(file))
for pair in pairs:
    left = data_root / pair['left_image']
    right = data_root / pair['right_image']
    # ./stitch <left> <right> <output> --version <0|1|...> --runs 5
```

Benchmark standard dùng đủ các cặp standard ở từng resolution; challenging được chạy và báo cáo riêng cho failure analysis. Nhóm tự lấy panorama và timing từ chương trình được nộp. Các phép xử lý bằng Python/OpenCV ở đây là chuẩn bị và kiểm tra dataset, không phải mã V0/CUDA hay kết quả hiệu năng của nhóm. Cặp synthetic dùng trong unit test chỉ kiểm tra công cụ đo overlap, không thay cho synthetic pair/ground truth của starter notebook.

## Tham khảo và AI

- `CSC14120_2026_Final Project.pdf`, phần Dataset và yêu cầu benchmark; `CSC14120_2026_Final Project_MidTerm.pdf`, phần Dataset/tái lập; `task.md` do nhóm cung cấp.
- [OpenCV: Feature Matching + Homography](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html): ý tưởng SIFT, ratio test và RANSAC. Mã công cụ được viết riêng cho task, không chép nguyên tutorial.
- [Pillow: Image.resize](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.resize) và [ImageOps.exif_transpose](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose).
- Khai báo AI: OpenAI Codex hỗ trợ viết công cụ, tạo metadata từ ghi chú/EXIF, ước lượng overlap, kiểm tra trực quan có ghi nhãn AI, kiểm thử và soạn tài liệu. Ảnh nguồn do thành viên cung cấp. Nhóm cần hiểu và có thể giải thích/sửa mã khi bảo vệ.
