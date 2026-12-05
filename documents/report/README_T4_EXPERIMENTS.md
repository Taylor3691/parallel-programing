# Hướng dẫn Chạy Thực nghiệm Chuẩn hóa trên Google Colab Tesla T4 (`V1`, `V2`, `V3`)

Tài liệu này hướng dẫn cách thực thi bộ 3 notebook thực nghiệm chuẩn hóa (**V1**, **V2**, **V3**) trên **Google Colab NVIDIA Tesla T4 (`sm_75`)** chỉ với **1 lần Run All duy nhất**.

---

## 1. Cấu trúc File Thực nghiệm Mới

| Thành phần | Đường dẫn | Vai trò |
| :--- | :--- | :--- |
| **Báo cáo tổng hợp Final** | [`Group03_Final_Report.ipynb`](../../Group03_Final_Report.ipynb) | Báo cáo cuối kỳ đúng chuẩn 10 mục `Final.pdf` Mục 5.2, chạy một lúc `V0→V1→V2→V3` trên cùng 1 GPU |
| **Module dùng chung** | [`src/utils/t4_experiment_utils.py`](../../src/utils/t4_experiment_utils.py) | Chứa toàn bộ logic build, test, benchmark (có cache), kiểm chứng GT/bit-exact, bảng 6-stage/20-substeps/PCIe, `nsys`, biểu đồ & gallery |
| **Module Final Report** | [`src/utils/final_report_utils.py`](../../src/utils/final_report_utils.py) | Module chuyên biệt cho `Group03_Final_Report.ipynb` (hỗ trợ cả chạy độc lập lẫn dùng lại cache từ `run_all_t4_experiments.py`) |
| **Script Run All (CLI)** | [`tools/run_all_t4_experiments.py`](../../tools/run_all_t4_experiments.py) | Chạy trọn gói V0→V3 đúng 1 lần, chạy `nsys`, execute `Group03_Final_Report.ipynb` + 3 notebook thành phần và đóng gói `.tar.gz` |
| **Notebook Run All (Colab)** | [`notebooks/Run_All_T4_Experiments.ipynb`](../../notebooks/Run_All_T4_Experiments.ipynb) | Notebook 4 cell dùng để bấm **`Runtime → Run all`** đúng 1 lần trên Colab T4 |
| **Notebook V1 chuẩn hóa** | [`documents/report/V1_T4_experiment.ipynb`](V1_T4_experiment.ipynb) | Thực nghiệm V1 vs V0 theo Template 10 mục |
| **Notebook V2 chuẩn hóa** | [`documents/report/V2_T4_experiment.ipynb`](V2_T4_experiment.ipynb) | Thực nghiệm V2 vs V1 (& V0) theo Template 10 mục |
| **Notebook V3 chuẩn hóa** | [`documents/report/V3_T4_experiment.ipynb`](V3_T4_experiment.ipynb) | Thực nghiệm V3 vs V2 (& V0, V1) theo Template 10 mục |

> **Lưu ý:** Hai file báo cáo cũ [`V1_T4_report.ipynb`](V1_T4_report.ipynb) và [`v2_t4_report.ipynb`](v2_t4_report.ipynb) được giữ nguyên vẹn, không bị ghi đè.

---

## 2. Chuẩn bị trước khi chạy trên Colab

1. Đảm bảo toàn bộ code mới (bao gồm `src/utils/t4_experiment_utils.py`, `tools/run_all_t4_experiments.py`, `notebooks/Run_All_T4_Experiments.ipynb`, và `documents/report/V{1,2,3}_T4_experiment.ipynb`) đã được **commit & push lên nhánh `main`** của GitHub.
2. Trên Google Colab, chọn **`Runtime → Change runtime type → T4 GPU`**.

---

## 3. Các Cách Chạy

### Cách 1: Chạy "Run All" đúng 1 lần trên Colab UI *(Khuyến nghị)*
1. Mở [`notebooks/Run_All_T4_Experiments.ipynb`](../../notebooks/Run_All_T4_Experiments.ipynb) trên Google Colab (qua GitHub URL hoặc upload trực tiếp).
2. Bấm **`Runtime → Run all`**.
3. Quá trình tự động thực hiện (~10–14 phút trên Tesla T4):
   - Clone nhánh `main`, kiểm tra SHA-256 `datasets/`, build Release (`sm_75`).
   - Chạy bộ test mặc định nhanh (`test_cuda_foundation`, `test_benchmark`, `test_v2_pipeline`, `test_v3_pipeline`).
   - Benchmark `V0`, `V1`, `V2`, `V3` (`--runs 5` trên đủ 24 cặp) **1 lần duy nhất** vào `output/t4_experiments/raw/`.
   - Chạy `nsys profile` 4K cho `V1`, `V2`, `V3`.
   - Tự động chạy & lưu toàn bộ output + biểu đồ vào `Group03_Final_Report.ipynb`, `V1_T4_experiment.ipynb`, `V2_T4_experiment.ipynb`, `V3_T4_experiment.ipynb`.
   - Đóng gói và tự động tải về file **`output/t4_all_experiments_bundle.tar.gz`**.
4. Giải nén `t4_all_experiments_bundle.tar.gz` trên máy local để lấy cả 3 file `.ipynb` đã có full output cùng CSV/ảnh/profiling.

### Cách 2: Chạy 1 lệnh CLI trong Terminal Colab
```bash
git clone --depth 1 -b main https://github.com/Taylor3691/parallel-programing.git /content/parallel-programing
cd /content/parallel-programing
python3 tools/run_all_t4_experiments.py --runs 5
```

Các tùy chọn CLI hữu ích:
- `--full-v1-stage-tests`: Chạy thêm `test_v1_stage1..6` (mất thêm ~5–6 phút).
- `--full-v3-stage-tests`: Chạy thêm `test_v3_stage{1,3,4,6}`.
- `--final-only` / `--skip-final-report`: Chỉ execute `Group03_Final_Report.ipynb`, hoặc bỏ qua nó nếu chỉ muốn chạy 3 notebook lẻ.
- `--reuse-cache`: Tái sử dụng kết quả benchmark đã có trong `output/t4_experiments/raw/` nếu bị ngắt giữa chừng.
- `--skip-v0` / `--skip-nsys` / `--no-challenging`: Bỏ qua bước tương ứng khi cần chạy nhanh để debug.

### Cách 3: Chạy độc lập từng Notebook (`V1`, `V2`, `V3`)
Mở trực tiếp bất kỳ file nào trong 3 file:
- `documents/report/V1_T4_experiment.ipynb`
- `documents/report/V2_T4_experiment.ipynb`
- `documents/report/V3_T4_experiment.ipynb`

và bấm **`Runtime → Run all`**. Mỗi notebook đều tự bootstrap, tự build và tự chạy benchmark cần thiết.

---

## 4. Xử lý sự cố thường gặp
- **Không thấy GPU T4:** Kiểm tra `Runtime → Change runtime type → Hardware accelerator: T4 GPU`.
- **Colab không có `nsys`:** Script và notebook tự động in `[SKIP] nsys không được cài đặt` và vẫn tiếp tục hoàn thành bình thường không bị lỗi.
- **Đổi nhanh chế độ chạy khi dùng notebook lẻ:** Biến môi trường `T4_EXP_REUSE_CACHE=1` bật chế độ dùng lại cache `output/t4_experiments/raw/` nếu đã chạy trước đó trong cùng phiên Colab.
