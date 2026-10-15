#!/usr/bin/env python3
"""Authors: dataset contributor (name/student ID not supplied), assisted by Codex.

Original notebook authoring/execution helper. Uses nbformat/nbclient public APIs.
The notebook calls scripts.dataset rather than keeping a second processing pipeline.
"""
import argparse
import json
import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

PROJECT = Path(__file__).resolve().parents[1]


def build():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    }
    nb.cells = [
        md('''# Dataset panorama — kiểm tra và bàn giao

Notebook dành cho phần dataset của đồ án CSC14120. Các thống kê bên dưới được tính trực tiếp từ dữ liệu và báo cáo đã lưu. Chạy **Run all** từ checkout repository hoặc tải lên ZIP bàn giao khi được Colab yêu cầu.

Nguồn bàn giao: [dataset trên repository của nhóm](https://github.com/Taylor3691/parallel-programing/tree/main/data). Repository hiện là private; người chấm cần có quyền hoặc được cung cấp liên kết ZIP truy cập được.

**Tác giả dataset:** chưa cung cấp họ tên/MSSV. **Hỗ trợ AI:** OpenAI Codex viết công cụ, hỗ trợ metadata/overlap, kiểm tra trực quan, kiểm thử và tài liệu. Nhóm cần hiểu và giải thích được mã.

Ảnh chẩn đoán OpenCV được gắn nhãn rõ. Panorama, timing và failure thực tế của báo cáo môn học lấy từ chương trình stitching của nhóm.'''),
        code('''# Authors: dataset contributor (name/student ID not supplied), assisted by Codex.
from pathlib import Path
import importlib.metadata
import json
import subprocess
import sys
import zipfile

def find_project():
    for candidate in [Path.cwd(), *Path.cwd().parents, Path.cwd() / 'parallel-programing', Path.cwd() / 'panorama_dataset']:
        if (candidate / 'scripts/dataset.py').is_file() and (candidate / 'data/config.json').is_file():
            return candidate
    return None

ROOT = find_project()
if ROOT is None:
    try:
        from google.colab import files
    except ImportError as exc:
        raise FileNotFoundError('Giải nén ZIP bàn giao rồi mở notebook trong thư mục notebooks/.') from exc
    print('Tải lên ZIP bàn giao panorama_dataset.zip (gồm data/, scripts/ và requirements).')
    uploaded = files.upload()
    zip_names = [name for name in uploaded if zipfile.is_zipfile(name)]
    del uploaded
    if len(zip_names) != 1:
        raise ValueError('Cần đúng một ZIP bàn giao.')
    destination = (Path.cwd() / 'panorama_dataset').resolve()
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_names[0]) as archive:
        for member in archive.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination):
                raise ValueError('ZIP chứa đường dẫn không hợp lệ.')
        archive.extractall(destination)
    ROOT = destination
    if not (ROOT / 'scripts/dataset.py').is_file():
        raise FileNotFoundError('ZIP không có cấu trúc bàn giao dự kiến.')

# Install only image-processing runtime pins in a running Colab kernel.
# Notebook tooling is already provided by Colab; local full setup uses the lock file.
runtime_names = {'pillow', 'numpy', 'opencv-python-headless'}
pins = {}
for line in (ROOT / 'requirements-dataset.txt').read_text().splitlines():
    if '==' in line and not line.startswith('#'):
        name, version = line.split('==', 1)
        if name.lower() in runtime_names:
            pins[name] = version
if set(pins) != runtime_names:
    raise ValueError('Thiếu runtime dependency pins trong requirements.')
needs_install = False
for name, version in pins.items():
    try:
        needs_install |= importlib.metadata.version(name) != version
    except importlib.metadata.PackageNotFoundError:
        needs_install = True
if needs_install:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet',
                           *[f'{name}=={version}' for name, version in pins.items()]])
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data'
print('Dataset và công cụ đã sẵn sàng.')
print(json.dumps({name: importlib.metadata.version(name) for name in pins}, indent=2))'''),
        md('''## Kiểm tra tính toàn vẹn

Validator dùng chung với CLI: kiểm tra raw, metadata, RGB, kích thước, đủ các cặp/resolution và SHA-256. Thao tác này chỉ đọc ảnh và manifest. Cảnh khó vẫn là đầu vào hợp lệ; overlap không đủ tin cậy sẽ được thông báo rõ.'''),
        code('''from scripts.dataset import validate, load_config
validation = validate(DATA)
print(json.dumps(validation, ensure_ascii=False, indent=2))
assert validation['ok'], validation['errors']
config = load_config(DATA)
quality = json.loads((DATA / 'reports/quality_report.json').read_text(encoding='utf-8'))
print('Thống kê được sinh từ lần prepare:')
print(json.dumps(quality['summary'], ensure_ascii=False, indent=2))
print('Môi trường đã dùng để tạo ảnh đóng băng:')
print(json.dumps(quality['environment'], ensure_ascii=False, indent=2))'''),
        md('''## Danh sách đầu vào

Các đường dẫn tương đối với thư mục dataset. Thời gian là giờ camera trong EXIF, chưa xác định múi giờ. Cờ `upscaled` giúp nhận biết bản được phóng từ crop nhỏ hơn kích thước đích.'''),
        code('''import csv
from collections import Counter
from html import escape
from IPython.display import display, HTML, Image as DisplayImage

with (DATA / 'metadata.csv').open(encoding='utf-8', newline='') as file:
    rows = list(csv.DictReader(file))

def show_table(records, columns):
    head = ''.join(f'<th>{escape(column)}</th>' for column in columns)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(row.get(column, "")))}</td>' for column in columns) + '</tr>'
                   for row in records)
    display(HTML(f'<div style="overflow:auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'))

print('Số dòng metadata theo category và resolution:')
print(json.dumps({f'{category}/{resolution}': count
                  for (category, resolution), count in sorted(Counter((r['category'], r['resolution']) for r in rows).items())},
                 ensure_ascii=False, indent=2))
show_table(rows, ['pair_id', 'category', 'site', 'resolution', 'capture_time_left', 'capture_time_right', 'upscaled'])'''),
        md('''## Overlap và điều kiện chụp

Phần trăm mô tả **diện tích vùng chung trong hệ tọa độ mỗi ảnh sau crop**. Số đo được tính trên ảnh small và dùng chung cho các resolution có cùng crop. Ô trống nghĩa là phép đo chưa đủ tin cậy. `failure_reason` là nguy cơ dự kiến từ ghi chú và cảnh chụp, cần đối chiếu với kết quả stitching thực tế.'''),
        code('''one_per_pair = [row for row in rows if row['size'] == 'small']
show_table(one_per_pair, ['pair_id', 'site', 'overlap_status', 'overlap_left_percent', 'overlap_right_percent',
                          'overlap_note', 'capture_note', 'failure_reason', 'visual_review_status'])
print('Tham số đo overlap:')
print(json.dumps(quality['parameters'], ensure_ascii=False, indent=2))'''),
        md('''## Contact sheet

Mỗi hàng là một cặp ảnh processed: trái ở bên trái, phải ở bên phải. Contact sheet phục vụ kiểm tra cảnh và crop; benchmark đọc trực tiếp các file được ghi trong metadata.'''),
        code('''from io import BytesIO
from PIL import Image as PILImage

def display_evidence(path, max_width=1600):
    # Embed compact diagnostic previews; frozen benchmark images are never rewritten.
    with PILImage.open(path) as original:
        preview = original.convert('RGB')
        if preview.width > max_width:
            preview.thumbnail((max_width, preview.height), PILImage.Resampling.LANCZOS)
        buffer = BytesIO()
        preview.save(buffer, format='JPEG', quality=85, subsampling=0)
    display(DisplayImage(data=buffer.getvalue(), format='jpeg'))

display_evidence(DATA / 'reports/contact_sheet.jpg')'''),
        md('''## Bằng chứng matching và kiểm tra căn chỉnh

Mỗi cặp có ảnh matching và ảnh vùng chung/checkerboard. Matching hiển thị ảnh phải trước ảnh trái để phù hợp chiều homography; nhãn ảnh ghi rõ quy ước. Vùng tô xanh là ứng viên hình học, cần đọc cùng trạng thái độ tin cậy. Checkerboard giúp nhìn các đường/cấu trúc bị lệch. Các ảnh này là chẩn đoán dataset, không phải panorama từ V0.'''),
        code('''for pair in quality['pairs']:
    print(pair['pair_id'], '|', pair['site'], '|', pair['published_overlap_status'])
    print('matches:', pair['matches'], '| inliers:', pair['inliers'], '| ratio:', pair['inlier_ratio'],
          '| median error (px):', pair['median_reprojection_error_px'])
    print('AI visual review:', pair['visual_review']['status'], '|', pair['visual_review']['note'])
    if pair['rejection_reasons']:
        print('Lý do chưa tin cậy:', '; '.join(pair['rejection_reasons']))
    display_evidence(DATA / pair['evidence']['matches'])
    display_evidence(DATA / pair['evidence']['overlap_and_alignment'])'''),
        md('''## Giao diện bàn giao cho chương trình stitching

Chọn các dòng `standard` cho benchmark chính và chạy `challenging` riêng để phân tích. Các lệnh dưới đây là ví dụ được tạo từ metadata; chạy chúng sau khi nhóm có executable. Chạy validator trước mỗi đợt benchmark, và dùng cùng tập ảnh/checksum cho mọi version.'''),
        code('''import shlex

def stitch_commands(version=0, runs=5, category='standard'):
    commands = []
    for row in rows:
        if row['category'] != category:
            continue
        output = f"output/v{version}/{row['pair_id']}_{row['resolution']}.jpg"
        arguments = ['./stitch', str(Path('data') / row['left_image']), str(Path('data') / row['right_image']),
                     output, '--version', str(version), '--runs', str(runs)]
        commands.append(shlex.join(arguments))
    return commands

for category in ('standard', 'challenging'):
    commands = stitch_commands(category=category)
    print(f'{category}: {len(commands)} cặp × resolution')
    print('\\n'.join(commands[:3]))'''),
        md('''## Thông tin nhóm cần bổ sung và tham khảo

Các trạng thái chưa có bằng chứng được in trực tiếp từ cấu hình bên dưới. Nhóm bổ sung tác giả/MSSV và đăng ký site trước khi nộp; sau khi sửa cấu hình, chạy lại prepare, validate và notebook để cập nhật manifest và output.

- Yêu cầu môn học: hai PDF Final Project và MidTerm cùng `task.md` của nhóm.
- [OpenCV: Feature Matching + Homography](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html).
- [Pillow: Image.resize](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.resize) và [ImageOps.exif_transpose](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose).
- Chi tiết nguồn, phép xử lý, checksum và khai báo AI: `data/README.md`.

Repo của nhóm là private. Khi nộp, nhóm gắn liên kết ZIP mà người chấm truy cập được vào notebook báo cáo môn học.'''),
        code("print(json.dumps({'authors': config['authors'], 'collection': config['collection']}, ensure_ascii=False, indent=2))"),
    ]
    # Stable cell identifiers make regeneration reviewable.
    for index, cell in enumerate(nb.cells):
        cell.id = f'dataset-{index:02d}'
        if cell.cell_type == 'code':
            compile(cell.source, f'<dataset-cell-{index}>', 'exec')
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    nb = build()
    if args.execute:
        os.environ.setdefault('IPYTHONDIR', '/tmp/panorama-ipython')
        os.environ.setdefault('JUPYTER_RUNTIME_DIR', '/tmp/panorama-jupyter')
        nb = NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': str(PROJECT)}}).execute()
    output = PROJECT / 'notebooks/dataset.ipynb'
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, output)
    print(f'Saved notebook: {output.name}; executed={args.execute}; cells={len(nb.cells)}')


if __name__ == '__main__':
    main()
