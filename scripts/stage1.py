#!/usr/bin/env python3
# Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
# Orchestrates the submitted C++ source; NumPy/OpenCV are independent references.
from __future__ import annotations
import argparse
import configparser
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ['src/1-preprocessing/V0-coverting-grayscale.cpp',
        'src/1-preprocessing/V0-bluring.cpp', 'src/1-preprocessing/stage1.cpp']
FLAGS = ['-std=c++17', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-ffp-contract=off',
         '-Isrc/include', '-Isrc/1-preprocessing']
TIMES = ['grayscale_ms', 'kernel_ms', 'blur_ms', 'total_ms']
SAMPLES = ['site_03_pair_01_left_1280x720', 'site_05_pair_01_left_1280x720']


def call(args, **kwargs):
    return subprocess.run([str(a) for a in args], cwd=ROOT, check=True,
                          text=True, capture_output=True, **kwargs)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def build():
    (ROOT / 'build').mkdir(exist_ok=True)
    compiler = os.environ.get('CXX', 'g++')
    for suffix, sources in [('', ['src/1-preprocessing/stb_impl.cpp', 'src/1-preprocessing/stage1_cli.cpp']),
                            ('_tests', ['tests/test_stage1.cpp'])]:
        result = call([compiler, *FLAGS, *CORE, *sources, '-o', 'build/stage1' + suffix])
        if result.stderr:
            print(result.stderr, end='')
    dump(ROOT / 'build/stage1_build.json', {
        'compiler': call([compiler, '--version']).stdout.splitlines()[0],
        'flags': FLAGS, 'core_sources': CORE,
    })
    print('Built build/stage1 and build/stage1_tests from submitted C++17 source.')


def test():
    compiler = os.environ.get('CXX', 'g++')
    sanitized_flags = ['-std=c++17', '-O1', '-g', '-fno-omit-frame-pointer',
                       '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                       '-ffp-contract=off', '-Isrc/include', '-Isrc/1-preprocessing']
    # Non-PIE avoids ASan shadow mapping collisions on restricted Linux hosts.
    if sys.platform.startswith('linux'):
        sanitized_flags += ['-fno-pie', '-no-pie']
    compile_result = call([compiler, *sanitized_flags, *CORE, 'tests/test_stage1.cpp',
                          '-o', 'build/stage1_tests_sanitized'])
    logs = [compile_result.stderr, 'Release C++ tests:\n', call(['build/stage1_tests']).stdout]
    environment = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
                       UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    logs += ['ASan + UBSan C++ tests:\n', call(['build/stage1_tests_sanitized'], env=environment).stdout]
    logs += ['Python reference / CLI tests:\n']
    result = call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
                   '-p', 'test_stage1_runner.py', '-v'])
    logs += [result.stdout, result.stderr]
    text = ''.join(logs)
    dest = ROOT / 'reports/stage1/tests.txt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    print(text)


def config_values(config):
    parser = configparser.ConfigParser()
    if not parser.read(config):
        raise FileNotFoundError(config)
    c = parser['preprocessing']
    return {'kernel_size': c.getint('kernel_size'), 'sigma': c.getfloat('sigma'),
            'border_mode': c['border_mode'], 'input_format': c['input_format'],
            'output_min': c.getint('output_min'), 'output_max': c.getint('output_max')}


def error(actual, reference):
    import numpy as np
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    return {'max_abs_error': int(np.abs(delta).max()), 'mae': float(np.abs(delta).mean()),
            'rmse': float(np.sqrt((delta * delta).mean()))}


def reference(rgb, grayscale, config):
    import cv2
    import numpy as np
    # rgb is always the C++ decoder's canonical RGB pixels, including BGR API tests.
    raw = (0.299 * rgb[:, :, 0].astype(np.float64) +
           0.587 * rgb[:, :, 1].astype(np.float64) +
           0.114 * rgb[:, :, 2].astype(np.float64))
    gray_numpy = np.clip(np.floor(raw + .5), 0, 255).astype(np.uint8)
    gray_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = {'reflect101': cv2.BORDER_REFLECT_101, 'replicate': cv2.BORDER_REPLICATE}[config['border_mode']]
    # Isolate blur from grayscale quantization differences. OpenCV filters float64,
    # then the same explicit half-up uint8 quantization is applied.
    blur_float = cv2.GaussianBlur(grayscale.astype(np.float64),
                                (config['kernel_size'],) * 2, config['sigma'],
                                sigmaY=config['sigma'], borderType=border)
    blur = np.clip(np.floor(blur_float + .5), 0, 255).astype(np.uint8)
    return gray_numpy, gray_cv, blur


def inspect_output(directory, image_id, config):
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(directory / (image_id + '_input.png')))
    gray = np.asarray(Image.open(directory / (image_id + '_grayscale.png')))
    blur = np.asarray(Image.open(directory / (image_id + '_blur.png')))
    meta = json.loads((directory / (image_id + '.json')).read_text())
    assert gray.shape == blur.shape == rgb.shape[:2] == (meta['height'], meta['width'])
    assert gray.dtype == blur.dtype == np.uint8
    assert meta['dtype'] == 'uint8' and meta['channels'] == 1 and meta['output_range'] == [0, 255]
    assert all(meta[k] == v for k, v in config.items() if k not in ('output_min', 'output_max'))
    assert all(np.isfinite(array).all() for array in (rgb, gray, blur))
    expected, cv_gray, cv_blur = reference(rgb, gray, config)
    checks = {'grayscale_numpy': error(gray, expected), 'grayscale_opencv': error(gray, cv_gray),
              'blur_opencv': error(blur, cv_blur)}
    assert all(m['max_abs_error'] <= 1 for m in checks.values()), (image_id, checks)
    for t in meta['timings']:
        assert all(np.isfinite(t[key]) and t[key] >= 0 for key in TIMES)
        assert abs(sum(t[key] for key in TIMES[:3]) - t['total_ms']) < 1e-5
    return rgb, gray, blur, cv_blur, meta, checks


def dataset_images(data):
    with (data / 'metadata.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for row in rows:
        for side in ('left', 'right'):
            rel = row[side + '_image']
            path = (data / rel).resolve()
            if not path.is_relative_to(data.resolve()):
                raise ValueError('Image path escapes data root')
            records.append((row, side, rel, path))
    if len(records) != 48 or len({r[2] for r in records}) != 48:
        raise ValueError('Expected exactly 48 unique processed inputs')
    return records


def run_dataset(config=ROOT / 'configs/stage1.ini', runs=5):
    import cv2
    import numpy as np
    from PIL import Image
    cv2.setNumThreads(1)
    config = Path(config).resolve()
    c = config_values(config)
    if runs < 5:
        raise ValueError('Dataset evidence requires at least five measured runs')
    data = ROOT / 'data'
    # Verify the repository's existing frozen manifest. Do not rewrite data/.
    manifest = {}
    for line in (data / 'checksums.sha256').read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        manifest[rel.lstrip('*')] = digest
    records = dataset_images(data)
    for _, _, rel, path in records:
        if sha(path) != manifest[rel]:
            raise ValueError('Dataset checksum mismatch: ' + rel)
    input_hashes = {rel: sha(path) for _, _, rel, path in records}
    validation, timings = [], []
    full = ROOT / 'output/stage1/full'
    samples = ROOT / 'output/stage1/samples'
    samples.mkdir(parents=True, exist_ok=True)
    for i, (row, side, rel, path) in enumerate(records, 1):
        out = full / row['size'] / row['category']
        call(['build/stage1', path, '--config', config, '--runs', str(runs),
              '--output-dir', out, '--dump-input'])
        rgb, gray, blur, ref_blur, meta, checks = inspect_output(out, path.stem, c)
        assert gray.shape == (int(row['height']), int(row['width']))
        assert len(meta['timings']) == runs and meta['warmup_runs'] == 1
        item = {'image_id': path.stem, 'input': rel, 'input_sha256': input_hashes[rel],
                'pair_id': row['pair_id'], 'side': side, 'category': row['category'],
                'size': row['size'], 'width': meta['width'], 'height': meta['height'],
                'dtype': meta['dtype'], 'grayscale_min': int(gray.min()), 'grayscale_max': int(gray.max()),
                'blur_min': int(blur.min()), 'blur_max': int(blur.max()), 'errors': checks,
                'outputs_sha256': {kind: sha(out / (path.stem + suffix)) for kind, suffix in
                                   [('grayscale', '_grayscale.png'), ('blur', '_blur.png')]}, 'ok': True}
        validation.append(item)
        for n, timing in enumerate(meta['timings'], 1):
            timings.append({'image_id': path.stem, 'category': row['category'], 'size': row['size'],
                            'run': n, **timing})
        if path.stem in SAMPLES:
            for suffix in ('_grayscale.png', '_blur.png'):
                shutil.copyfile(out / (path.stem + suffix), samples / (path.stem + suffix))
            diff = np.abs(blur.astype(np.int16) - ref_blur.astype(np.int16)).astype(np.uint8)
            Image.fromarray(diff).save(samples / (path.stem + '_diff.png'))
        print(f'[{i:02}/48] {path.stem}: PASS; last total {meta["timings"][-1]["total_ms"]:.3f} ms', flush=True)
    assert all(sha(path) == input_hashes[rel] for _, _, rel, path in records)
    summary = []
    for category in ('standard', 'challenging'):
        for size in ('small', 'medium', 'large'):
            subset = [t for t in timings if t['category'] == category and t['size'] == size]
            summary.append({'category': category, 'size': size, 'images': len(subset) // runs,
                            'timed_runs': len(subset),
                            **{key.replace('_ms', '_mean_ms'): statistics.mean(t[key] for t in subset) for key in TIMES},
                            'total_min_ms': min(t['total_ms'] for t in subset)})
    kernel_size, sigma = c['kernel_size'], c['sigma']
    x = np.arange(kernel_size, dtype=np.float64) - kernel_size // 2
    weights = np.exp(-.5 * ((x[:, None] / sigma) ** 2 + (x[None, :] / sigma) ** 2))
    weights /= weights.sum()
    report = {'ok': True, 'version': 'V0', 'author': 'Nguyễn Tấn Hùng - 23122007',
              'image_count': len(validation), 'runs_per_image': runs, 'timed_run_count': len(timings),
              'config': c, 'reference_tolerance_max_abs': 1,
              'kernel_reference_sum': float(weights.sum()), 'kernel_reference': weights.tolist(),
              'manifest_sha256': sha(data / 'checksums.sha256'), 'metadata_sha256': sha(data / 'metadata.csv'),
              'unchanged_input_checksums': True, 'summary': summary, 'images': validation}
    dump(ROOT / 'reports/stage1/validation.json', report)
    write_csv(ROOT / 'reports/stage1/timings.csv', timings)
    cpu = platform.processor()
    if Path('/proc/cpuinfo').is_file():
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    build_info = json.loads((ROOT / 'build/stage1_build.json').read_text())
    dump(ROOT / 'reports/stage1/environment.json', {
        'cpu': cpu, 'logical_cpus': os.cpu_count(), 'platform': platform.platform(),
        'python': platform.python_version(), 'gpu_used': False, 'v0_threads': 1,
        **build_info, 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'src').rglob('*'))
                                      if p.is_file() and p.suffix in ('.cpp', '.hpp', '.h')},
        'libraries': {name: importlib.metadata.version(name) for name in
                                  ('numpy', 'pillow', 'opencv-python-headless', 'nbformat', 'nbclient')},
        'clock': 'std::chrono::high_resolution_clock', 'warmup_runs': 1,
        'measured_runs_per_image': runs, 'io_and_reference_excluded': True})
    print('PASS: all 48 inputs, 96 outputs and', len(timings), 'measured runs.')


def sweep():
    import cv2
    import numpy as np
    from PIL import Image
    cv2.setNumThreads(1)
    base = (ROOT / 'configs/stage1.ini').read_text()
    measurements = []
    for image_id in SAMPLES:
        image = next((ROOT / 'data/processed/small').rglob(image_id + '.jpg'))
        for k, sigma in [(1, 1.0), (3, .5), (5, 1.0), (9, 2.0)]:
            config = ROOT / 'build/stage1_sweep.ini'
            parser = configparser.ConfigParser()
            parser.read_string(base)
            parser['preprocessing']['kernel_size'] = str(k)
            parser['preprocessing']['sigma'] = str(sigma)
            with config.open('w') as stream:
                parser.write(stream)
            out = ROOT / 'output/stage1/sweep' / image_id / f'k{k}_s{sigma}'
            call(['build/stage1', image, '--config', config, '--runs', '1', '--output-dir', out, '--dump-input'])
            _, gray, blur, _, _, checks = inspect_output(out, image_id, config_values(config))
            def energy(a):
                a = a.astype(np.float64)
                return float((np.mean(np.diff(a, axis=0)**2) + np.mean(np.diff(a, axis=1)**2))/2)
            measurements.append({'image_id': image_id, 'kernel_size': k, 'sigma': sigma,
                                 'grayscale_gradient_energy': energy(gray), 'blur_gradient_energy': energy(blur),
                                 'mean_change': float(np.abs(gray.astype(float)-blur).mean()),
                                 'reference_max_abs_error': checks['blur_opencv']['max_abs_error']})
    write_csv(ROOT / 'reports/stage1/parameter_sweep.csv', measurements)
    print('Saved eight C++ parameter experiments on standard/challenging inputs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'test', 'run', 'sweep', 'all'])
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/stage1.ini')
    parser.add_argument('--runs', type=int, default=5)
    args = parser.parse_args()
    if args.command in ('build', 'all'): build()
    if args.command in ('test', 'all'): test()
    if args.command in ('run', 'all'): run_dataset(args.config, args.runs)
    if args.command in ('sweep', 'all'): sweep()

if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(exc.stdout or '', end='', file=sys.stderr)
        print(exc.stderr or '', end='', file=sys.stderr)
        raise SystemExit(exc.returncode)
