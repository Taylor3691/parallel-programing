"""Authors: dataset contributor (name/student ID not supplied), assisted by Codex.

Original tests: known synthetic geometry, conservative failure, frozen input integrity.
Synthetic images here are tool tests, not the course starter's synthetic pair.
"""
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.dataset import dump_json, estimate_overlap, overlap_geometry, prepare, sha256, validate, write_checksums

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((PROJECT / 'data/config.json').read_text(encoding='utf-8'))['overlap']


class GeometryTests(unittest.TestCase):
    def test_identity_is_full_overlap(self):
        measured = overlap_geometry(np.eye(3), (1280, 720), (1280, 720))
        self.assertAlmostEqual(measured['left_percent'], 100, places=3)
        self.assertAlmostEqual(measured['right_percent'], 100, places=3)

    def test_known_half_overlap_translation(self):
        measured = overlap_geometry(np.array([[1, 0, 640], [0, 1, 0], [0, 0, 1.]]), (1280, 720), (1280, 720))
        self.assertAlmostEqual(measured['left_percent'], 50, places=3)
        self.assertAlmostEqual(measured['right_percent'], 50, places=3)

    def test_rejects_singular_and_projective_horizon(self):
        for matrix in (np.zeros((3, 3)), np.array([[1., 0, 0], [0, 1, 0], [-.002, 0, 1]])):
            with self.subTest(matrix=matrix.tolist()), self.assertRaises(ValueError):
                overlap_geometry(matrix, (1280, 720), (1280, 720))

    def test_rejects_disjoint_images(self):
        with self.assertRaises(ValueError):
            overlap_geometry(np.array([[1., 0, 1600], [0, 1, 0], [0, 0, 1]]), (1280, 720), (1280, 720))

    def test_full_estimator_on_known_synthetic_translation(self):
        rng = np.random.default_rng(3691)
        gray = rng.integers(0, 256, (720, 1600), dtype=np.uint8)
        gray = cv2.GaussianBlur(gray, (3, 3), .6)
        canvas = np.repeat(gray[:, :, None], 3, axis=2)
        result, _ = estimate_overlap(canvas[:, :1280].copy(), canvas[:, 320:].copy(), SETTINGS)
        self.assertEqual(result['status'], 'accepted', result)
        self.assertAlmostEqual(result['geometry']['left_percent'], 75, delta=.25)
        self.assertAlmostEqual(result['geometry']['right_percent'], 75, delta=.25)
        self.assertAlmostEqual(result['homography_right_to_left'][0][2], 320, delta=1)

    def test_low_texture_withholds_overlap(self):
        blank = np.full((720, 1280, 3), 127, np.uint8)
        result, _ = estimate_overlap(blank, blank.copy(), SETTINGS)
        self.assertEqual(result['status'], 'unreliable')
        self.assertIsNone(result['geometry'])
        self.assertTrue(result['rejection_reasons'])


class FrozenDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='panorama-validation-tests-')
        cls.root = Path(cls.temporary.name) / 'data'
        cls.root.mkdir()
        for name in ('raw', 'processed', 'reports'):
            shutil.copytree(PROJECT / 'data' / name, cls.root / name)
        for name in ('config.json', 'metadata.csv', 'metadata.md', 'README.md', 'checksums.sha256'):
            shutil.copyfile(PROJECT / 'data' / name, cls.root / name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_portable_dataset_without_historical_sources(self):
        result = validate(self.root)
        self.assertTrue(result['ok'], result['errors'])
        self.assertEqual(result['counts']['processed_images'], 48)
        self.assertEqual(result['counts']['metadata_rows'], 24)

    def test_detects_changed_image_that_still_decodes(self):
        path = next((self.root / 'processed/small').rglob('*.jpg'))
        original = path.read_bytes()
        try:
            path.write_bytes(original + b'benchmark-input-changed')
            result = validate(self.root)
            self.assertFalse(result['ok'])
            self.assertTrue(any('SHA-256 mismatch' in e for e in result['errors']))
        finally:
            path.write_bytes(original)

    def test_detects_missing_right_image(self):
        path = next((self.root / 'processed/medium').rglob('*right*.jpg'))
        original = path.read_bytes()
        try:
            path.unlink()
            result = validate(self.root)
            self.assertFalse(result['ok'])
            self.assertTrue(any('missing' in e.lower() or 'cannot decode' in e.lower() for e in result['errors']))
        finally:
            path.write_bytes(original)

    def test_detects_grayscale_benchmark_input(self):
        path = next((self.root / 'processed/small').rglob('*.jpg'))
        original = path.read_bytes()
        try:
            with Image.open(path) as im:
                gray = im.convert('L')
            gray.save(path, format='JPEG')
            result = validate(self.root)
            self.assertFalse(result['ok'])
            self.assertTrue(any('RGB mode' in e for e in result['errors']))
        finally:
            path.write_bytes(original)

    def test_semantic_check_rejects_wrong_path_even_with_refreshed_checksum(self):
        path = self.root / 'metadata.csv'
        manifest = self.root / 'checksums.sha256'
        original, original_manifest = path.read_bytes(), manifest.read_bytes()
        try:
            with path.open(encoding='utf-8', newline='') as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                rows = list(reader)
            rows[0]['right_image'] = rows[0]['left_image']
            with path.open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            write_checksums(self.root)
            result = validate(self.root)
            self.assertFalse(result['ok'])
            self.assertTrue(any('Noncanonical' in e for e in result['errors']))
        finally:
            path.write_bytes(original)
            manifest.write_bytes(original_manifest)


class ReproducibilityTests(unittest.TestCase):
    def test_rebuild_from_raw_is_byte_identical(self):
        with tempfile.TemporaryDirectory(prefix='panorama-rebuild-') as temporary:
            root = Path(temporary) / 'data'
            root.mkdir()
            shutil.copytree(PROJECT / 'data/raw', root / 'raw')
            for name in ('config.json', 'metadata.md', 'README.md'):
                shutil.copyfile(PROJECT / 'data' / name, root / name)
            summary = prepare(root)['summary']
            self.assertEqual((root / 'checksums.sha256').read_bytes(), (PROJECT / 'data/checksums.sha256').read_bytes())
            rebuilt_validation = validate(root)
            self.assertTrue(rebuilt_validation['ok'], rebuilt_validation['errors'])
            config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
            original_sources = {item['source']: sha256(PROJECT / 'data' / item['source'])
                                for pair in config['pairs'] for item in pair['images'].values()
                                if (PROJECT / 'data' / item['source']).is_file()}
            self.assertTrue(all(original_sources.get(item['source'], item['sha256']) == item['sha256']
                                for pair in config['pairs'] for item in pair['images'].values()))
            dump_json(PROJECT / 'reports/reproducibility.json', {
                'ok': True, 'method': 'Independent rebuild in a new directory with raw/config/README/metadata.md only; no historical sources or cached processed files',
                'identical_checksum_manifest': True,
                'identical_raw_and_processed_images': summary['raw_images'] + summary['processed_images'],
                'checksummed_files': rebuilt_validation['counts']['checksummed_files'],
                'historical_sources_present_and_unchanged': len(original_sources),
                'rebuild_validation': rebuilt_validation,
            })


if __name__ == '__main__':
    unittest.main()
