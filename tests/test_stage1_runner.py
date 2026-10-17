# Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
# Independent NumPy/OpenCV reference and executable I/O tests.
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stage1_runner', ROOT / 'scripts/stage1.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

class Stage1CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config_text = (ROOT / 'configs/stage1.ini').read_text()
        self.config = self.root / 'config.ini'
        self.config.write_text(self.config_text)
        self.image = self.root / 'input.png'
        cv2.setNumThreads(1)

    def tearDown(self):
        self.temp.cleanup()

    def execute(self, extra=(), success=True):
        result = subprocess.run([str(ROOT / 'build/stage1'), str(self.image), '--config', str(self.config),
                                 '--output-dir', str(self.root / 'out'), '--runs', '1', '--dump-input', *extra],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_patterns_formats_borders_and_small_dimensions(self):
        rng = np.random.default_rng(23122007)
        patterns = [np.zeros((7,9,3), np.uint8), np.full((7,9,3), 255, np.uint8),
                    np.full((7,9,3), 127, np.uint8),
                    rng.integers(0,256,(17,23,3),dtype=np.uint8)]
        impulse = np.zeros((7,9,3), np.uint8); impulse[3,4] = 255; patterns.append(impulse)
        checker = (np.indices((9,11)).sum(axis=0)%2*255).astype(np.uint8)
        patterns.append(np.repeat(checker[:,:,None],3,axis=2))
        ramp = np.tile(np.arange(11,dtype=np.uint8)*20,(9,1))
        patterns.append(np.repeat(ramp[:,:,None],3,axis=2))
        patterns.extend(rng.integers(0,256,shape,dtype=np.uint8) for shape in [(1,1,3),(1,7,3),(7,1,3),(2,2,3)])
        for number, rgb in enumerate(patterns):
            for border in ('reflect101','replicate'):
                for fmt in ('RGB','BGR'):
                    for size in (1,3,5,9):
                        with self.subTest(pattern=number,border=border,format=fmt,kernel=size):
                            Image.fromarray(rgb).save(self.image)
                            self.config.write_text(self.config_text.replace('reflect101',border).replace('RGB',fmt)
                                                   .replace('kernel_size = 5',f'kernel_size = {size}'))
                            self.execute()
                            got,gray,blur,_,_,checks = runner.inspect_output(self.root/'out','input',runner.config_values(self.config))
                            np.testing.assert_array_equal(got,rgb)
                            for metrics in checks.values(): self.assertLessEqual(metrics['max_abs_error'],1)
                            if size==1: np.testing.assert_array_equal(gray,blur)

    def test_noise_smoothing_and_constant_preservation(self):
        rng = np.random.default_rng(23122007)
        gray = np.clip(128+rng.normal(0,20,(65,65)),0,255).astype(np.uint8)
        Image.fromarray(np.repeat(gray[:,:,None],3,axis=2)).save(self.image)
        self.execute()
        blur = np.asarray(Image.open(self.root/'out/input_blur.png'))
        self.assertLess(blur[5:-5,5:-5].var(),gray[5:-5,5:-5].var())
        Image.fromarray(np.full((17,19,3),127,np.uint8)).save(self.image)
        self.execute()
        np.testing.assert_array_equal(np.asarray(Image.open(self.root/'out/input_blur.png')),127)

    def test_reject_channel_counts_missing_file_and_corruption(self):
        for pixels in (np.zeros((3,3),np.uint8),np.zeros((3,3,4),np.uint8)):
            Image.fromarray(pixels).save(self.image)
            self.assertIn('3 channels', self.execute(success=False).stderr)
        self.image.write_bytes(b'not an image')
        self.assertIn('Cannot decode', self.execute(success=False).stderr)
        self.image.unlink()
        self.assertIn('Cannot decode', self.execute(success=False).stderr)

    def test_invalid_configuration_and_flags(self):
        Image.fromarray(np.zeros((3,3,3),np.uint8)).save(self.image)
        replacements = [('kernel_size = 5','kernel_size = 0'),('kernel_size = 5','kernel_size = 2'),
                        ('kernel_size = 5','kernel_size = 3.0'),('kernel_size = 5','kernel_size = 257'),
                        ('sigma = 1.0','sigma = nan'),('sigma = 1.0','sigma = inf'),
                        ('sigma = 1.0','sigma = 0'),('sigma = 1.0','sigma = -1'),
                        ('border_mode = reflect101','border_mode = invalid'),
                        ('input_format = RGB','input_format = RGBA'),('output_max = 255','output_max = 1')]
        for old,new in replacements:
            with self.subTest(new=new):
                self.config.write_text(self.config_text.replace(old,new));self.execute(success=False)
        for text in (self.config_text+'sigma = 1\n',self.config_text+'unknown = 1\n',self.config_text.replace('sigma = 1.0','')):
            self.config.write_text(text);self.execute(success=False)
        self.config.write_text(self.config_text)
        for extra in [('--runs','0'),('--runs','oops'),('--version','1'),('--unknown','x'),('--config',)]:
            self.execute(extra,success=False)
        self.config.unlink();self.execute(success=False)

    def test_json_names_and_repeated_runs(self):
        self.image = self.root/'quote"test.png'
        Image.fromarray(np.zeros((3,4,3),np.uint8)).save(self.image)
        self.execute(('--runs','5'))
        meta=json.loads((self.root/'out'/('quote"test.json')).read_text())
        self.assertEqual(meta['image_id'],'quote"test')
        self.assertEqual(len(meta['timings']),5)
        self.assertEqual(meta['warmup_runs'],1)

if __name__ == '__main__': unittest.main()
