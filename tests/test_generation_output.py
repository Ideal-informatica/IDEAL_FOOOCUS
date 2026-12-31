import json
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import modules
from modules.generation_output import GenerationOutput
from modules.private_logger import get_current_html_path, log


class TestGenerationOutput(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'Meu Drive' / 'outputs'
        self.when = datetime(2026, 12, 31, 15, 20, 35, tzinfo=timezone.utc)
        self.config = SimpleNamespace(path_outputs=str(self.root), temp_path=temp.name, default_output_format='png')
        self.args = SimpleNamespace(disable_image_log=False)
        # Exercise the real image writer without starting the UI, worker or model downloads.
        config_patch = patch.object(modules, 'config', self.config, create=True)
        config_patch.start()
        self.addCleanup(config_patch.stop)
        dependencies = patch.dict(sys.modules, {
            'args_manager': SimpleNamespace(args=self.args),
            'modules.config': self.config,
        })
        dependencies.start()
        self.addCleanup(dependencies.stop)
        self.img = np.zeros((3, 5, 3), dtype=np.uint8)

    def request(self):
        return GenerationOutput(self.root, 'céu <azul>\nsol', 'chuva', created_at=self.when)

    def test_batch_keeps_images_prompts_history_and_seeds(self):
        output = self.request()
        self.assertEqual(output.folder.name, '31-12-2026-h=12-20-35')
        self.assertIsNone(get_current_html_path(output))
        parser = Mock()
        parser.to_string.return_value = '{"prompt":"céu"}'
        parser.get_scheme.return_value.value = 'fooocus'
        task = {'positive': ['céu <azul>'], 'negative': ['chuva']}
        for index in range(1, 11):
            metadata = [('Prompt', 'prompt', 'céu <azul>'), ('Seed', 'seed', str(index)),
                        ('Base Model', 'base_model', 'realistic'), ('LoRA 1', 'lora_combined_1', 'film : 0.25')]
            path = log(self.img, metadata, parser, task=task, generation=output)
            self.assertEqual(Path(path), output.folder / f'imagem_{index:03d}.png')
            with Image.open(path) as image:
                self.assertEqual(image.info['parameters'], parser.to_string.return_value)
            info = json.loads((output.folder / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(len(info['images']), index)
            self.assertEqual(info['images'][-1]['parameters']['seed'], str(index))
            self.assertEqual(info['images'][-1]['filename'], Path(path).name)
            self.assertEqual(info['images'][-1]['positive'], task['positive'])
        self.assertEqual(list(self.root.iterdir()), [output.folder])
        prompt = (output.folder / 'prompt.txt').read_text(encoding='utf-8')
        self.assertIn('céu <azul>\nsol', prompt)
        self.assertIn('chuva', prompt)
        history = Path(get_current_html_path(output)).read_text(encoding='utf-8')
        self.assertEqual(history.count('class="image-container"'), 10)
        self.assertIn("src='imagem_010.png'", history)
        self.assertIn("Copiar parâmetros", history)
        self.assertIn("Histórico da geração", history)
        self.assertIn('céu &lt;azul&gt;', history)
        self.assertNotIn('<azul>', history)

    def test_same_prompt_same_second_and_existing_folder(self):
        existing = self.request()
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(lambda _: self.request(), range(4)))
        self.assertEqual({o.folder.name for o in outputs}, {f'{existing.folder.name}_{i:02d}' for i in range(2, 6)})
        log(self.img, [], generation=outputs[0])
        self.assertIsNone(get_current_html_path(existing))
        self.assertIsNone(get_current_html_path(outputs[1]))

    def test_midnight_and_fast_upscale(self):
        self.when = datetime(2027, 1, 1, 2, 59, 59, tzinfo=timezone.utc)
        first = self.request()
        self.when = datetime(2027, 1, 1, 3, 0, 0, tzinfo=timezone.utc)
        second = self.request()
        for output in (first, second, first):
            log(self.img, [('Upscale (Fast)', 'upscale_fast', '2x')], output_format='jpeg', generation=output)
        self.assertTrue((self.root / '31-12-2026-h=23-59-59' / 'imagem_002.jpeg').is_file())
        self.assertTrue((self.root / '01-01-2027-h=00-00-00' / 'imagem_001.jpeg').is_file())
        self.assertNotEqual(get_current_html_path(first), get_current_html_path(second))

    def test_temporary_images_excluded_from_history(self):
        output = self.request()
        def temporary(folder, extension):
            return 'temp', str(Path(folder) / 'temp.png'), 'temp.png'
        with patch.dict(sys.modules, {'modules.util': SimpleNamespace(generate_temp_filename=temporary)}):
            log(self.img, [], persist_image=False, generation=output)
            self.args.disable_image_log = True
            log(self.img, [], generation=output)
        self.assertEqual(output.images, [])
        self.assertIsNone(get_current_html_path(output))
        self.assertEqual(sorted(p.name for p in output.folder.iterdir()), ['metadata.json', 'prompt.txt'])

    def test_bad_extension_cannot_change_output_path(self):
        with self.assertRaises(ValueError):
            self.request().next_image('../other.png')

    def test_preserve_last_index_on_interruption(self):
        output = self.request()
        log(self.img, [], generation=output)
        index = output.folder / 'metadata.json'
        saved = index.read_bytes()
        with patch('modules.generation_output.os.replace', side_effect=OSError('Drive unavailable')):
            with self.assertRaises(OSError):
                log(self.img, [], generation=output)
        self.assertEqual(index.read_bytes(), saved)
        self.assertTrue((output.folder / 'imagem_001.png').is_file())

    def test_prompt_archive_matches_and_preserves_existing_batch(self):
        archive = self.root.parent / 'prompts'
        prior = archive / '31-12-2026-h=12-20-35'
        prior.mkdir(parents=True)
        (prior / 'prompt.txt').write_text('old prompt', encoding='utf-8')
        with patch.dict(os.environ, {'IDEAL_PROMPTS_PATH': str(archive)}):
            output = self.request()
            self.assertEqual(output.folder.name, prior.name + '_02')
            log(self.img, [('Seed', 'seed', '42')], generation=output)
            for name in ('metadata.json', 'prompt.txt'):
                self.assertEqual((output.folder / name).read_bytes(), (archive / output.folder.name / name).read_bytes())
            self.assertEqual((prior / 'prompt.txt').read_text(), 'old prompt')
            self.assertFalse((self.root / prior.name).exists())
