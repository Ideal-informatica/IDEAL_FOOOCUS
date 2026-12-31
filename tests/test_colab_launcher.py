import ast
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from colab_launcher import git, prepare_repository, select_library


class TestColabLauncher(unittest.TestCase):
    def test_library_selection_reuses_model(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            first = home / 'IDEAL_FOOOCUS'
            second = home / 'IDEAL_FOOOCUS_COLAB'
            self.assertEqual(select_library(home), first)
            first.mkdir()
            ckpt = second / 'models/checkpoints/realisticStockPhoto_v20.safetensors'
            ckpt.parent.mkdir(parents=True)
            ckpt.touch()
            self.assertEqual(select_library(home), second)
            self.assertEqual(select_library(home, first.name), first)
            with self.assertRaises(ValueError):
                select_library(home, 'unrelated')

    def test_update_and_preserve_dirty_clone(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            upstream = base / 'upstream'
            upstream.mkdir()
            subprocess.run(['git', 'init', '-b', 'main', str(upstream)], check=True)
            git(upstream, 'config', 'user.name', 'Test')
            git(upstream, 'config', 'user.email', 'test@example.invalid')
            source = upstream / 'code.py'
            source.write_text('version = 1\n')
            git(upstream, 'add', '.')
            git(upstream, 'commit', '-m', 'first')
            content = base / 'content'
            content.mkdir()
            url = upstream.as_uri()
            repo = prepare_repository(content, url)
            self.assertEqual(repo.name, 'Fooocus')
            source.write_text('version = 2\n')
            git(upstream, 'commit', '-am', 'update')
            self.assertEqual(prepare_repository(content, url), repo)
            self.assertEqual((repo / 'code.py').read_text(), 'version = 2\n')
            (repo / 'code.py').write_text('local changes\n')
            fresh = prepare_repository(content, url)
            self.assertNotEqual(fresh, repo)
            self.assertEqual((repo / 'code.py').read_text(), 'local changes\n')
            self.assertEqual((fresh / 'code.py').read_text(), 'version = 2\n')
            self.assertEqual(prepare_repository(content, url), fresh)

    def test_notebook_is_small_bootstrap(self):
        notebook = json.loads(Path('fooocus_colab.ipynb').read_text())
        code = ''.join(notebook['cells'][0]['source'])
        compile(code, 'fooocus_colab.ipynb', 'exec')
        self.assertEqual(len(notebook['cells']), 1)
        self.assertIn('/main/colab_launcher.py', code)
        self.assertIn('runpy.run_path', code)
        self.assertNotIn('pip install', code)
        self.assertNotIn('drive.mount', code)
        self.assertNotIn('getpass', code)
        # Confirm the child interpreter's GPU check has no unintended indentation.
        tree = ast.parse(Path('colab_launcher.py').read_text())
        gpu_check = next(node.value for node in ast.walk(tree)
                         if isinstance(node, ast.Constant) and isinstance(node.value, str)
                         and 'torch.cuda.is_available()' in node.value)
        compile(gpu_check, '<gpu check>', 'exec')


class TestExpansionGuard(unittest.TestCase):
    def test_context_guard_before_using_gpu(self):
        # Extract real method without loading torch, transformers, or models.
        tree = ast.parse(Path('extras/expansion.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__call__')
        method.decorator_list = []
        import math
        namespace = {'math': math, 'safe_str': lambda x: x.strip(), 'SEED_LIMIT_NUMPY': 2**32}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<expansion test>', 'exec'), namespace)
        call = namespace['__call__']

        for tokens in (1261, 1025, 1024, 976):
            with self.subTest(tokens=tokens):
                ids = Mock(shape=(1, tokens))
                stub = SimpleNamespace(tokenizer=Mock(return_value=SimpleNamespace(data={'input_ids': ids})),
                                       model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024)),
                                       patcher=Mock())
                self.assertEqual(call(stub, 'original prompt', 1), '')
                ids.to.assert_not_called()
        self.assertEqual(call(stub, '', 1), '')
        self.assertIn("if expansion:", Path('modules/async_worker.py').read_text())
