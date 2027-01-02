import ast
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from colab_launcher import (git, prepare_repository, select_library,
                            normalize_mode, device_flags, check_device, configure_execution)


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
        self.assertIn('MODO_EXECUCAO = "GPU" #@param ["GPU", "CPU"]', code)
        self.assertIn('"MODO_EXECUCAO": MODO_EXECUCAO', code)
        for field in ("DOMINIO_FOOOCUS", "WIREGUARD_PROFILE", "WIREGUARD_CLIENT_IP",
                      "WIREGUARD_ROUTER_IP", "WIREGUARD_PORT", "WIREGUARD_HTTPS_PORT"):
            self.assertIn(f'"{field}": {field}', code)
        self.assertNotIn('pip install', code)
        self.assertNotIn('drive.mount', code)
        self.assertNotIn('getpass', code)
        # Confirm the child interpreter's GPU check has no unintended indentation.
        tree = ast.parse(Path('colab_launcher.py').read_text())
        gpu_check = next(node.value for node in ast.walk(tree)
                         if isinstance(node, ast.Constant) and isinstance(node.value, str)
                         and 'torch.cuda.is_available()' in node.value)
        compile(gpu_check, '<gpu check>', 'exec')


    def test_gpu_flags_preserved(self):
        self.assertEqual(device_flags("GPU"), ["--always-high-vram", "--all-in-fp16"])
        env = {"config_path": "gpu.txt", "default_image_number": "2"}
        configure_execution(env, "GPU", Path("config"))
        self.assertEqual(env, {"config_path": "gpu.txt", "default_image_number": "2",
                               "IDEAL_EXECUTION_MODE": "GPU"})

    def test_cpu_flags_and_environment(self):
        flags = device_flags("CPU")
        for flag in ("--always-cpu", "--all-in-fp32", "--unet-in-fp16", "--vae-in-cpu",
                     "--disable-xformers", "--attention-pytorch"):
            self.assertIn(flag, flags)
        self.assertNotIn("--always-high-vram", flags)
        self.assertNotIn("--all-in-fp16", flags)
        env = {"config_path": "gpu.txt", "default_image_number": "2", "CUDA_VISIBLE_DEVICES": "0"}
        configure_execution(env, "CPU", Path("config"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["IDEAL_EXECUTION_MODE"], "CPU")
        self.assertEqual(env["config_path"], "config/config_cpu.txt")
        self.assertEqual(env["config_example_path"], "config/config_modification_tutorial_cpu.txt")
        self.assertEqual(env["default_image_number"], "2")
        for key in ("default_aspect_ratio", "available_aspect_ratios",
                    "default_overwrite_step", "default_sampler", "default_performance",
                    "default_max_image_number"):
            self.assertNotIn(key, env)

    def test_cpu_preserves_user_quality_and_advanced_settings(self):
        settings = {"default_image_number": "12", "default_aspect_ratio": "1024*1024",
                    "available_aspect_ratios": '["1024*1024","1152*896"]',
                    "default_overwrite_step": "-1", "default_sampler": "dpmpp_2m_sde_gpu",
                    "default_performance": "Quality", "default_styles": '["Fooocus V2"]'}
        env = dict(settings)
        configure_execution(env, "CPU", Path("config"))
        self.assertEqual({key: env[key] for key in settings}, settings)


    def test_cpu_preflight_does_not_require_cuda(self):
        with patch("colab_launcher.subprocess.run") as run:
            check_device("CPU")
            args, kwargs = run.call_args
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertNotIn("torch.cuda", args[0][-1])
            self.assertIn('device="cpu"', args[0][-1])
            compile(args[0][-1], "<cpu check>", "exec")

    def test_gpu_preflight_still_requires_cuda(self):
        with patch("colab_launcher.subprocess.run") as run:
            check_device("GPU")
            self.assertIn("torch.cuda.is_available()", run.call_args.args[0][-1])
            self.assertNotIn("env", run.call_args.kwargs)
        with self.assertRaises(ValueError):
            normalize_mode("invalid")

    def test_old_notebook_defaults_to_gpu(self):
        tree = ast.parse(Path("colab_launcher.py").read_text())
        footer = tree.body[-1]
        launcher = Mock()
        exec(compile(ast.Module(body=[footer], type_ignores=[]), "launcher.py", "exec"),
             {"__name__": "__main__", "main": launcher, "PASTA_DRIVE": "IDEAL_FOOOCUS"})
        launcher.assert_called_once_with("IDEAL_FOOOCUS", "GPU", "AUTO", "", "",
                                         domain="", profile="colab", client_ip="", router_ip="",
                                         wireguard_port="", https_port="")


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
