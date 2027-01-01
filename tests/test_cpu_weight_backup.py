import ast
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

BACKUP = Path("ldm_patched/modules/cpu_weight_backup.py")
PATCHER = Path("ldm_patched/modules/model_patcher.py")


def load_backup_namespace(save_file, load_file):
    tree = ast.parse(BACKUP.read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module == "safetensors.torch")]
    scope = {"save_file": save_file, "load_file": load_file}
    exec(compile(tree, str(BACKUP), "exec"), scope)
    return scope


class FakeTensor:
    dtype = "float16"

    def __init__(self, number):
        self.number = number

    def detach(self):
        return self

    def contiguous(self):
        return self

    def clone(self):
        return FakeTensor(self.number)

    def to(self, *args, **kwargs):
        return FakeTensor(self.number)


def fake_save(tensors, path):
    Path(path).write_text(str(tensors["weight"].number))


def fake_load(path, device):
    assert device == "cpu"
    return {"weight": FakeTensor(int(Path(path).read_text()))}


class TestCPUWeightBackup(unittest.TestCase):
    def setUp(self):
        self.scope = load_backup_namespace(fake_save, fake_load)
        self.cls = self.scope["DiskWeightBackup"]
        self.cpu = SimpleNamespace(type="cpu")
        self.gpu = SimpleNamespace(type="cuda")

    def test_disk_backup_without_tensor_retention(self):
        with TemporaryDirectory() as root:
            backup = self.cls(root)
            original = FakeTensor(17)
            ref = weakref.ref(original)
            backup["layer"] = original
            dirpath = Path(backup.directory.name)
            del original
            gc.collect()
            self.assertIsNone(ref())
            self.assertIn("layer", backup)
            self.assertEqual(backup["layer"].number, 17)
            self.assertTrue(dirpath.is_dir())
            backup.clear()
            self.assertFalse(dirpath.exists())
            self.assertEqual(list(backup.keys()), [])

    def test_cpu_only_enabled_by_launcher(self):
        factory = self.scope["new_cpu_backup"]
        with TemporaryDirectory() as root, patch.dict(os.environ, {
            "IDEAL_EXECUTION_MODE": "CPU", "IDEAL_CPU_BACKUP_DIR": root
        }):
            backup = factory(self.cpu, self.cpu)
            self.assertIsInstance(backup, self.cls)
            backup.clear()
            self.assertEqual(factory(self.cpu, self.gpu), {})
            with patch.dict(os.environ, {"IDEAL_EXECUTION_MODE": "GPU"}):
                self.assertEqual(factory(self.cpu, self.cpu), {})
            with patch.dict(os.environ, {"IDEAL_CPU_BACKUP_DIR": ""}):
                self.assertEqual(factory(self.cpu, self.cpu), {})

    def test_failed_write_does_not_register_backup(self):
        def broken_save(tensors, filename):
            Path(filename).write_text("unfinished")
            raise OSError("disk full")
        with TemporaryDirectory() as root:
            cls = load_backup_namespace(broken_save, fake_load)["DiskWeightBackup"]
            backup = cls(root)
            with self.assertRaisesRegex(OSError, "disk full"):
                backup["failed"] = FakeTensor(7)
            self.assertNotIn("failed", backup)
            self.assertEqual(list(Path(backup.directory.name).iterdir()), [])
            backup.clear()

    def test_patch_and_restore_cpu_and_gpu(self):
        # Execute actual patch/unpatch methods with a minimal mock tensor backend.
        cls_node = next(n for n in ast.parse(PATCHER.read_text()).body
                        if isinstance(n, ast.ClassDef) and n.name == "ModelPatcher")
        cls_node.body = [n for n in cls_node.body if isinstance(n, ast.FunctionDef)
                         and n.name in ("patch_model", "unpatch_model")]
        self.scope.update(
            torch=SimpleNamespace(float32="float32"),
            ldm_patched=SimpleNamespace(modules=SimpleNamespace(
                utils=SimpleNamespace(set_attr=setattr,
                    copy_to_param=lambda model,k,t: setattr(getattr(model,k),"number",t.number)),
                model_management=SimpleNamespace(cast_to_device=lambda w,*a,**kw:w.clone()))),
        )
        exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(PATCHER), "exec"), self.scope)
        patcher_class = self.scope["ModelPatcher"]
        for mode in ("CPU", "GPU"):
            for inplace in (False, True):
                with self.subTest(mode=mode, inplace=inplace), TemporaryDirectory() as root, patch.dict(
                    os.environ, {"IDEAL_EXECUTION_MODE": mode, "IDEAL_CPU_BACKUP_DIR": root}
                ):
                    model = SimpleNamespace(first=FakeTensor(1), second=FakeTensor(2), to=Mock())
                    original = weakref.ref(model.first)
                    patcher = patcher_class()
                    patcher.model = model
                    patcher.patches = {"first": 10, "second": 20}
                    patcher.backup = {}
                    patcher.object_patches = {}
                    patcher.object_patches_backup = {}
                    patcher.load_device = patcher.offload_device = self.cpu
                    patcher.weight_inplace_update = inplace
                    patcher.model_state_dict = lambda: {"first": model.first, "second": model.second}
                    def calculate(delta, weight, key):
                        if mode == "CPU" and key == "second" and not inplace:
                            self.assertIsNone(original(), "state_dict retained the previous layer")
                        return FakeTensor(weight.number + delta)
                    patcher.calculate_weight = calculate
                    patcher.patch_model(device_to=self.cpu)
                    self.assertEqual((model.first.number, model.second.number), (11, 22))
                    self.assertEqual(isinstance(patcher.backup, self.cls), mode == "CPU")
                    patcher.unpatch_model()
                    self.assertEqual((model.first.number, model.second.number), (1, 2))
                    self.assertEqual(patcher.backup, {})
                    self.assertEqual(list(Path(root).iterdir()), [])

    def test_real_tensor_roundtrip_when_available(self):
        try:
            import torch
            from ldm_patched.modules.cpu_weight_backup import DiskWeightBackup
        except ImportError:
            self.skipTest("PyTorch/safetensors not installed in unit test environment")
        with TemporaryDirectory() as root:
            backup = DiskWeightBackup(root)
            for dtype in (torch.float16, torch.float32, torch.bfloat16):
                original = torch.arange(12, dtype=dtype).reshape(3, 4).transpose(0, 1)
                key = str(dtype)
                backup[key] = original
                restored = backup[key]
                self.assertEqual(restored.dtype, original.dtype)
                self.assertTrue(torch.equal(restored, original))
            backup.clear()


if __name__ == "__main__":
    unittest.main()
