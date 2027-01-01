"""Store original CPU LoRA weights on local scratch disk, not in RAM."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file


class DiskWeightBackup:
    def __init__(self, root):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.directory = TemporaryDirectory(prefix="lora-", dir=root)
        self.files = {}

    def __contains__(self, key):
        return key in self.files

    def keys(self):
        return self.files.keys()

    def __setitem__(self, key, tensor):
        if key in self.files:
            raise ValueError("Original weight already backed up: " + key)
        path = Path(self.directory.name) / f"{len(self.files)}.safetensors"
        try:
            save_file({"weight": tensor.detach().contiguous()}, str(path))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        self.files[key] = path

    def __getitem__(self, key):
        # Materialize the restored tensor before removing its backing file.
        return load_file(str(self.files[key]), device="cpu")["weight"].clone()

    def clear(self):
        self.directory.cleanup()
        self.files.clear()


def new_cpu_backup(load_device, offload_device):
    root = os.environ.get("IDEAL_CPU_BACKUP_DIR")
    if (os.environ.get("IDEAL_EXECUTION_MODE") == "CPU" and root
            and load_device.type == offload_device.type == "cpu"):
        print("[IDEAL] CPU: pesos originais das LoRAs serão preservados em disco local.", flush=True)
        return DiskWeightBackup(root)
    return {}
