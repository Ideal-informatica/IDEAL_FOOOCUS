"""Local/Drive backed Studio data. No pickles, arbitrary paths or model loading."""
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

SCHEMA = 1
IMAGE_EXTENSIONS = {".png", ".jpeg", ".jpg", ".webp"}
ID_RE = re.compile(r"^[a-f0-9]{32}$")
TERMINAL = {"completed", "single_operation", "cancelled"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".write-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def within(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Caminho fora da pasta autorizada.")
    return path


def identifier(value):
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ValueError("Identificador inválido.")
    return value


def pack_values(value, folder):
    """Save nested JSON data and numpy inputs exactly; never serialize objects."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("Imagem com tipo de dados não suportado.")
        contiguous = np.asarray(value, order="C")
        digest = hashlib.sha256(str(contiguous.dtype).encode() + repr(contiguous.shape).encode())
        digest.update(memoryview(contiguous.reshape(-1)).cast("B"))
        name = digest.hexdigest() + ".npy"
        destination = folder / name
        if not destination.is_file():
            fd, temp = tempfile.mkstemp(prefix=".array-", dir=folder)
            try:
                with os.fdopen(fd, "wb") as stream:
                    np.save(stream, contiguous, allow_pickle=False)
                os.replace(temp, destination)
            finally:
                Path(temp).unlink(missing_ok=True)
        return {"$array": name}
    if isinstance(value, np.generic):
        return pack_values(value.item(), folder)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (tuple, list)):
        return [pack_values(x, folder) for x in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"$map": {k: pack_values(v, folder) for k, v in value.items()}}
    raise ValueError(f"Tipo de parâmetro não suportado: {type(value).__name__}")


def unpack_values(value, folder):
    if isinstance(value, list):
        return [unpack_values(x, folder) for x in value]
    if isinstance(value, dict):
        if set(value) == {"$array"}:
            filename = value["$array"]
            if not isinstance(filename, str) or not re.fullmatch(r"(?:[a-f0-9]{32}|[a-f0-9]{64})\.npy", filename):
                raise ValueError("Referência de imagem inválida.")
            return np.load(within(folder, filename), allow_pickle=False)
        if set(value) == {"$map"} and isinstance(value["$map"], dict):
            return {k: unpack_values(v, folder) for k, v in value["$map"].items()}
        raise ValueError("Parâmetro persistente inválido.")
    return value


class ProjectStore:
    def __init__(self, root, outputs=None):
        self.root = Path(root).resolve()
        self.outputs = Path(outputs or self.root / "outputs").resolve()
        for name in ("queue", "prompts/library", "influencers", "loras/groups", "gallery"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.outputs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.lease = self.root / "queue" / ".worker"
        self.token = uuid.uuid4().hex

    def _job_dir(self, job_id):
        return self.root / "queue" / identifier(job_id)

    def job(self, job_id):
        return read_json(self._job_dir(job_id) / "job.json")

    def _save_job(self, job):
        job["updated_at"] = now()
        atomic_json(self._job_dir(job["id"]) / "job.json", job)
        return job

    def jobs(self):
        result = []
        for path in (self.root / "queue").glob("*/job.json"):
            try:
                job = read_json(path)
                if job["id"] == path.parent.name and ID_RE.fullmatch(job["id"]):
                    result.append(job)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(result, key=lambda j: (j.get("created_at", ""), j["id"]))

    def enqueue(self, args, signature, count, size, *, title="", profile=None, seed=None, offset=0):
        from modules.batch_generation import image_count, batch_size
        count, size = image_count(count), batch_size(size)
        if profile is not None:
            self.profile(profile)
        job_id = uuid.uuid4().hex
        directory = self._job_dir(job_id)
        directory.mkdir()
        try:
            payload = pack_values(list(args), self.root / "queue/assets")
            atomic_json(directory / "inputs.json", {"schema": SCHEMA, "signature": signature, "args": payload})
            return self._save_job(dict(id=job_id, schema=SCHEMA, title=str(title)[:200] or "Geração",
                profile=profile, status="queued", created_at=now(), requested=count, size=size,
                next_index=offset, generated=0, output=None, seed=seed, attempts=0, seconds=0))
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def load_inputs(self, job_id, signature):
        directory = self._job_dir(job_id)
        data = read_json(directory / "inputs.json")
        if data.get("schema") != SCHEMA or data.get("signature") != signature:
            raise ValueError("Configuração da fila incompatível. Recrie o trabalho com a versão atual.")
        return unpack_values(data["args"], self.root / "queue/assets")

    def change(self, job_id, **changes):
        with self.lock:
            job = self.job(job_id)
            job.update(changes)
            return self._save_job(job)

    def action(self, job_id, action):
        with self.lock:
            job = self.job(job_id)
            status = job["status"]
            if action == "pause" and status == "queued":
                self.change(job_id, status="paused")
            elif action == "resume" and status in ("paused", "failed"):
                self.change(job_id, status="queued", error=None, requested_action=None)
            elif action == "cancel" and status in ("queued", "paused", "failed"):
                self.change(job_id, status="cancelled")
            else:
                raise ValueError(f"Ação inválida para o estado {status}.")
            return self.job(job_id)

    def acquire_worker(self, stale_after=120):
        """Single-worker lease with heartbeat; one active VM per Drive library."""
        with self.lock:
            try:
                self.lease.mkdir()
            except FileExistsError:
                try:
                    owner = read_json(self.lease / "owner.json")
                    if owner["token"] == self.token:
                        return True
                    age = time.time() - float(owner["heartbeat"])
                except (OSError, ValueError, KeyError):
                    try:
                        age = time.time() - self.lease.stat().st_mtime
                    except FileNotFoundError:
                        return False
                if age < stale_after:
                    return False
                # Rename stale directory before attempting new exclusive creation.
                old = self.lease.with_name(".stale-" + uuid.uuid4().hex)
                try:
                    self.lease.rename(old)
                    shutil.rmtree(old, ignore_errors=True)
                    self.lease.mkdir()
                except OSError:
                    return False
            atomic_json(self.lease / "owner.json", {"token": self.token, "heartbeat": time.time()})
            # Only an acquired session recovers unfinished work.
            for job in self.jobs():
                if job["status"] == "running":
                    action = job.get("requested_action")
                    status = {"pause": "paused", "cancel": "cancelled"}.get(action, "queued")
                    self.change(job["id"], status=status, recovered_at=now(), requested_action=None)
            return True

    def heartbeat(self):
        with self.lock:
            owner = read_json(self.lease / "owner.json")
            if owner["token"] != self.token:
                raise RuntimeError("Outra sessão assumiu a fila.")
            atomic_json(self.lease / "owner.json", {"token": self.token, "heartbeat": time.time()})

    def release_worker(self):
        with self.lock:
            try:
                if read_json(self.lease / "owner.json")["token"] == self.token:
                    shutil.rmtree(self.lease)
            except (OSError, ValueError, KeyError):
                pass

    def claim(self):
        with self.lock:
            if read_json(self.lease / "owner.json")["token"] != self.token:
                raise RuntimeError("Outra sessão assumiu a fila.")
            for job in self.jobs():
                if job["status"] == "queued":
                    return self.change(job["id"], status="running", attempts=job.get("attempts", 0) + 1)
            return None

    def output_root(self, profile=None):
        if profile is None:
            return self.outputs
        self.profile(profile)
        root = self.root / "influencers" / identifier(profile) / "outputs"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def bind_output(self, job_id, relative):
        job = self.job(job_id)
        path = within(self.output_root(job["profile"]), relative)
        if not path.is_dir():
            raise ValueError("Pasta de geração não encontrada.")
        return self.change(job_id, output=str(Path(relative)))

    def checkpoint(self, job_id, next_index, generated):
        self.heartbeat()
        with self.lock:
            job = self.job(job_id)
            if job["status"] != "running" or not job["next_index"] <= next_index <= job["requested"]:
                raise RuntimeError("Checkpoint incompatível com a fila.")
            if generated < job["generated"] or generated > next_index:
                raise RuntimeError("Contador de imagens inválido.")
            return self.change(job_id, next_index=next_index, generated=generated)

    def _records(self, relative, filename):
        records = []
        for path in (self.root / relative).glob("*/" + filename):
            try:
                d = read_json(path)
                if d["id"] == path.parent.name:
                    records.append(d)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(records, key=lambda d: d.get("name", "").casefold())

    def save_prompt(self, name, positive, negative, key=None):
        if not str(name).strip():
            raise ValueError("Informe um nome para o prompt.")
        key = identifier(key) if key else uuid.uuid4().hex
        item = dict(id=key, name=str(name).strip(), positive=str(positive or ""), negative=str(negative or ""))
        atomic_json(self.root / "prompts/library" / key / "prompt.json", item)
        return item

    def prompts(self):
        return self._records("prompts/library", "prompt.json")

    def prompt(self, key):
        return read_json(self.root / "prompts/library" / identifier(key) / "prompt.json")

    def save_profile(self, name, identity, negative, args, signature, reference=None, stop=.9, weight=.75, key=None):
        if not str(name).strip() or not str(identity).strip():
            raise ValueError("Preencha nome e identidade da personagem.")
        if not 0 <= float(stop) <= 1 or not 0 <= float(weight) <= 2:
            raise ValueError("Força da referência inválida.")
        key = identifier(key) if key else uuid.uuid4().hex
        directory = self.root / "influencers" / key
        directory.mkdir(parents=True, exist_ok=True)
        # Versioned immutable snapshot; publish manifest only after files exist.
        revision = uuid.uuid4().hex
        payload = directory / "settings" / revision
        payload.mkdir(parents=True)
        try:
            atomic_json(payload / "settings.json", {
                "schema": SCHEMA, "signature": signature,
                "args": pack_values(list(args), payload / "inputs"),
                "reference": pack_values(reference, payload / "inputs")})
            item = dict(id=key, name=str(name).strip(), identity=str(identity), negative=str(negative or ""),
                        revision=revision, stop=float(stop), weight=float(weight), has_reference=reference is not None)
            atomic_json(directory / "profile.json", item)
            (directory / "outputs").mkdir(exist_ok=True)
        except BaseException:
            shutil.rmtree(payload, ignore_errors=True)
            raise
        return item

    def profiles(self):
        return self._records("influencers", "profile.json")

    def profile(self, key):
        return read_json(self.root / "influencers" / identifier(key) / "profile.json")

    def profile_settings(self, key, signature=None):
        p = self.profile(key)
        folder = self.root / "influencers" / identifier(key) / "settings" / identifier(p["revision"])
        d = read_json(folder / "settings.json")
        if d.get("schema") != SCHEMA or (signature is not None and d.get("signature") != signature):
            raise ValueError("Perfil salvo com opções incompatíveis. Salve novamente as configurações.")
        return p, unpack_values(d["args"], folder / "inputs"), unpack_values(d["reference"], folder / "inputs")

    def save_loras(self, name, values):
        if not str(name).strip():
            raise ValueError("Informe o nome da coleção.")
        if len(values) % 3:
            raise ValueError("Coleção de LoRAs inválida.")
        key = uuid.uuid4().hex
        item = dict(id=key, name=str(name).strip(), values=list(values))
        atomic_json(self.root / "loras/groups" / key / "collection.json", item)
        return item

    def loras(self):
        return self._records("loras/groups", "collection.json")

    def lora(self, key):
        return read_json(self.root / "loras/groups" / identifier(key) / "collection.json")

    def remove_record(self, kind, key):
        directories = {"prompt": ("prompts/library", "prompt.json"),
                       "lora": ("loras/groups", "collection.json")}
        relative, name = directories[kind]
        # Remove only the selected record, never model assets or images.
        (self.root / relative / identifier(key) / name).unlink()

    def _gallery_roots(self, profile=None):
        if profile:
            return [self.output_root(profile)]
        return [self.outputs] + [self.output_root(p["id"]) for p in self.profiles()]

    def image(self, relative):
        path = within(self.root, relative)
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Imagem não encontrada.")
        if not any(path.is_relative_to(root.resolve()) for root in self._gallery_roots()):
            raise ValueError("Imagem fora da galeria.")
        return path

    def favorites(self):
        path = self.root / "gallery/favorites.json"
        return set(read_json(path)) if path.is_file() else set()

    def favorite(self, relatives, enabled):
        with self.lock:
            selected = {str(self.image(x).relative_to(self.root)) for x in relatives}
            favorites = self.favorites()
            favorites = favorites | selected if enabled else favorites - selected
            atomic_json(self.root / "gallery/favorites.json", sorted(favorites))

    def gallery(self, page=1, size=24, profile=None, favorites_only=False):
        fav = self.favorites()
        found = []
        for directory in self._gallery_roots(profile):
            for path in directory.rglob("*"):
                if path.name.startswith(".") or path.suffix.lower() not in IMAGE_EXTENSIONS or path.is_symlink() or not path.is_file():
                    continue
                if not path.resolve().is_relative_to(directory.resolve()):
                    continue
                relative = str(path.relative_to(self.root))
                if not favorites_only or relative in fav:
                    found.append((path.stat().st_mtime, relative))
        found.sort(reverse=True)
        page = max(1, min(int(page), max(1, (len(found) + size - 1) // size)))
        return page, len(found), [v for _, v in found[(page - 1) * size:page * size]]

    def image_metadata(self, relative):
        path = self.image(relative)
        source = path.parent / "metadata.json"
        if not source.exists():
            return {"arquivo": path.name}
        data = read_json(source)
        return next((v for v in data.get("images", []) if v.get("filename") == path.name),
                    {"arquivo": path.name})

    def export_zip(self, selected, temporary):
        if not selected:
            raise ValueError("Selecione pelo menos uma imagem.")
        paths = [self.image(x) for x in dict.fromkeys(selected)]
        folder = Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        name = folder / ("IDEAL_FOOOCUS_" + uuid.uuid4().hex[:12] + ".zip")
        try:
            with zipfile.ZipFile(name, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
                for path in paths:
                    archive.write(path, str(path.relative_to(self.root)))
            return str(name)
        except BaseException:
            name.unlink(missing_ok=True)
            raise


def parse_prompt_rows(text, *, default_count=1):
    """Accept TXT (one prompt per line) or CSV with named columns."""
    from modules.batch_generation import image_count
    text = str(text or "").lstrip("\ufeff").strip()
    if not text:
        raise ValueError("Informe pelo menos um prompt.")
    first = text.splitlines()[0]
    delimiter = ";" if ";" in first and "," not in first else ","
    headers = [h.strip().casefold() for h in next(csv.reader([first], delimiter=delimiter))]
    if "prompt" in headers:
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        rows = [{str(k).strip().casefold(): v for k, v in row.items() if k is not None} for row in reader]
    else:
        rows = [{"prompt": line.strip()} for line in text.splitlines() if line.strip()]
    result = []
    for row in rows:
        positive = str(row.get("prompt") or "").strip()
        if not positive:
            continue
        count = image_count(row.get("images") or row.get("imagens") or default_count)
        seed = row.get("seed")
        result.append(dict(prompt=positive, negative=row.get("negative_prompt") or row.get("negative"),
                           count=count, seed=int(seed) if seed not in (None, "") else None,
                           title=(row.get("title") or row.get("nome") or positive[:65])))
    if not result:
        raise ValueError("Nenhum prompt válido.")
    return result


def resource_snapshot(store, temp_path, include_storage=False):
    import psutil
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(temp_path)
    process = psutil.Process()
    jobs = store.jobs()
    done = [j for j in jobs if j["status"] == "completed" and j.get("generated")]
    generated = sum(j["generated"] for j in done)
    elapsed = sum(float(j.get("seconds", 0)) for j in done)
    result = {"CPU (%)": psutil.cpu_percent(interval=.1),
              "RAM usada (GB)": round(mem.used / 1024**3, 2),
              "RAM total (GB)": round(mem.total / 1024**3, 2),
              "RAM do Fooocus (GB)": round(process.memory_info().rss / 1024**3, 2),
              "Disco local livre (GB)": round(disk.free / 1024**3, 2),
              "Trabalhos concluídos": len(done), "Imagens base dos concluídos": generated,
              "Tempo médio por imagem (s)": round(elapsed / generated, 2) if generated else None}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
        result["GPU (nome, %, VRAM usada/total MiB)"] = gpu.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        result["GPU"] = "Não disponível"
    if include_storage:
        used = 0
        for directory, _, filenames in os.walk(store.root, followlinks=False):
            for filename in filenames:
                path = Path(directory) / filename
                try:
                    if not path.is_symlink():
                        used += path.stat().st_size
                except OSError:
                    continue
        result["Pasta do projeto (GB, arquivos não simbólicos)"] = round(used / 1024**3, 2)
    return result
