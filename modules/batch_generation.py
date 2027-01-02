"""Bounded sequential batches for a single Fooocus Generate request.

No dependency on Gradio or PyTorch: the worker provides the actual inference.
"""
from dataclasses import dataclass
import copy
import math
import threading

MAX_IMAGES = 500
DEFAULT_BATCH_SIZE = 5
MAX_BATCH_SIZE = 20
INTERMEDIATE_GALLERY_SIZE = 32


def _integer(value, minimum, maximum, label):
    try:
        if isinstance(value, bool):
            raise ValueError
        number = int(value)
        if isinstance(value, float) and (not math.isfinite(value) or value != number):
            raise ValueError
        if not minimum <= number <= maximum:
            raise ValueError
        return number
    except (ValueError, OverflowError, TypeError):
        raise ValueError(f"{label}: use um número inteiro entre {minimum} e {maximum}.") from None


def image_count(value, maximum=MAX_IMAGES):
    return _integer(value, 1, min(MAX_IMAGES, maximum), "Quantidade de imagens")


def batch_size(value):
    return _integer(value, 1, MAX_BATCH_SIZE, "Imagens por lote")


def migrate_image_limit(value, *, explicit_environment=False):
    # Previous versions saved 32 as their default. Upgrade it automatically;
    # preserve an explicitly supplied environment override or other custom limits.
    return MAX_IMAGES if value == 32 and not explicit_environment else value


@dataclass(frozen=True)
class Batch:
    index: int
    count: int
    offset: int
    size: int
    total: int

    @property
    def title(self):
        return (f"Lote {self.index}/{self.count} · imagens "
                f"{self.offset + 1}–{self.offset + self.size} de {self.total}")

    def progress(self, local_percent):
        fraction = min(100, max(0, float(local_percent))) / 100
        return int(100 * (self.offset + self.size * fraction) / self.total)


def plan_batches(total, size, start=0):
    total, size = image_count(total), batch_size(size)
    if not 0 <= start <= total:
        raise ValueError("Posição de recuperação inválida.")
    count = (total + size - 1) // size
    result = []
    offset = start
    while offset < total:
        index = offset // size
        length = min((index + 1) * size, total) - offset
        result.append(Batch(index + 1, count, offset, length, total))
        offset += length
    return result


def image_seed(base_seed, index, max_seed, disable_increment=False):
    return (base_seed + (0 if disable_increment else index)) % (max_seed + 1)


def sort_enhance_images(images, task):
    """Keep base/derived images grouped without dropping partial or extra results."""
    count = task.images_to_enhance_count
    if not task.should_enhance or not count or len(images) <= count:
        return images
    result = []
    cursor = count
    for index, base in enumerate(images[:count]):
        result.append(base)
        end = min(len(images), cursor + task.enhance_stats.get(index, 0))
        result.extend(images[cursor:end])
        cursor = end
    result.extend(images[cursor:])
    return result


class EventBuffer:
    """Thread-safe bounded preview/result queue, compatible with UI list access."""
    def __init__(self):
        self._events = []
        self._lock = threading.Lock()
        self.observer = None

    def __len__(self):
        with self._lock:
            return len(self._events)

    def __getitem__(self, index):
        with self._lock:
            return self._events[index]

    def pop(self, index=0):
        with self._lock:
            return self._events.pop(index)

    def append(self, event):
        with self._lock:
            flag = event[0]
            if flag in ("preview", "results"):
                # Keep only the latest pending sample and result list, even
                # when Colab/browser networking falls behind inference.
                self._events[:] = [item for item in self._events if item[0] != flag]
            self._events.append(event)
        if self.observer is not None:
            self.observer(event)

    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        with self._lock:
            clone._events = copy.deepcopy(self._events, memo)
        return clone


class BatchEvents:
    """Translate a child's local progress into global request progress.

    The producer coalesces consecutive previews/results, so slow network clients
    do not accumulate every sampling preview. The final gallery remains complete.
    """
    def __init__(self, parent, batch):
        self.parent = parent
        self.batch = batch
        self.last_progress = batch.progress(0)

    def append(self, event):
        flag, product = event
        if flag == "preview":
            percentage, title, image = product
            self.last_progress = max(self.last_progress, self.batch.progress(percentage))
            product = (self.last_progress, f"{self.batch.title} · {title}", image)
        elif flag == "results":
            product = (self.parent.results[-INTERMEDIATE_GALLERY_SIZE:] +
                       product[-INTERMEDIATE_GALLERY_SIZE:])[-INTERMEDIATE_GALLERY_SIZE:]
        self.parent.yields.append([flag, product])


def run_batches(parent, make_child, execute, finalize, cleanup):
    """Execute one child at a time, keep all saved file paths on parent.

    make_child must share the output and stop state with parent. finalize runs
    even on failure to preserve already saved images; cleanup releases caches.
    """
    start = getattr(parent, "resume_offset", 0)
    plan = plan_batches(parent.image_number, parent.batch_size, start)
    total_batches = (parent.image_number + parent.batch_size - 1) // parent.batch_size
    parent.batched_results = True
    parent.processing = True
    done = start
    generated = getattr(parent, "resume_generated", 0)
    completed_batches = total_batches if start == parent.image_number else start // parent.batch_size
    status = "running"

    def update():
        parent.batch_summary = dict(
            requested=parent.image_number, size=parent.batch_size,
            batches=total_batches, completed_batches=completed_batches,
            processed=done, generated=generated, status=status)
        if parent.output is not None:
            parent.output.set_batch_progress(**parent.batch_summary)

    try:
        update()
        for batch in plan:
            if parent.last_stop == "stop":
                status = "stopped"
                break
            child = make_child(parent, batch)
            events = BatchEvents(parent, batch)
            child.yields = events
            events.append(["preview", (0, "Iniciando processamento", None)])
            print(f"[IDEAL] {batch.title}", flush=True)
            succeeded = False
            try:
                execute(child)
                succeeded = True
            finally:
                try:
                    # Parent retains partial results even if the child fails.
                    done += child.attempted_base_images
                    generated += child.completed_base_images
                    try:
                        finalize(child, succeeded)
                    finally:
                        parent.results.extend(child.results)
                    if succeeded and parent.last_stop != "stop" and not child.terminal_operation:
                        completed_batches += 1
                        callback = getattr(parent, "checkpoint_batch", None)
                        if callback is not None:
                            callback(batch.offset + batch.size, generated)
                    update()
                finally:
                    cleanup(child)
            terminal = child.terminal_operation
            del child
            if parent.last_stop == "stop":
                status = "stopped"
                break
            if terminal:
                status = "single_operation"
                break
            events.append(["preview", (100, f"Lote concluído · {generated} imagens geradas", None)])
            del events
        else:
            status = "completed"
    except BaseException:
        status = "failed"
        raise
    finally:
        parent.processing = False
        update()
    print(f"[IDEAL] Geração: {status} · {generated}/{parent.image_number} imagens base.", flush=True)
