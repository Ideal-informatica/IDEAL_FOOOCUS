"""Files shared by the persisted images of a single Generate request."""

import json
import html
import os
import re
import time
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from modules.flags import OutputFormat


TIMEZONE = 'America/Sao_Paulo'
try:
    SAO_PAULO = ZoneInfo(TIMEZONE)
except ZoneInfoNotFoundError:
    # Some Windows installations have no IANA time zone database.
    SAO_PAULO = timezone(timedelta(hours=-3))


def replace_text(path: Path, text: str):
    """Keep the previous complete index while writing an additional image."""
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(text, encoding='utf-8')
    os.replace(temporary, path)


class GenerationOutput:
    """Owned by one AsyncTask. Never change the global output path."""

    def __init__(self, root, prompt, negative_prompt, *, created_at=None, archive_root=None):
        started = (created_at or datetime.now(SAO_PAULO)).astimezone(SAO_PAULO)
        day = started.strftime('Dia=%d-%m-%Y')
        stamp = started.strftime('hora=%H-%M-%S')
        root = Path(root).absolute()
        root.mkdir(parents=True, exist_ok=True)
        prompts_root = archive_root if archive_root is not None else os.environ.get('IDEAL_PROMPTS_PATH')
        archive = Path(prompts_root).absolute() if prompts_root else None
        if archive is not None and archive.resolve() == root.resolve():
            archive = None  # The regular output already contains these files.
        # The day directory is shared, but every job reserves a unique time directory.
        day_root = root / day
        day_root.mkdir(parents=True, exist_ok=True)
        if archive is not None:
            (archive / day).mkdir(parents=True, exist_ok=True)
        self.prompt_folder = None
        for number in count(1):
            relative = Path(day) / (stamp if number == 1 else f'{stamp}_{number:02d}')
            folder = root / relative
            try:
                folder.mkdir()
            except FileExistsError:
                continue
            if archive is not None:
                prompt_folder = archive / relative
                try:
                    prompt_folder.mkdir()
                except FileExistsError:
                    folder.rmdir()  # Only the empty directory just reserved by this task.
                    continue
                self.prompt_folder = prompt_folder
            self.folder = folder
            self.relative_folder = relative
            break

        self.images = []
        self.batch_progress = None
        self.html_entries = ''
        self.created_at = started.isoformat(timespec='seconds')
        self.started_monotonic = time.monotonic()
        mode = os.environ.get('IDEAL_EXECUTION_MODE')
        self.execution_mode = mode if mode in ('CPU', 'GPU') else None
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        (self.folder / 'prompt.txt').write_text(
            f'Prompt positivo\n{prompt}\n\nPrompt negativo\n{negative_prompt}\n', encoding='utf-8')
        if self.prompt_folder is not None:
            replace_text(self.prompt_folder / 'prompt.txt', (self.folder / 'prompt.txt').read_text(encoding='utf-8'))
        self._save_metadata()

    @property
    def history_path(self):
        return self.folder / 'log.html'

    @classmethod
    def resume(cls, root, relative, archive_root=None):
        root = Path(root).resolve()
        directory = (root / relative).resolve()
        if not directory.is_relative_to(root) or not directory.is_dir():
            raise ValueError("Pasta de recuperação inválida.")
        data = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        self = cls.__new__(cls)
        self.folder, self.relative_folder = directory, directory.relative_to(root)
        prompts = archive_root if archive_root is not None else os.environ.get('IDEAL_PROMPTS_PATH')
        self.prompt_folder = (Path(prompts).resolve() / self.relative_folder) if prompts else None
        if self.prompt_folder == directory:
            self.prompt_folder = None
        if self.prompt_folder is not None:
            self.prompt_folder.mkdir(parents=True, exist_ok=True)
        self.images = [entry for entry in data.get('images', [])
                       if isinstance(entry.get('filename'), str)
                       and re.fullmatch(r'imagem_\d+\.(png|jpeg|webp)', entry['filename'])
                       and (directory / entry['filename']).is_file()]
        self.created_at = data['created_at']
        previous_elapsed = max((i.get('elapsed_seconds_since_request', 0) for i in self.images), default=0)
        self.started_monotonic = time.monotonic() - previous_elapsed
        self.execution_mode = data.get('execution_mode')
        self.prompt, self.negative_prompt = data['prompt'], data['negative_prompt']
        self.batch_progress = data.get('batch_progress')
        self.html_entries = ''
        if self.history_path.is_file():
            parts = self.history_path.read_text(encoding='utf-8').split('<!--fooocus-log-split-->')
            if len(parts) == 3:
                self.html_entries = parts[1]
        # A crash between the metadata commit and the history write must not
        # hide files which were already committed.
        for entry in self.images:
            filename = entry['filename']
            tag = filename.replace('.', '_')
            if f'id="{tag}"' not in self.html_entries:
                escaped = html.escape(filename)
                params = html.escape(json.dumps(entry.get('parameters', {}), ensure_ascii=False))
                self.html_entries += (f'<div id="{tag}"><a href="{escaped}"><img src="{escaped}" '
                                      f'loading="lazy" width="240"></a><p>{escaped}</p><pre>{params}</pre></div>')
        return self

    def next_image(self, extension):
        if extension not in OutputFormat.list():
            raise ValueError(f'Unsupported output format: {extension}')
        # Never overwrite a file that reached disk before a VM was terminated
        # but whose metadata did not yet reach Drive.
        index = len(self.images) + 1
        if self.images:
            index = max(index, max(int(e['filename'].split('_')[1].split('.')[0]) for e in self.images) + 1)
        while any((self.folder / f'imagem_{index:03d}.{ext}').exists() for ext in OutputFormat.list()):
            index += 1
        return self.folder / f'imagem_{index:03d}.{extension}'

    def record_image(self, filename, metadata, task):
        entry = dict(filename=filename, parameters={key: value for _, key, value in metadata})
        if self.execution_mode is not None:
            entry['elapsed_seconds_since_request'] = round(time.monotonic() - self.started_monotonic, 3)
        if task is not None:
            for key in ('positive', 'negative', 'generation_slot', 'generation_phase'):
                if key in task:
                    entry[key] = task[key]
        self.images.append(entry)
        self._save_metadata()

    def set_batch_progress(self, **progress):
        self.batch_progress = progress
        self._save_metadata()

    def _save_metadata(self):
        data = dict(created_at=self.created_at, timezone=TIMEZONE, prompt=self.prompt,
                    negative_prompt=self.negative_prompt, images=self.images)
        if self.execution_mode is not None:
            data['execution_mode'] = self.execution_mode
        if self.batch_progress is not None:
            data['batch_progress'] = self.batch_progress
        payload = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
        replace_text(self.folder / 'metadata.json', payload)
        if self.prompt_folder is not None:
            replace_text(self.prompt_folder / 'metadata.json', payload)
