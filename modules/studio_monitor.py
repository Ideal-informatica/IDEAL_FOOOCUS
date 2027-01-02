"""Lightweight Studio telemetry with native, non-queued Gradio callbacks."""
import html
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

from modules.studio_store import atomic_json, read_json

GIB = 1024 ** 3
ROOT = Path(__file__).resolve().parent.parent
HARDWARE_INTERVAL = 1.0
PROJECT_INTERVAL = 3.0
STORAGE_INTERVAL = 180.0
TAB_IDS = ("generate", "queue", "profiles", "prompts", "gallery", "loras")


def studio_css():
    return (ROOT / "css/ideal_studio.css").read_text(encoding="utf-8")


def preferred_tab(store):
    try:
        value = read_json(store.root / "config/studio_ui.json").get("tab")
        return value if value in TAB_IDS else "generate"
    except (OSError, ValueError, AttributeError):
        return "generate"


def bind_tab(gr, tab, store, tab_id):
    if tab_id not in TAB_IDS:
        raise ValueError("Aba inválida.")

    def remember(event: gr.SelectData):
        if getattr(event, "selected", True) is not False:
            try:
                atomic_json(store.root / "config/studio_ui.json", {"tab": tab_id})
            except OSError as exc:
                print(f"[IDEAL] Não foi possível memorizar a aba: {exc}", flush=True)
    tab.select(remember, queue=False, show_progress="hidden")


def percent(used, total):
    return min(100, max(0, 100 * used / total)) if total else 0


def hardware_sample(temp_path):
    import psutil
    memory = psutil.virtual_memory()
    process = psutil.Process()
    disk = shutil.disk_usage(temp_path)
    result = dict(cpu=psutil.cpu_percent(interval=.1), ram_used=memory.total-memory.available,
                  ram_total=memory.total, rss=process.memory_info().rss,
                  disk_free=disk.free, disk_total=disk.total, gpu=None,
                  mode=os.environ.get("IDEAL_EXECUTION_MODE", ""))
    if result["mode"] != "CPU":
        try:
            raw = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], text=True,
                                 capture_output=True, timeout=3, check=True).stdout.splitlines()[0]
            name, util, used, total = [x.strip() for x in raw.split(",")]
            result["gpu"] = dict(name=name, util=float(util), used=float(used) * 1024**2,
                                 total=float(total) * 1024**2)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    return result


def project_sample(store):
    jobs = store.jobs()
    pending = [j for j in jobs if j["status"] == "queued"]
    done = [j for j in jobs if j["status"] == "completed"]
    count = sum(j.get("generated", 0) for j in done)
    elapsed = sum(float(j.get("seconds", 0)) for j in done)
    return dict(pending=len(pending), remaining=sum(max(0, j["requested"]-j["next_index"]) for j in pending),
                paused=sum(j["status"] == "paused" for j in jobs), completed=len(done),
                average=elapsed/count if count else None)


def storage_sample(root):
    total, incomplete = 0, False
    def failed(_):
        nonlocal incomplete
        incomplete = True
    for directory, _, filenames in os.walk(root, followlinks=False, onerror=failed):
        for filename in filenames:
            path = Path(directory) / filename
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                incomplete = True
    return dict(bytes=total, incomplete=incomplete)


class StatusMonitor:
    """Independent daemon samplers; render requests never wait for Drive scans."""
    def __init__(self, store, temp_path, active, clock=time.monotonic):
        self.store, self.temp_path, self.active, self.clock = store, temp_path, active, clock
        self.lock = threading.Lock()
        self.data = {}
        self.started = False
        self.last_access = 0
        self.stop = threading.Event()

    def _loop(self, key, sampler, interval):
        while not self.stop.is_set():
            if self.clock() - self.last_access <= 90:
                try:
                    value = sampler()
                    with self.lock:
                        self.data[key] = (value, self.clock(), None)
                except Exception as exc:
                    # Keep last valid value and report stale data, not false zeroes.
                    with self.lock:
                        old, stamp, _ = self.data.get(key, (None, None, None))
                        self.data[key] = (old, stamp, type(exc).__name__)
            if self.stop.wait(interval):
                break

    def snapshot(self):
        self.last_access = self.clock()
        with self.lock:
            if not self.started:
                self.started = True
                for key, sampler, interval in (
                    ("hardware", lambda: hardware_sample(self.temp_path), HARDWARE_INTERVAL),
                    ("project", lambda: project_sample(self.store), PROJECT_INTERVAL),
                    ("storage", lambda: storage_sample(self.store.root), STORAGE_INTERVAL),
                ):
                    threading.Thread(target=self._loop, args=(key, sampler, interval),
                                     name=f"ideal-monitor-{key}", daemon=True).start()
            data = dict(self.data)
        return data, self.active(), self.clock()


def duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "—"
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def eta(active):
    if not active or active.get("stopping"):
        return None
    progress = active["percent"] - active["baseline"]
    elapsed = active["elapsed"]
    if progress < 5 or elapsed < 10 or active["percent"] >= 100:
        return None
    return elapsed * (100-active["percent"]) / progress


def escape(value): return html.escape(str(value), quote=True)


def fmt_gib(value): return f"{value / GIB:.1f}"


def alert(p):
    return "danger" if p >= 90 else "warn" if p >= 75 else ""


def stat(label, value, severity=""):
    return f'<span data-ideal-key="stat:{escape(label)}" class="ideal-stat {severity}">{escape(label)} <b>{escape(value)}</b></span>'


def meter(label, value, p):
    p = min(100, max(0, float(p)))
    return (f'<div data-ideal-key="meter:{escape(label)}" class="ideal-meter-row"><div class="ideal-meter-label"><span>{escape(label)}</span>'
            f'<b>{escape(value)}</b></div><div class="ideal-meter" role="progressbar" aria-valuenow="{p:.0f}" '
            f'aria-label="{escape(label)}" aria-valuemin="0" aria-valuemax="100">'
            f'<div class="ideal-meter-fill {alert(p)}" style="width:{p:.1f}%"></div></div></div>')


def render_status(data, active, now, version):
    hardware, hw_at, hw_err = data.get("hardware", (None,None,None))
    project, q_at, q_err = data.get("project", (None,None,None))
    storage, st_at, st_err = data.get("storage", (None,None,None))
    stats, details, warnings = [], [], []
    if active:
        state = ("Encerrando" if active.get("stop_action") == "cancel" else "Pausando") if active.get("stopping") else "Gerando"
    else:
        state = "Aguardando" if project and project["pending"] else "Disponível"
    stats.append(f'<span data-ideal-key="state" class="ideal-state">● {state}</span>')
    if hardware:
        gpu = hardware["gpu"]
        mode = hardware["mode"] or ("GPU" if gpu else "CPU / GPU indisponível")
        stats.append(stat("Modo", mode))
        cpu, rp = hardware["cpu"], percent(hardware["ram_used"],hardware["ram_total"])
        ram = fmt_gib(hardware["ram_used"]) + "/" + fmt_gib(hardware["ram_total"]) + " GiB"
        stats.extend([stat("CPU", f"{cpu:.0f}%",alert(cpu)), stat("RAM",ram,alert(rp))])
        details.extend([meter("CPU",f"{cpu:.0f}%",cpu),meter("RAM",ram,rp),
                        stat("RAM Fooocus",fmt_gib(hardware["rss"])+" GiB"),
                        stat("Disco local livre",fmt_gib(hardware["disk_free"])+" GiB")])
        if rp >= 90: warnings.append("RAM acima de 90%")
        if gpu:
            vp = percent(gpu["used"],gpu["total"])
            vram = fmt_gib(gpu["used"])+"/"+fmt_gib(gpu["total"])+" GiB"
            stats.extend([stat(gpu["name"],f'{gpu["util"]:.0f}%'),stat("VRAM",vram,alert(vp))])
            details.extend([meter("GPU",f'{gpu["util"]:.0f}%',gpu["util"]),meter("VRAM",vram,vp)])
            if vp >= 90: warnings.append("VRAM acima de 90% (uso alto pode ser normal)")
        elif mode == "GPU":
            stats.append(stat("GPU","Sem leitura"))
    else:
        stats.append(stat("Recursos","Coletando…"))
    if project:
        stats.append(stat("Fila",project["pending"]))
        details.extend([stat("Imagens na fila",project["remaining"]),stat("Pausados",project["paused"]),
                        stat("Concluídos",project["completed"]),stat("Tempo médio/imagem",duration(project["average"]))])
    else:
        stats.append(stat("Fila","—"))
    if storage:
        used = storage["bytes"]/1e9
        stat_label = f'{used:.1f} GB' + (" (parcial)" if storage["incomplete"] else "")
        stats.append(stat("Projeto",stat_label, "warn" if used >= 24 else ""))
        details.append(stat("Projeto no Drive (não é cota)",stat_label))
        if used >= 24: warnings.append("Projeto acima de 24 GB; confira a sua cota")
    for label, stamp, error, max_age in (("Recursos",hw_at,hw_err,20),
                                     ("Fila",q_at,q_err,35),("Projeto",st_at,st_err,420)):
        if error or (stamp is not None and now-stamp > max_age):
            warnings.append(label+" desatualizado")
    if active:
        p = max(0,min(100,active["percent"]))
        # Work counts are confirmed checkpoints; percent includes current sampling.
        phase = escape(active.get("phase", ""))
        progress = (f'<div class="ideal-progress"><span class="ideal-phase" title="{phase}">{phase}</span>'
                    f'<div class="ideal-meter" role="progressbar" aria-label="Progresso global" aria-valuenow="{p:.0f}" '
                    f'aria-valuemin="0" aria-valuemax="100"><div class="ideal-meter-fill" style="width:{p:.1f}%"></div></div>'
                    f'<b>{p:.0f}%</b><span>{active["processed"]}/{active["requested"]}</span>'
                    f'<span>{duration(active["elapsed"])}</span><span>ETA {duration(eta(active))}</span></div>')
        details.extend([stat("Trabalho",active["title"]),stat("Imagens base salvas",active["generated"]),
                        stat("Tempo da tentativa",duration(active["elapsed"])), stat("Restante (estimativa)",duration(eta(active)))])
    else:
        progress = ""
    queue_count = str(project["pending"]) if project is not None else ""
    warning = '<div class="ideal-telemetry-message">'+escape(" · ".join(warnings))+'</div>' if warnings else ""
    return (f'<section data-ideal-revision="{uuid4().hex}" data-ideal-queue="{queue_count}">'
            f'<div class="ideal-stats">{"".join(stats)}{stat("IDEAL", "v"+version)}</div>{progress}{warning}'
            f'<div class="ideal-details">{"".join(details)}</div></section>')


def build_monitor(gr, root, worker, config, version):
    monitor = StatusMonitor(worker.project_store(), config.temp_path, worker.active_status)
    gr.HTML("", elem_id="ideal-footer-spacer")
    with gr.Column(elem_id="ideal-statusbar"):
        token = gr.State(None)
        controls = gr.State((False, False))
        initial_markup = render_status({}, None, time.monotonic(), version)
        # The visible component is never a Gradio callback result. Gradio can
        # replace its hidden transport while the browser patches the stable UI.
        gr.HTML(initial_markup, elem_id="ideal-monitor-html")
        output = gr.HTML(initial_markup, elem_id="ideal-monitor-transport")
        with gr.Row(elem_id="ideal-status-actions"):
            refresh = gr.Button("Atualizar", elem_id="ideal-refresh", size="sm", scale=0, min_width=0)
            details = gr.Button("Detalhes", elem_id="ideal-details-toggle", size="sm", scale=0, min_width=0)
            pause = gr.Button("Pausar atual", interactive=False, elem_id="ideal-pause", size="sm", scale=0, min_width=0)
            end = gr.Button("Encerrar atual", interactive=False, elem_id="ideal-end", size="sm", scale=0, min_width=0)
            message = gr.Markdown("", elem_id="ideal-action-result")
        def refresh_status(previous_controls):
            data, active, now = monitor.snapshot()
            stopping = bool(active and active.get("stopping"))
            current = (bool(active and active["job_id"] and not stopping),
                       bool(active and active.get("stop_action") != "cancel"))
            previous = previous_controls or (False, False)
            # Do not re-render interactive controls on every monitor tick.
            updates = [gr.update(interactive=value) if value != old else gr.update()
                       for value, old in zip(current, previous)]
            return (render_status(data, active, now, version),
                    active["token"] if active else None, current, *updates)
        def action(expected, kind):
            try:
                return worker.active_action(expected, kind)
            except (OSError, ValueError, RuntimeError) as exc:
                return "Não foi possível controlar o trabalho: " + str(exc)
        refresh.click(refresh_status, inputs=[controls], outputs=[output, token, controls, pause, end], queue=False, show_progress="hidden")
        pause.click(lambda expected: action(expected, "pause"), token, message, queue=False, show_progress="hidden")
        end.click(lambda expected: action(expected, "cancel"), token, message, queue=False, show_progress="hidden")
        root.load(None, _js=(ROOT / "javascript/ideal_studio.js").read_text(encoding="utf-8"),
                  queue=False, show_progress="hidden")
    return monitor
