"""Read-only Linux memory diagnostics for the experimental Colab CPU mode."""
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def read_text(path):
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def parse_counters(text):
    result = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 2:
            try:
                result[fields[0].rstrip(":")] = int(fields[1])
            except ValueError:
                pass
    return result


def read_int(path):
    try:
        value = int(read_text(path).strip())
    except ValueError:
        return None
    # v1 uses a huge sentinel for an unlimited memory limit.
    return value if 0 <= value < (1 << 60) else None


def find_memory_cgroup(proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
    """Find accessible v2/v1 counters using membership, mount info and root fallback."""
    records = []
    for line in read_text(proc / "self/cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, member = fields
        if not controllers:
            records.append((2, member))
        elif "memory" in controllers.split(","):
            records.append((1, member))
    mounts = []
    for line in read_text(proc / "self/mountinfo").splitlines():
        sides = line.split(" - ", 1)
        if len(sides) != 2:
            continue
        left, right = sides[0].split(), sides[1].split()
        if len(left) < 5 or len(right) < 3:
            continue
        if right[0] == "cgroup2":
            mounts.append((2, Path(left[3]), Path(left[4])))
        elif right[0] == "cgroup" and "memory" in right[2].split(","):
            mounts.append((1, Path(left[3]), Path(left[4])))
    for version, member in records + [(2, "/"), (1, "/")]:
        filename = "memory.current" if version == 2 else "memory.usage_in_bytes"
        root = cgroup if version == 2 else cgroup / "memory"
        candidates = []
        for ver, mount_root, mount_path in mounts:
            if ver == version:
                try:
                    candidates.append(mount_path / Path(member).relative_to(mount_root))
                except ValueError:
                    pass
                candidates.append(mount_path)
        candidates.extend([root / member.lstrip("/"), root])
        for path in candidates:
            if (path / filename).is_file():
                return version, path
    return None, None


def memory_snapshot(proc, group, pid=None):
    version, path = group
    mem = parse_counters(read_text(proc / "meminfo"))
    vm = parse_counters(read_text(proc / "vmstat"))
    result = {"host_total_bytes": mem.get("MemTotal", 0) * 1024 or None,
              "host_available_bytes": mem.get("MemAvailable", 0) * 1024 or None,
              "host_oom_kill": vm.get("oom_kill"), "cgroup_version": version}
    if path is not None:
        if version == 2:
            names = ("memory.current", "memory.peak", "memory.max")
            counters = parse_counters(read_text(path / "memory.events"))
        else:
            names = ("memory.usage_in_bytes", "memory.max_usage_in_bytes", "memory.limit_in_bytes")
            counters = parse_counters(read_text(path / "memory.oom_control"))
            fail = read_int(path / "memory.failcnt")
            if fail is not None:
                counters["failcnt"] = fail
        for key, name in zip(("cgroup_current_bytes", "cgroup_peak_bytes", "cgroup_limit_bytes"), names):
            result[key] = read_int(path / name)
        result["cgroup_events"] = counters
    if pid is not None:
        status = parse_counters(read_text(proc / str(pid) / "status"))
        for key, name in (("process_rss_bytes", "VmRSS"), ("process_high_water_bytes", "VmHWM")):
            result[key] = status[name] * 1024 if name in status else None
    return result


def event_deltas(before, after):
    first, last = before.get("cgroup_events", {}), after.get("cgroup_events", {})
    return {key: last[key] - first[key] for key in first.keys() & last.keys()
            if last[key] >= first[key]}


def describe_bytes(value):
    return f"{value / 1024**3:.2f} GiB" if value is not None else "indisponível"


class MemoryMonitor:
    def __init__(self, filename, *, proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
        self.filename = Path(filename)
        self.proc = proc
        self.group = find_memory_cgroup(proc, cgroup)
        self.start_snapshot = memory_snapshot(proc, self.group)
        self.pid = None
        self.process_peak = None
        self.group_peak = None
        self.stop_event = threading.Event()
        self.thread = None
        self.finished = False
        self.file = self.filename.open("x", encoding="utf-8", buffering=1)
        self.emit("inicio", self.start_snapshot)

    def emit(self, kind, data):
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": kind, **data}
        try:
            self.file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.file.flush()
        except OSError:
            pass  # A failing Drive must not interrupt generation.

    def sample(self):
        snap = memory_snapshot(self.proc, self.group, self.pid)
        for attr, keys in (("process_peak", ("process_rss_bytes", "process_high_water_bytes")),
                           ("group_peak", ("cgroup_current_bytes",))):
            values = [v for v in [getattr(self, attr), *(snap.get(k) for k in keys)] if v is not None]
            if values:
                setattr(self, attr, max(values))
        snap["observed_process_peak_bytes"] = self.process_peak
        snap["observed_cgroup_peak_bytes"] = self.group_peak
        return snap

    def start(self, pid):
        self.pid = pid
        self.emit("processo", {"pid": pid})
        def loop():
            next_log = 0.0
            while not self.stop_event.is_set():
                sample = self.sample()
                now = time.monotonic()
                if now >= next_log:
                    self.emit("amostra", sample)
                    next_log = now + 5.0
                self.stop_event.wait(0.2)
        self.thread = threading.Thread(target=loop, daemon=True, name="ideal-memory-monitor")
        self.thread.start()

    def finish(self, code):
        if self.finished:
            return
        self.finished = True
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        end = self.sample()
        deltas = event_deltas(self.start_snapshot, end)
        end.update(exit_code=code, cgroup_event_deltas=deltas, baseline_cgroup_peak_bytes=self.start_snapshot.get("cgroup_peak_bytes"))
        self.emit("fim", end)
        self.file.close()
        lines = [
            "[IDEAL] DIAGNÓSTICO DE MEMÓRIA",
            f"Pico RSS observado do Fooocus: {describe_bytes(self.process_peak)}",
            f"Memória do grupo observada: {describe_bytes(self.group_peak)}",
            f"Limite de RAM do grupo: {describe_bytes(end.get('cgroup_limit_bytes'))}",
            f"Pico do grupo antes/depois: {describe_bytes(self.start_snapshot.get('cgroup_peak_bytes'))} / {describe_bytes(end.get('cgroup_peak_bytes'))}",
            f"Eventos OOM do grupo (variação): {json.dumps(deltas) if deltas else 'indisponíveis'}",
            f"OOM global antes/depois: {self.start_snapshot.get('host_oom_kill')} / {end.get('host_oom_kill')}",
        ]
        if deltas.get("oom_kill", 0) > 0:
            lines.append("Houve processo(s) morto(s) por falta de memória no grupo durante a sessão.")
        elif code == -9:
            lines.append("SIGKILL sem confirmação de OOM nos contadores disponíveis; a causa exata permanece indeterminada.")
        lines.append(f"Diagnóstico: {self.filename}")
        print("\n".join(lines), flush=True)
