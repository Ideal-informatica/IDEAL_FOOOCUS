import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from colab_diagnostics import (MemoryMonitor, event_deltas, find_memory_cgroup,
                               memory_snapshot, read_int)


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.proc = self.root / "proc"
        self.cg = self.root / "cgroup"
        (self.proc / "self").mkdir(parents=True)
        (self.proc / "123").mkdir()
        (self.proc / "meminfo").write_text("MemTotal: 13000000 kB\nMemAvailable: 2000000 kB\n")
        (self.proc / "vmstat").write_text("oom_kill 2\n")
        (self.proc / "123/status").write_text("VmRSS: 8000000 kB\nVmHWM: 11000000 kB\n")

    def v2(self):
        path = self.cg / "session"
        path.mkdir(parents=True)
        (self.proc / "self/cgroup").write_text("0::/session\n")
        for key, value in {"memory.current": 10000000000, "memory.max": 13000000000,
                           "memory.peak": 11000000000, "memory.events": "oom 0\noom_kill 0\nmax 1\n"}.items():
            (path / key).write_text(str(value))
        return path

    def test_v2_nested_group_and_oom_counter(self):
        path = self.v2()
        group = find_memory_cgroup(self.proc, self.cg)
        self.assertEqual(group, (2, path))
        first = memory_snapshot(self.proc, group, 123)
        self.assertEqual(first["process_high_water_bytes"], 11000000 * 1024)
        self.assertEqual(first["cgroup_limit_bytes"], 13000000000)
        (path / "memory.events").write_text("oom 1\noom_kill 1\nmax 9\n")
        last = memory_snapshot(self.proc, group)
        self.assertEqual(event_deltas(first, last), {"oom": 1, "oom_kill": 1, "max": 8})

    def test_v1_group_and_unlimited_sentinel(self):
        path = self.cg / "memory"
        path.mkdir(parents=True)
        (self.proc / "self/cgroup").write_text("4:memory:/\n")
        (path / "memory.usage_in_bytes").write_text("9000000000")
        (path / "memory.max_usage_in_bytes").write_text("11000000000")
        (path / "memory.limit_in_bytes").write_text(str(2**63 - 4096))
        (path / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 3\n")
        (path / "memory.failcnt").write_text("8")
        self.assertEqual(find_memory_cgroup(self.proc, self.cg), (1, path))
        snap = memory_snapshot(self.proc, (1, path))
        self.assertIsNone(snap["cgroup_limit_bytes"])
        self.assertEqual(snap["cgroup_events"]["failcnt"], 8)
        self.assertEqual(snap["cgroup_events"]["oom_kill"], 3)

    def test_monitor_persists_summary_after_child_disappears(self):
        path = self.v2()
        log = self.root / "diagnostico.jsonl"
        monitor = MemoryMonitor(log, proc=self.proc, cgroup=self.cg)
        monitor.pid = 123
        monitor.sample()
        (self.proc / "123/status").unlink()
        (path / "memory.events").write_text("oom 1\noom_kill 1\nmax 9\n")
        with redirect_stdout(io.StringIO()) as output:
            monitor.finish(-9)
            monitor.finish(-9)
        self.assertIn("falta de memória", output.getvalue())
        lines = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(len([l for l in lines if l["event"] == "fim"]), 1)
        self.assertEqual(lines[-1]["observed_process_peak_bytes"], 11000000 * 1024)
        self.assertEqual(lines[-1]["exit_code"], -9)
        self.assertEqual(lines[-1]["cgroup_event_deltas"]["oom_kill"], 1)

    def test_no_cgroup_does_not_claim_oom(self):
        log = self.root / "diagnostico.jsonl"
        monitor = MemoryMonitor(log, proc=self.proc, cgroup=self.cg)
        with redirect_stdout(io.StringIO()) as output:
            monitor.finish(-9)
        self.assertIn("causa exata permanece indeterminada", output.getvalue())
        self.assertIn("indisponível", output.getvalue())
