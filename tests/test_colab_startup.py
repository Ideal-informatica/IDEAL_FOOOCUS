import ast
import http.client
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from colab_launcher import local_proxy_exceptions
from modules import colab_startup

URL = "http://127.0.0.1:7869/"


class FakeTime:
    now = 0.0

    def clock(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class TestColabStartup(unittest.TestCase):
    def wait(self, probe, seconds=10):
        fake = FakeTime()
        return colab_startup.wait_for_local_server(
            URL, wait_seconds=seconds, probe=probe,
            clock=fake.clock, sleep=fake.sleep)

    def test_timeout_and_connection_error_retry(self):
        probe = Mock(side_effect=[TimeoutError("slow"), ConnectionRefusedError(), 503, 200])
        self.assertTrue(self.wait(probe))
        self.assertEqual(probe.call_count, 4)

    def test_never_claim_ready_when_timed_out(self):
        probe = Mock(side_effect=TimeoutError("slow"))
        with self.assertRaisesRegex(RuntimeError, "não respondeu em 3s.*TimeoutError"):
            self.wait(probe, 3)
        self.assertEqual(probe.call_count, 3)
        self.assertLessEqual(probe.call_args.args[1], 1)

    def test_auth_status_codes_are_ready(self):
        for code in (401, 302):
            self.assertTrue(self.wait(Mock(return_value=code)))

    def test_invalid_http_status_does_not_succeed(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            self.wait(Mock(return_value=500), 2)

    def test_head_uses_direct_http_connection_and_closes_on_failure(self):
        with patch.object(http.client, "HTTPConnection") as cls:
            conn = cls.return_value
            conn.getresponse.return_value.status = 200
            self.assertEqual(colab_startup.local_head(URL, 8), 200)
            cls.assert_called_once_with("127.0.0.1", 7869, timeout=8)
            conn.request.assert_called_once_with("HEAD", "/")
            conn.close.assert_called_once()
            conn.reset_mock()
            conn.getresponse.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                colab_startup.local_head(URL, 8)
            conn.close.assert_called_once()

    def test_patch_does_not_touch_external_or_https_checks(self):
        original = Mock(return_value=False)
        networking = SimpleNamespace(url_ok=original)
        colab_startup.install_readiness_check(networking)
        with patch.object(colab_startup, "wait_for_local_server", return_value=True) as local:
            self.assertTrue(networking.url_ok(URL))
            local.assert_called_once_with(URL)
            self.assertFalse(networking.url_ok("https://example.com/"))
            original.assert_called_once_with("https://example.com/")

    def test_https_pinning_is_restricted_to_loopback(self):
        original = Mock(return_value=False)
        networking = SimpleNamespace(url_ok=original)
        probe = Mock(return_value=200)
        with patch.object(colab_startup, "pin_https_head", return_value=probe):
            colab_startup.install_readiness_check(networking, "origin.pem")
        with patch.object(colab_startup, "wait_for_local_server", return_value=True) as local:
            self.assertTrue(networking.url_ok("https://127.0.0.1:7860/"))
            local.assert_called_once_with("https://127.0.0.1:7860/", probe=probe)
            self.assertFalse(networking.url_ok("https://example.com/"))
            original.assert_called_once_with("https://example.com/")

    def test_no_proxy_preserves_existing_entries(self):
        env = {"NO_PROXY": "myserver,127.0.0.1", "no_proxy": "myserver,internal"}
        local_proxy_exceptions(env)
        self.assertEqual(env["NO_PROXY"], env["no_proxy"])
        self.assertEqual(set(env["NO_PROXY"].split(",")),
                         {"myserver", "internal", "127.0.0.1", "localhost", "::1"})

    def test_worker_start_order(self):
        # Execute the actual footer without importing torch or Gradio.
        tree = ast.parse(Path("webui.py").read_text())
        index = next(i for i, n in enumerate(tree.body)
                     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                     and n.targets[0].id == "colab_startup")
        footer = tree.body[index:]
        events = []
        root = SimpleNamespace(launch=lambda **kw: events.append(("launch", kw["prevent_thread_lock"])),
                               block_thread=lambda: events.append(("block", None)))
        fake_networking = SimpleNamespace(url_ok=lambda _: True)
        fake_gradio = SimpleNamespace(networking=fake_networking)
        import sys
        env = dict(os.environ)
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, {"gradio": fake_gradio}):
                os.environ["IDEAL_COLAB_STARTUP"] = "1" if enabled else "0"
                events.clear()
                scope = dict(os=os, shared=SimpleNamespace(gradio_root=root),
                             worker=SimpleNamespace(start_worker=lambda: events.append(("worker", None))),
                             args_manager=SimpleNamespace(args=SimpleNamespace(in_browser=False, listen=None, port=None, share=True)),
                             auth_enabled=False, check_auth=None, constants=SimpleNamespace(AUTH_FILENAME="auth.json"),
                             modules=SimpleNamespace(config=SimpleNamespace(path_outputs="outputs")))
                exec(compile(ast.Module(body=footer, type_ignores=[]), "webui.py", "exec"), scope)
                expected = [("launch", enabled)]
                if enabled:
                    expected.extend([("worker", None), ("block", None)])
                self.assertEqual(events, expected)

    def test_worker_autostart_unchanged_outside_colab(self):
        tree = ast.parse(Path("modules/async_worker.py").read_text())
        footer = tree.body[-2:]
        self.assertIsInstance(footer[0], ast.FunctionDef)
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch.dict(os.environ, {"IDEAL_COLAB_STARTUP": "1" if enabled else "0"}):
                thread = Mock()
                scope = dict(os=os, threading=SimpleNamespace(Thread=thread), worker=Mock())
                exec(compile(ast.Module(body=footer, type_ignores=[]), "worker.py", "exec"), scope)
                self.assertEqual(thread.call_count, 0 if enabled else 1)
