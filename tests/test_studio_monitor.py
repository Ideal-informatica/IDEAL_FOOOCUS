import ast
import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules.batch_generation import EventBuffer
from modules.studio_store import ProjectStore, atomic_json
from modules.studio_monitor import (StatusMonitor, project_sample, storage_sample, render_status,
                                    eta, preferred_tab, bind_tab, build_monitor, studio_css)


class TestStudioMonitor(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ProjectStore(Path(self.temp.name))

    def test_project_summary_counts_only_queued_and_completed(self):
        first = self.store.enqueue(["a"], {}, 30, 5)
        second = self.store.enqueue(["b"], {}, 50, 5)
        third = self.store.enqueue(["c"], {}, 10, 5)
        self.store.change(second["id"], status="paused", next_index=15)
        self.store.change(third["id"], status="completed", generated=10, seconds=200)
        data = project_sample(self.store)
        self.assertEqual(data, dict(pending=1, remaining=30, paused=1, completed=1, average=20))

    def test_disk_size_skips_symlink_and_preference_survives_new_session(self):
        (self.store.root / "asset").write_bytes(b"12345")
        (self.store.root / "alias").symlink_to(self.store.root / "asset")
        self.assertEqual(storage_sample(self.store.root)["bytes"], 5)
        self.assertEqual(preferred_tab(self.store), "generate")
        tab = Mock()
        gr = SimpleNamespace(SelectData=SimpleNamespace)
        bind_tab(gr, tab, self.store, "gallery")
        callback = tab.select.call_args.args[0]
        callback(SimpleNamespace(selected=False))
        self.assertEqual(preferred_tab(self.store), "generate")
        callback(SimpleNamespace(selected=True))
        self.assertEqual(preferred_tab(ProjectStore(self.store.root)), "gallery")
        atomic_json(self.store.root / "config/studio_ui.json", {"tab":"invalid"})
        self.assertEqual(preferred_tab(self.store), "generate")

    def test_eta_and_safe_html_uses_real_values(self):
        active = dict(token="a", job_id="a", title="<script>test</script>", percent=50,
                      baseline=25, elapsed=100, processed=5, requested=10, generated=5, phase="<img>", stopping=False)
        self.assertEqual(eta(active), 200)
        data = {"hardware": (dict(cpu=20, ram_used=95, ram_total=100, rss=25,
                 disk_free=40, disk_total=100, gpu=None, mode="CPU"), 10, None),
                "project": (dict(pending=3, remaining=100, paused=1, completed=2, average=12),10,None),
                "storage": (dict(bytes=25_000_000_000, incomplete=False),10,None)}
        markup = render_status(data,active,15,"2.6.1")
        for value in ('data-ideal-queue="3"', "50%", "5/10", "00:03:20", "RAM acima de 90%",
                      "25.0 GB", "&lt;script&gt;", "&lt;img&gt;", "v2.6.1", "CPU"):
            self.assertIn(value,markup)
        self.assertNotIn("<script>",markup)
        self.assertNotIn("<img>",markup)
        self.assertIsNone(eta({**active,"stopping":True}))
        self.assertIsNone(eta({**active,"percent":26}))

    def test_monitor_collects_independently_and_returns_cache(self):
        monitor = StatusMonitor(self.store,self.temp.name,lambda:None)
        self.addCleanup(monitor.stop.set)
        started = time.monotonic()
        monitor.snapshot()
        self.assertLess(time.monotonic()-started, 1)
        deadline = time.monotonic()+4
        while "hardware" not in monitor.data and time.monotonic()<deadline:
            time.sleep(.02)
        self.assertIn("hardware", monitor.data)
        self.assertTrue(monitor.started)
        self.assertIsNone(monitor.snapshot()[1])

    def test_recovery_respects_persisted_pause_cancel_intent(self):
        a = self.store.enqueue(["a"],{},20,5)
        b = self.store.enqueue(["b"],{},20,5)
        c = self.store.enqueue(["c"],{},20,5)
        self.assertTrue(self.store.acquire_worker())
        self.store.change(a["id"],status="running",requested_action="pause")
        self.store.change(b["id"],status="running",requested_action="cancel")
        self.store.change(c["id"],status="running")
        atomic_json(self.store.lease / "owner.json", {"token":self.store.token,"heartbeat":time.time()-130})
        new = ProjectStore(self.store.root)
        self.assertTrue(new.acquire_worker())
        self.assertEqual([new.job(j["id"])["status"] for j in [a,b,c]],["paused","cancelled","queued"])
        new.action(a["id"],"resume")
        self.assertIsNone(new.job(a["id"])["requested_action"])
        new.release_worker()

    def test_live_worker_progress_and_stale_click_guard(self):
        # Execute the actual small worker functions without importing Torch.
        tree = ast.parse(Path("modules/async_worker.py").read_text())
        selected = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in
                    ("begin_live_status","active_status","active_action")]
        import threading, uuid
        action = Mock(return_value="ok")
        scope = dict(time=time,uuid=uuid,batch_generation=SimpleNamespace(EventBuffer=EventBuffer),
                     _queue_lock=threading.RLock(),queue_action=action)
        exec(compile(ast.Module(body=selected,type_ignores=[]),"worker","exec"),scope)
        task = SimpleNamespace(image_number=10,yields=EventBuffer(),last_stop=False,stop_action=None,
                               queue_job_id="job",batch_summary=None)
        job = dict(id="job",requested=10,next_index=3,generated=3,title="Ensaio",attempts=2)
        scope["begin_live_status"](task,job)
        scope["_active_task"]=task
        task.yields.append(["preview",(42,"Preparando",None)])
        status = scope["active_status"]()
        self.assertEqual((status["percent"],status["processed"],status["token"]),(42,3,"job:2"))
        scope["active_action"]("job:1","cancel")
        action.assert_not_called()
        self.assertEqual(scope["active_action"]("job:2","pause"),"ok")
        action.assert_called_once_with("job","pause")
        task.yields.append(["preview",(10,"Anterior",None)])
        self.assertEqual(scope["active_status"]()["percent"],42)

    def test_css_and_js_scope_to_top_navigation_and_footer(self):
        css = studio_css()
        self.assertIn("#ideal-tabs > .tab-nav",css)
        self.assertIn("position: sticky",css)
        self.assertIn("#ideal-statusbar",css)
        self.assertIn("position: fixed",css)
        self.assertIn("#ideal-footer-spacer",css)
        js = Path("javascript/ideal_studio.js").read_text()
        self.assertIn("setInterval(tick, 1000)", js)
        self.assertIn("data-ideal-key", render_status({}, None, 0, "2.6.2"))
        self.assertIn("#ideal-monitor-transport", css)
        self.assertIn("patchNode(target, source)", js)
        self.assertIn("footer.scrollTop = scroll", js)

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio unavailable")
    def test_build_native_gradio_blocks_no_gpu(self):
        import gradio as gr
        from modules.studio_ui import build_studio
        worker = SimpleNamespace(project_store=lambda:self.store, active_status=lambda:None)
        config = SimpleNamespace(temp_path=self.temp.name,lora_filenames=[],default_max_image_number=500)
        with gr.Blocks(css=studio_css()) as root:
            with gr.Tabs(selected="generate",elem_id="ideal-tabs"):
                with gr.Tab("Gerar",id="generate",elem_id="ideal-tab-generate") as generate:
                    prompt = gr.Textbox()
                    negative = gr.Textbox()
                    loras = [gr.Checkbox(), gr.Dropdown(choices=["None"],value="None"), gr.Number()]
                bind_tab(gr,generate,self.store,"generate")
                build_studio(gr,root,worker,[prompt,negative]+loras,{},{"prompt":prompt,"negative":negative},
                            loras,config,SimpleNamespace(),2**63-1,
                            tab_callback=lambda tab,key:bind_tab(gr,tab,self.store,key))
            monitor = build_monitor(gr,root,worker,config,"2.6.1")
        self.addCleanup(monitor.stop.set)
        spec = root.get_config_file()
        ids = [c.get("props",{}).get("elem_id") for c in spec["components"]]
        for key in ("ideal-tabs","ideal-tab-generate","ideal-tab-queue","ideal-tab-profiles",
                    "ideal-tab-prompts","ideal-tab-gallery","ideal-tab-loras","ideal-statusbar"):
            self.assertIn(key,ids)
        refresh_id = next(c["id"] for c in spec["components"] if c.get("props",{}).get("elem_id")=="ideal-refresh")
        dep = next(d for d in spec["dependencies"] if refresh_id in d.get("targets",[]))
        self.assertIs(dep["queue"], False)
        visible_id = next(c["id"] for c in spec["components"] if c.get("props",{}).get("elem_id")=="ideal-monitor-html")
        transport_id = next(c["id"] for c in spec["components"] if c.get("props",{}).get("elem_id")=="ideal-monitor-transport")
        self.assertIn(transport_id, dep["outputs"])
        self.assertNotIn(visible_id, dep["outputs"])


if __name__ == "__main__":
    unittest.main()
