"""Exercise Studio's event callbacks without importing Gradio or PyTorch."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from modules.studio_store import ProjectStore
from modules.studio_ui import build_studio


class Component:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.events = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def click(self, fn, inputs=None, outputs=None, **kwargs):
        self.events["click"] = fn

    def change(self, fn, inputs=None, outputs=None, **kwargs):
        self.events["change"] = fn

    def load(self, fn, inputs=None, outputs=None, **kwargs):
        self.events.setdefault("load", []).append(fn)


class FakeGradio:
    Error = ValueError

    def __init__(self):
        self.items = []

    def __getattr__(self, name):
        def component(*args, **kwargs):
            if name == "Dropdown":
                assert all(isinstance(x, str) for x in kwargs.get("choices", []))
            result = Component(*args, **kwargs)
            self.items.append(result)
            return result
        return component

    @staticmethod
    def update(**kwargs):
        assert all(isinstance(x, str) for x in kwargs.get("choices", []))
        return kwargs

    def get(self, name):
        return next(x for x in self.items if x.args and x.args[0] == name)


class TestStudioUI(unittest.TestCase):
    def test_profile_queue_callbacks_use_real_input_indices_and_string_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ProjectStore(tmp)
            gr = FakeGradio()
            fields = {name: i for i, name in enumerate(("prompt", "negative", "image_number", "seed", "base_model",
                       "styles", "input_checkbox", "current_tab", "mix_vary", "mix_inpaint", "debug_cn",
                       "debug_inpaint", "ip_image", "ip_type", "ip_stop", "ip_weight"))}
            fields["lora_indices"] = [16,17,18]
            args = ["original", "neg", 1, "123", "realistic.safetensors", ["Fooocus V2"], False,
                    "uov", True, True, True, True, None, "ImagePrompt", .5, .6, True, "film.safetensors", .7]
            signature = {"version": 1}
            class Worker:
                project_store = staticmethod(lambda: store)
                settings_signature = staticmethod(lambda: signature)
                AsyncTask = staticmethod(lambda values, defer_output: None)

                @staticmethod
                def enqueue_args(values, title="", profile=None):
                    return store.enqueue(values, signature, values[2], 5, title=title, profile=profile), None

                @staticmethod
                def queue_action(job, action):
                    return store.action(job, action)["status"]

            controls = [Component() for _ in args]
            config = SimpleNamespace(default_max_image_number=500, lora_filenames=["film.safetensors"], temp_path=tmp)
            build_studio(gr, Component(), Worker, controls, fields, {"prompt": controls[0], "negative": controls[1]},
                         controls[-3:], config, SimpleNamespace(cn_ip_face="FaceSwap"), 2**63-1)
            ref = np.zeros((2, 2, 3), dtype=np.uint8)
            result = gr.get("Salvar perfil e configurações atuais").events["click"](
                None, "Ana · brasileira", "identidade fixa", "neg fixo", ref, .87, .72, *args)
            profile_choice = result[2]["value"]
            self.assertIn("Ana · brasileira", profile_choice)
            self.assertIsInstance(profile_choice, str)
            status, rows, dropdown = gr.get("Adicionar à fila").events["click"](
                'prompt,negative_prompt,images,seed\nPraia,desfoque,15,101\nCafé,,20,202',
                10, profile_choice, False, *args)
            self.assertIn("35 imagens", status)
            jobs = store.jobs()
            self.assertEqual([j["requested"] for j in jobs], [15,20])
            restored = store.load_inputs(jobs[0]["id"], signature)
            self.assertEqual(restored[:5], ["identidade fixa, Praia", "neg fixo, desfoque", 15, "101", "realistic.safetensors"])
            self.assertEqual(restored[6:12], [True,"ip",False,False,False,False])
            np.testing.assert_array_equal(restored[12],ref)
            self.assertEqual(restored[13:16],["FaceSwap",.87,.72])
            view = gr.get("Pausar").events["click"](dropdown["choices"][-1])
            self.assertEqual(store.job(jobs[0]["id"])["status"],"paused")
            self.assertIn("Pausado",view[2]["value"])
            gr.get("Retomar").events["click"](view[2]["value"])
            self.assertEqual(store.job(jobs[0]["id"])["status"],"queued")

    def test_prompt_and_lora_callbacks_keep_selection_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ProjectStore(tmp)
            gr = FakeGradio()
            worker = SimpleNamespace(project_store=lambda:store)
            config = SimpleNamespace(default_max_image_number=500, lora_filenames=["film.safetensors"], temp_path=tmp)
            build_studio(gr, Component(), worker, [], {}, {"prompt":Component(),"negative":Component()},
                         [Component()]*3, config, SimpleNamespace(), 2**63-1)
            # Buttons with duplicate labels are intentionally ordered in tabs.
            prompt_save = gr.get("Salvar").events["click"]
            selected = prompt_save(None, "Retrato", "positive", "negative")[0]["value"]
            selected = prompt_save(selected, "Retrato atualizado", "updated", "negative")[0]["value"]
            self.assertEqual(len(store.prompts()),1)
            apply_buttons = [c for c in gr.items if c.args and c.args[0] == "Aplicar no Fooocus"]
            self.assertEqual(apply_buttons[0].events["click"](selected),("updated","negative"))
            collection = gr.get("Salvar LoRAs atuais").events["click"]("Filme", True,"film.safetensors",.6)[0]["value"]
            self.assertEqual(apply_buttons[1].events["click"](collection),[True,"film.safetensors",.6])


if __name__ == "__main__":
    unittest.main()
