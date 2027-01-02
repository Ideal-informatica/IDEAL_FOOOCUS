import ast
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from modules.studio_store import ProjectStore, pack_values, unpack_values, parse_prompt_rows, atomic_json
from modules.generation_output import GenerationOutput
from modules.batch_generation import plan_batches, run_batches, EventBuffer


class TestStudio(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = ProjectStore(self.root)
        self.signature = dict(version=1, loras=5)

    def test_safe_input_roundtrip_and_deduplication(self):
        ref = np.arange(24, dtype=np.uint8).reshape(4,2,3)
        values = ["prompt", {"image": ref, "mask": ref.copy()}, [False, None, 42]]
        a = self.store.enqueue(values,self.signature,100,5)
        b = self.store.enqueue(values,self.signature,5,1)
        self.assertEqual(len(list((self.root / "queue/assets").glob("*.npy"))), 1)
        for job in (a,b):
            restored = self.store.load_inputs(job["id"],self.signature)
            np.testing.assert_array_equal(restored[1]["image"],ref)
            np.testing.assert_array_equal(restored[1]["mask"],ref)
            self.assertEqual(restored[2],values[2])
        with self.assertRaises(ValueError):
            self.store.load_inputs(a["id"], {"version":2})
        with self.assertRaises(ValueError):
            unpack_values({"$array":"../../outside.npy"},self.root)
        with self.assertRaises(ValueError):
            pack_values(np.array([object()]),self.root/"inputs")

    def test_fifo_checkpoint_pause_and_resume(self):
        a = self.store.enqueue(["a"],self.signature,20,5)
        b = self.store.enqueue(["b"],self.signature,1,1)
        self.assertTrue(self.store.acquire_worker())
        self.assertEqual(self.store.claim()["id"],a["id"])
        self.store.checkpoint(a["id"],3,2)
        self.store.change(a["id"],status="paused")
        self.assertEqual(self.store.claim()["id"],b["id"])
        self.store.change(b["id"],status="completed")
        self.store.action(a["id"],"resume")
        self.assertEqual(self.store.claim()["next_index"],3)
        with self.assertRaises(RuntimeError):
            self.store.checkpoint(a["id"],2,1)
        self.store.release_worker()

    def test_vm_recovery_only_after_lease_expires(self):
        job = self.store.enqueue(["a"],self.signature,20,5)
        self.assertTrue(self.store.acquire_worker())
        self.store.claim()
        self.store.checkpoint(job["id"],7,6)
        other = ProjectStore(self.root)
        self.assertFalse(other.acquire_worker())
        atomic_json(self.store.lease/"owner.json", {"token":self.store.token,"heartbeat":time.time()-130})
        self.assertTrue(other.acquire_worker())
        recovered = other.claim()
        self.assertEqual(recovered["id"],job["id"])
        self.assertEqual(recovered["next_index"],7)
        self.assertEqual(recovered["generated"],6)
        self.assertEqual(recovered["attempts"],2)
        with self.assertRaises(RuntimeError):
            self.store.heartbeat()
        other.release_worker()

    def test_profile_snapshot_and_persistent_library(self):
        ref = np.arange(12,dtype=np.uint8).reshape(2,2,3)
        p = self.store.save_profile("Mariana","identidade","negative",["model",4],self.signature,ref,.9,.75)
        reloaded = ProjectStore(self.root)
        item,args,r = reloaded.profile_settings(p["id"],self.signature)
        self.assertEqual(item["name"],"Mariana")
        self.assertEqual(args,["model",4])
        np.testing.assert_array_equal(ref,r)
        self.assertTrue(reloaded.output_root(p["id"]).is_relative_to(self.root/"influencers"))
        saved = reloaded.save_profile("Mariana atualizada","identidade 2","negative",["model",5],
                                     self.signature,ref,key=p["id"])
        self.assertEqual(saved["id"],p["id"])
        self.assertEqual(len(reloaded.profiles()),1)
        a = reloaded.save_prompt("Ensaio","p","n")
        b = reloaded.save_prompt("Ensaio","p2","n2",key=a["id"])
        self.assertEqual(a["id"],b["id"])
        self.assertEqual(reloaded.prompt(a["id"])["positive"],"p2")
        collection = reloaded.save_loras("Fotografia",[True,"film.safetensors",.8])
        self.assertEqual(reloaded.lora(collection["id"])["values"],[True,"film.safetensors",.8])
        reloaded.remove_record("lora",collection["id"])
        self.assertEqual(reloaded.loras(),[])

    def test_csv_txt_and_count_validation(self):
        csv = 'prompt,negative_prompt,images,seed,title\n"ensaio, urbano",blur,20,123,Teste\nPraia,,5,,Sol'
        rows = parse_prompt_rows(csv)
        self.assertEqual(rows[0]["prompt"],"ensaio, urbano")
        self.assertEqual(rows[0]["count"],20)
        self.assertEqual(rows[0]["seed"],123)
        self.assertEqual(len(parse_prompt_rows("praia\nrestaurante",default_count=3)),2)
        self.assertEqual(parse_prompt_rows("prompt;imagens\nmoda;2")[0]["count"],2)
        with self.assertRaises(ValueError):
            parse_prompt_rows("prompt,images\nmoda,501")

    def test_gallery_favorites_zip_and_safe_paths(self):
        generation = GenerationOutput(self.store.outputs,"a","b")
        for i in range(3):
            p = generation.next_image("png")
            p.write_bytes(b"fake image")
            generation.record_image(p.name,[("Seed","seed",i)],None)
        page,total,paths = self.store.gallery()
        self.assertEqual(total,3)
        self.store.favorite(paths[:2],True)
        self.assertEqual(self.store.gallery(favorites_only=True)[1],2)
        self.assertIn("parameters",self.store.image_metadata(paths[0]))
        output = self.store.export_zip(paths,self.root/"temp")
        with zipfile.ZipFile(output) as z:
            self.assertEqual(set(z.namelist()),set(paths))
        with self.assertRaises(ValueError):
            self.store.image("../secret.png")
        (generation.folder/".pending.writing.png").write_bytes(b"partial")
        self.assertEqual(self.store.gallery()[1],3)

    def test_resume_output_preserves_prior_files_and_orphan_names(self):
        generation = GenerationOutput(self.store.outputs,"a","b")
        p = generation.next_image("png")
        p.write_bytes(b"existing")
        generation.record_image(p.name,[("Seed","seed",1)],{"generation_slot":0,"generation_phase":"base"})
        orphan = generation.next_image("png")
        orphan.write_bytes(b"saved before metadata")
        recovered = GenerationOutput.resume(self.store.outputs,generation.relative_folder)
        self.assertEqual(recovered.images[0]["generation_slot"],0)
        self.assertEqual(recovered.next_image("png").name,"imagem_003.png")
        self.assertEqual(p.read_bytes(),b"existing")
        self.assertEqual(orphan.read_bytes(),b"saved before metadata")
        self.assertIn("imagem_001.png",recovered.html_entries)

    def test_resume_offsets_respect_original_boundaries(self):
        plan = plan_batches(12,5,7)
        self.assertEqual([(x.index,x.offset,x.size) for x in plan],[(2,7,3),(3,10,2)])
        self.assertEqual(plan_batches(12,5,12),[])
        parent = SimpleNamespace(image_number=12,batch_size=5,output=None,results=["old"]*6,
            yields=EventBuffer(),last_stop=False,processing=False,resume_offset=7,resume_generated=6,
            checkpoint_batch=Mock())
        def child(p,lot):
            return SimpleNamespace(lot=lot,results=[],attempted_base_images=0,completed_base_images=0,
                                   terminal_operation=False)
        def execute(c):
            c.results = [f"image-{i}" for i in range(c.lot.offset,c.lot.offset+c.lot.size)]
            c.attempted_base_images = c.completed_base_images = c.lot.size
        run_batches(parent,child,execute,lambda *_:None,lambda *_:None)
        self.assertEqual(parent.batch_summary["generated"],11)
        self.assertEqual(parent.batch_summary["processed"],12)
        self.assertEqual(parent.batch_summary["completed_batches"],3)
        self.assertEqual(parent.results[-1],"image-11")
        parent.checkpoint_batch.assert_called_with(12,11)

    def test_actual_worker_prepares_recovery_and_reconciles_saved_slot(self):
        job = self.store.enqueue(["args"],self.signature,5,2)
        self.store.acquire_worker()
        claimed = self.store.claim()
        generation = GenerationOutput(self.store.outputs,"a","b")
        self.store.bind_output(job["id"],generation.relative_folder)
        filename = generation.next_image("png")
        filename.write_bytes(b"saved")
        generation.record_image(filename.name,[("Seed","seed",9)],{"generation_slot":0,"generation_phase":"base"})
        tree = ast.parse(Path("modules/async_worker.py").read_text())
        fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="prepare_queued_task")
        def fake_task(args,defer_output=False):
            return SimpleNamespace(should_enhance=False)
        scope = dict(project_store=lambda:self.store, settings_signature=lambda:self.signature,
                     AsyncTask=fake_task, GenerationOutput=GenerationOutput,
                     batch_generation=SimpleNamespace(EventBuffer=EventBuffer))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"worker","exec"),scope)
        task = scope["prepare_queued_task"](self.store.job(job["id"]))
        self.assertEqual(task.resume_offset,1)
        self.assertEqual(task.resume_generated,1)
        self.assertEqual(task.results,[str(filename)])
        self.assertEqual(self.store.job(claimed["id"])["next_index"],1)


if __name__ == "__main__":
    unittest.main()
