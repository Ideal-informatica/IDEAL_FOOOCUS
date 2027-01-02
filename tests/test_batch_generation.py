import ast
import copy
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from modules import batch_generation as batch
from modules.generation_output import GenerationOutput


class TestBatchPlanning(unittest.TestCase):
    def test_500_images_bounded_and_complete(self):
        plan = batch.plan_batches(500, 5)
        self.assertEqual(len(plan), 100)
        self.assertEqual([i for lot in plan for i in range(lot.offset, lot.offset + lot.size)], list(range(500)))
        self.assertTrue(all(lot.size <= 5 for lot in plan))
        self.assertEqual(plan[-1].progress(100), 100)
        self.assertEqual(batch.plan_batches(501 - 2, 20)[-1].size, 19)
        self.assertEqual(batch.plan_batches(1, 20)[0].size, 1)
        self.assertEqual(batch.plan_batches(100, 20)[-1].progress(0), 80)

    def test_validation_and_legacy_migration(self):
        for value in (0, 501, -1, 1.5, True, float('inf'), 'bad'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                batch.image_count(value)
        for value in (0, 21, 2.5, False):
            with self.subTest(value=value), self.assertRaises(ValueError):
                batch.batch_size(value)
        self.assertEqual(batch.image_count(500.0), 500)
        self.assertEqual(batch.batch_size('5'), 5)
        self.assertEqual(batch.migrate_image_limit(32), 500)
        self.assertEqual(batch.migrate_image_limit(32, explicit_environment=True), 32)
        self.assertEqual(batch.migrate_image_limit(100), 100)

    def test_seed_continuity_and_fixed_seed(self):
        indices = [i for lot in batch.plan_batches(13, 5) for i in range(lot.offset, lot.offset + lot.size)]
        self.assertEqual([batch.image_seed(98, i, 99) for i in indices],
                         [98, 99] + list(range(11)))
        self.assertEqual([batch.image_seed(98, i, 99, True) for i in indices], [98] * 13)

    def test_thread_safe_events_are_bounded_and_monotonic(self):
        parent = SimpleNamespace(yields=batch.EventBuffer(), results=list(range(40)))
        events = batch.BatchEvents(parent, batch.plan_batches(100, 10)[2])
        for i in range(1000):
            events.append(['preview', (i % 101, 'stage', None)])
            events.append(['results', list(range(40, 80))])
        self.assertEqual(len(parent.yields), 2)
        current = parent.yields[0]
        self.assertEqual(current[0], 'preview')
        self.assertEqual(current[1][0], 30)
        self.assertIn('imagens 21–30 de 100', current[1][1])
        self.assertEqual(parent.yields[1][1], list(range(48, 80)))
        clone = copy.deepcopy(parent.yields)
        self.assertEqual(clone.pop(0), parent.yields[0])
        self.assertEqual(len(parent.yields), 2)

    def test_enhancement_sort_keeps_partial_and_extra_images(self):
        task = SimpleNamespace(should_enhance=True, images_to_enhance_count=2, enhance_stats={0: 1, 1: 2})
        self.assertEqual(batch.sort_enhance_images(['a','b','a1','b1','b2','grid'],task),
                         ['a','a1','b','b1','b2','grid'])
        task.images_to_enhance_count = 0
        self.assertEqual(batch.sort_enhance_images(['partial'],task), ['partial'])


class TestBatchWorker(unittest.TestCase):
    def parent(self, total=12, size=5, output=None):
        return SimpleNamespace(image_number=total, batch_size=size, output=output, results=[],
                               yields=batch.EventBuffer(), last_stop=False, processing=False)

    def child(self, parent, lot):
        return SimpleNamespace(parent=parent, lot=lot, output=parent.output, results=[],
                               attempted_base_images=0, completed_base_images=0, terminal_operation=False)

    def generate(self, child):
        for i in range(child.lot.offset, child.lot.offset + child.lot.size):
            child.attempted_base_images += 1
            child.completed_base_images += 1
            child.results.append(f'imagem_{i + 1:03}.png')
            child.yields.append(['results', child.results])

    def test_sequential_batches_share_one_output_and_keep_all_results(self):
        output = Mock()
        parent = self.parent(total=500, size=5, output=output)
        executed = []
        cleaned = []
        def execute(child):
            self.assertIs(child.output, output)
            self.assertEqual(len(executed), len(cleaned))
            executed.append(child.lot.size)
            self.generate(child)
        batch.run_batches(parent, self.child, execute, lambda *_: None, lambda c: cleaned.append(c.lot.index))
        self.assertEqual(executed, [5] * 100)
        self.assertEqual(len(cleaned), 100)
        self.assertEqual(parent.results, [f'imagem_{i:03}.png' for i in range(1, 501)])
        self.assertFalse(parent.processing)
        self.assertEqual(output.set_batch_progress.call_args.kwargs,
                         dict(requested=500, size=5, batches=100, completed_batches=100,
                              processed=500, generated=500, status='completed'))

    def test_stop_prevents_later_batches_and_keeps_partial_results(self):
        output = Mock()
        parent = self.parent(output=output)
        def execute(child):
            child.results = ['first.png']
            child.attempted_base_images = 2
            child.completed_base_images = 1
            child.parent.last_stop = 'stop'
        make = Mock(side_effect=self.child)
        batch.run_batches(parent, make, execute, lambda *_: None, lambda _: None)
        make.assert_called_once()
        self.assertEqual(parent.results,['first.png'])
        self.assertEqual(output.set_batch_progress.call_args.kwargs['status'],'stopped')
        self.assertEqual(output.set_batch_progress.call_args.kwargs['generated'],1)

    def test_skip_preserves_following_slots_and_progress(self):
        output = Mock()
        parent = self.parent(output=output)
        def execute(child):
            self.generate(child)
            if child.lot.index == 1:
                del child.results[1]
                child.completed_base_images -= 1
        batch.run_batches(parent, self.child, execute, lambda *_: None, lambda _: None)
        self.assertNotIn('imagem_002.png', parent.results)
        self.assertEqual(parent.results[-1], 'imagem_012.png')
        self.assertEqual(output.set_batch_progress.call_args.kwargs['generated'], 11)
        self.assertEqual(output.set_batch_progress.call_args.kwargs['processed'], 12)

    def test_exception_preserves_results_and_stops(self):
        parent = self.parent(output=Mock())
        make = Mock(side_effect=self.child)
        cleanup = Mock()
        def execute(child):
            self.generate(child)
            raise RuntimeError('simulated failure')
        with self.assertRaisesRegex(RuntimeError,'simulated failure'):
            batch.run_batches(parent, make, execute, lambda *_: None, cleanup)
        make.assert_called_once()
        cleanup.assert_called_once()
        self.assertEqual(len(parent.results),5)
        self.assertFalse(parent.processing)
        self.assertEqual(parent.output.set_batch_progress.call_args.kwargs['status'],'failed')

    def test_fast_upscale_and_other_single_operations_not_repeated(self):
        parent = self.parent(output=Mock())
        make = Mock(side_effect=self.child)
        def execute(child):
            child.terminal_operation = True
            child.results.append('upscaled.png')
        batch.run_batches(parent, make, execute, lambda *_: None, lambda _: None)
        make.assert_called_once()
        self.assertEqual(parent.results,['upscaled.png'])
        self.assertEqual(parent.output.set_batch_progress.call_args.kwargs['status'], 'single_operation')

    def test_output_progress_and_images_remain_in_same_directory(self):
        with TemporaryDirectory() as root:
            output = GenerationOutput(root, 'prompt', 'negative')
            parent = self.parent(total=11, output=output)
            def execute(child):
                for i in range(child.lot.size):
                    path = output.next_image('png')
                    path.write_bytes(b'fake image data')
                    output.record_image(path.name, [('Seed', 'seed', i + child.lot.offset)], None)
                    child.attempted_base_images += 1
                    child.completed_base_images += 1
                    child.results.append(str(path))
            batch.run_batches(parent, self.child, execute, lambda *_: None, lambda _: None)
            metadata = json.loads((output.folder / 'metadata.json').read_text())
            self.assertEqual(len(metadata['images']),11)
            self.assertEqual(metadata['batch_progress']['status'],'completed')
            self.assertEqual([e['filename'] for e in metadata['images']],
                             [f'imagem_{i:03}.png' for i in range(1,12)])
            self.assertEqual(len({Path(p).parent for p in parent.results}),1)

    def test_real_batch_finalizer_has_worker_import_and_runs_every_lot(self):
        worker = ast.parse(Path("modules/async_worker.py").read_text())
        fn = next(n for n in worker.body if isinstance(n, ast.FunctionDef) and n.name == "worker")
        imported = {alias.asname or alias.name for n in fn.body if isinstance(n, ast.Import) for alias in n.names}
        self.assertIn("args_manager", imported)
        finalize = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "finalize_batch")
        scope = dict(args_manager=SimpleNamespace(args=SimpleNamespace(disable_enhance_output_sorting=False)),
                     batch_generation=batch, build_image_wall=Mock())
        exec(compile(ast.Module(body=[finalize], type_ignores=[]), "worker", "exec"), scope)
        parent = self.parent(total=13, size=5)
        def execute(child):
            child.should_enhance = False
            child.images_to_enhance_count = 0
            child.generate_image_grid = False
            self.generate(child)
        batch.run_batches(parent, self.child, execute, scope["finalize_batch"], lambda _: None)
        self.assertEqual(parent.batch_summary["completed_batches"], 3)
        self.assertEqual(parent.batch_summary["generated"], 13)
        self.assertEqual(len(parent.results), 13)

    def test_real_prompt_processing_keeps_array_and_wildcard_indices(self):
        # Execute the real nested worker function with lightweight model doubles.
        tree = ast.parse(Path('modules/async_worker.py').read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name == 'process_prompt')
        pipeline = Mock()
        pipeline.clip_encode.side_effect = lambda texts,pool_top_k: list(texts)
        pipeline.expand_prompt.side_effect = lambda prompt,seed: f'expanded:{seed}'
        config = SimpleNamespace(lora_filenames=[], default_max_lora_number=5)
        scope = dict(
            remove_empty_str=lambda lines,default: [x for x in lines if x] or [default],
            safe_str=lambda x:x, progressbar=lambda *_:None, copy=copy, random=random,
            batch_generation=batch, constants=SimpleNamespace(MAX_SEED=99),
            modules=SimpleNamespace(config=config, util=SimpleNamespace(remove_performance_lora=lambda a,b:a)),
            parse_lora_references_from_prompt=lambda prompt,loras,*a,**kw:(list(loras),prompt),
            pipeline=pipeline, apply_arrays=lambda prompt,i:f'{prompt}/array:{i}',
            apply_wildcards=lambda prompt,rng,i,ordered:f'{prompt}/wildcard:{i}',
            random_style_name='random', get_random_style=lambda rng:'style',
            apply_style=lambda style,positive:([positive + '/style'],['negative-style'],True),
        )
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'worker','exec'),scope)
        task = SimpleNamespace(seed=98, performance_selection='Quality', loras=[('lora',.8)],
                               performance_loras=[], refiner_model_name='None', base_model_name='base',
                               vae_name='Default', clip_skip=2, read_wildcards_in_order=True,
                               style_selections=['style'], cfg_scale=7)
        process = scope['process_prompt']
        whole = process(task,'portrait','blur',[],7,False,True,True,False,0)[0]
        split = process(task,'portrait','blur',[],5,False,True,True,False,0,image_offset=0)[0]
        split += process(task,'portrait','blur',[],2,False,True,True,False,0,image_offset=5)[0]
        self.assertEqual(split,whole)
        self.assertEqual([item['task_seed'] for item in split],[98,99,0,1,2,3,4])
        fixed = process(task,'portrait','blur',[],2,True,False,False,False,0,image_offset=5)[0]
        self.assertEqual([item['task_seed'] for item in fixed],[98,98])
        self.assertIn('wildcard:5/array:5',fixed[0]['task_prompt'])

    def test_real_prompt_function_uses_global_indices(self):
        # Validate the actual worker source, not just the planner helper.
        worker = ast.parse(Path('modules/async_worker.py').read_text())
        method = next(n for n in ast.walk(worker) if isinstance(n,ast.FunctionDef) and n.name == 'process_prompt')
        loop = next(n for n in ast.walk(method) if isinstance(n,ast.For) and ast.unparse(n.iter) == 'range(image_offset, image_offset + image_number)')
        self.assertIn('batch_generation.image_seed(async_task.seed, i', ast.unparse(loop))
        self.assertIn('apply_arrays(task_prompt, i)', ast.unparse(loop))
        self.assertIn('apply_wildcards(prompt, task_rng, i', ast.unparse(loop))


if __name__ == '__main__':
    unittest.main()
