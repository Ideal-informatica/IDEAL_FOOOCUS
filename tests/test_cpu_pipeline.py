import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

PIPELINE = Path('modules/default_pipeline.py')


def load_function(name, scope):
    tree = ast.parse(PIPELINE.read_text())
    method = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == name)
    method.decorator_list = []
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(PIPELINE), 'exec'), scope)
    return scope[name]


class TestCPUOnDemand(unittest.TestCase):
    def test_cpu_skips_preload_gpu_unchanged(self):
        management = Mock()
        clip, expansion = Mock(), Mock()
        scope = dict(os=os, assert_model_integrity=Mock(), final_clip=clip,
                     final_expansion=expansion,
                     ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=management)))
        prepare = load_function('prepare_text_encoder', scope)
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'CPU'}):
            prepare()
        management.load_models_gpu.assert_not_called()
        scope['assert_model_integrity'].assert_not_called()
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'GPU'}):
            prepare()
        management.load_models_gpu.assert_called_once_with([clip.patcher, expansion.patcher])
        scope['assert_model_integrity'].assert_called_once()

    def test_prompt_expansion_initialized_only_when_requested(self):
        factory = Mock()
        expander = factory.return_value
        expander.return_value = 'expanded'
        scope = dict(final_expansion=None, FooocusExpansion=factory)
        expand = load_function('expand_prompt', scope)
        factory.assert_not_called()
        self.assertEqual(expand('original text', 42), 'expanded')
        self.assertEqual(expand('other text', 43), 'expanded')
        factory.assert_called_once()
        self.assertEqual(expander.call_count, 2)
        self.assertIn("pipeline.expand_prompt(t['task_prompt'], t['task_seed'])",
                      Path('modules/async_worker.py').read_text())

    def test_refresh_retains_all_models_without_cpu_expansion_preload(self):
        base = SimpleNamespace(unet_with_lora=Mock(), clip_with_lora=Mock(), vae=Mock())
        refiner = SimpleNamespace(unet_with_lora=Mock(), vae=Mock())
        scope = dict(os=os, model_base=base, model_refiner=refiner, final_expansion=None,
                     refresh_refiner_model=Mock(), refresh_base_model=Mock(),
                     synthesize_refiner_model=Mock(), refresh_loras=Mock(),
                     assert_model_integrity=Mock(), FooocusExpansion=Mock(),
                     prepare_text_encoder=Mock(), clear_all_caches=Mock())
        refresh = load_function('refresh_everything', scope)
        arguments = dict(refiner_model_name='refiner', base_model_name='base', loras=['lora'])
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'CPU'}):
            refresh(**arguments)
        scope['FooocusExpansion'].assert_not_called()
        self.assertIs(scope['final_unet'], base.unet_with_lora)
        self.assertIs(scope['final_clip'], base.clip_with_lora)
        self.assertIs(scope['final_refiner_unet'], refiner.unet_with_lora)
        self.assertIs(scope['final_vae'], base.vae)
        scope['refresh_loras'].assert_called_once_with(['lora'], base_model_additional_loras=None)
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'GPU'}):
            refresh(**arguments)
        scope['FooocusExpansion'].assert_called_once()

    def test_cpu_does_not_load_default_models_before_user_selection(self):
        tree = ast.parse(PIPELINE.read_text())
        guard = next(n for n in tree.body if isinstance(n, ast.If) and
                     'IDEAL_EXECUTION_MODE' in ast.unparse(n.test))
        scope = dict(os=os, refresh_everything=Mock(),
                     get_enabled_loras=lambda items: items,
                     modules=SimpleNamespace(config=SimpleNamespace(default_refiner_model_name='None',
                         default_base_model_name='realistic', default_loras=[], default_vae='None')))
        code = compile(ast.Module(body=[guard], type_ignores=[]), str(PIPELINE), 'exec')
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'CPU'}):
            exec(code, scope)
        scope['refresh_everything'].assert_not_called()
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'GPU'}):
            exec(code, scope)
        scope['refresh_everything'].assert_called_once_with(refiner_model_name='None',
                         base_model_name='realistic', loras=[], vae_name='None')

    def test_cpu_release_expansion_only_after_prompt_processing(self):
        management = Mock()
        expansion = Mock()
        collector = Mock()
        scope = dict(os=os, gc=collector, final_expansion=expansion,
                     ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=management)))
        release = load_function('release_expansion', scope)
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'GPU'}):
            release()
        management.unload_model_clones.assert_not_called()
        self.assertIs(scope['final_expansion'], expansion)
        with patch.dict(os.environ, {'IDEAL_EXECUTION_MODE': 'CPU'}):
            release()
            release()
        management.unload_model_clones.assert_called_once_with(expansion.patcher)
        collector.collect.assert_called_once()
        self.assertIsNone(scope['final_expansion'])
        self.assertIn('finally:\n                pipeline.release_expansion()',
                      Path('modules/async_worker.py').read_text())
