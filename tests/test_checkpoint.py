import json
from itertools import islice
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from draft.checkpoint import draft_id, export, read_config
from draft.train import _epochs, _restore, _retain, _save_state
from runtime import AGENT_DRAFT, AGENT_REVISION, REVISION, splash_sources


class CheckpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_epoch_resume_crosses_partial_accumulation_boundary(self):
        samples = list("abcdefg")
        order = list(islice(_epochs(samples, 21, 0), 21))
        for start in range(0, 21, 7):
            self.assertCountEqual(order[start:start + 7], samples)
        for consumed in (6, 7, 12):
            resumed = _epochs(samples, 21, consumed)
            self.assertEqual(list(islice(resumed, 21 - consumed)), order[consumed:])

    def test_retention_moves_toward_release_not_zero_and_preserves_master_precision(self):
        release = mx.array([2., -3., 1.], dtype=mx.bfloat16)
        updated = mx.array([1., -2., 1.0009765625], dtype=mx.float32)
        result = _retain(updated, release, mx.array(0.25))
        np.testing.assert_array_equal(np.asarray(result), [1.25, -2.25, 1.000732421875])

    def test_resume_restores_moments_and_rejects_another_capture(self):
        path = self.root / "state.safetensors"
        name = "layers.0.self_attn.q_proj.weight"
        original = optim.AdamW(0.01, bias_correction=True)
        params = original.apply_gradients({name: mx.array([2., 1.])}, {name: mx.array([1., 2.])})
        _save_state(path, params, original, "capture-a", 4.25)
        restored = optim.AdamW(0.01, bias_correction=True)
        with self.assertRaisesRegex(ValueError, "original"):
            _restore(path, params, restored, "capture-b")
        weights, step, best = _restore(path, params, restored, "capture-a")
        self.assertEqual((step, best), (1, 4.25))
        new_gradient = {name: mx.array([-1., 4.])}
        want = original.apply_gradients(new_gradient, params)
        got = restored.apply_gradients(new_gradient, weights)
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(want[name]))

    def test_export_replaces_weights_without_repacking_or_mutating_source(self):
        source, out = self.root / "base", self.root / "best"
        source.mkdir()
        config = dict(hidden_size=2048, intermediate_size=6144, vocab_size=248320,
                      num_hidden_layers=5, num_attention_heads=16, num_key_value_heads=2,
                      head_dim=128, is_causal=True, sliding_window=2048, block_size=8,
                      rope_theta=10000000, rms_norm_eps=1e-6,
                      dflash_config=dict(target_layer_ids=[19, 23, 27, 31, 35], block_size=8,
                                         selector_rank=256, selector_top_k=16, conv_kernel_size=2,
                                         conv_group_size=16, mask_token_id=248077))
        (source / "config.json").write_text(json.dumps(config))
        key = "fc.weight"
        weight = mx.arange(128, dtype=mx.float32).reshape(2, 64)
        mx.save_safetensors(source / "model.safetensors", {key: weight.astype(mx.bfloat16)})
        initial = draft_id(source)
        export(source, out, {key: weight + 1}, 1)
        export(source, out, {key: weight + 2}, 2)
        saved = mx.load(out / "model.safetensors")[key]
        self.assertEqual(saved.dtype, mx.bfloat16)
        np.testing.assert_array_equal(np.asarray(saved.astype(mx.float32)), np.arange(2, 130).reshape(2, 64))
        self.assertEqual(draft_id(source), initial)
        self.assertNotEqual(draft_id(out), initial)
        self.assertEqual(read_config(out), config)
        target = self.root / "target"
        target.mkdir()
        (target / "model.safetensors.index.json").write_text("{}")
        flags = splash_sources(target, out, False)
        self.assertIn(str(out), flags)
        self.assertIn(str(target), flags)
        self.assertNotIn("--revision", flags)
        self.assertNotIn("--draft-revision", flags)
        flags = splash_sources(None, out, False)
        self.assertIn(REVISION, flags)
        self.assertNotIn("--draft-revision", flags)
        config["dflash_config"]["target_layer_ids"][-1] = 39
        (out / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "target_layer_ids"):
            splash_sources(None, out, False)

    def test_agent_draft_uses_its_own_revision_and_cannot_download_in_local_mode(self):
        flags = splash_sources(None, None, True)
        self.assertEqual(flags[flags.index("--draft-revision") + 1], AGENT_REVISION)
        self.assertEqual(flags[flags.index("--draft-model") + 1], AGENT_DRAFT)
        with self.assertRaisesRegex(ValueError, "--draft-dir"):
            splash_sources(self.root, None, True)
